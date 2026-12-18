import torch
import torch.nn as nn
import torch.nn.functional as F

from .modules.aligner import Aligner
from .modules.coupling_layer import CouplingLayer
from .modules.sequence_encoder import SequenceEncoder
from .modules.predictor import Predictor


class CMENRec(nn.Module):
    def __init__(self, config, item_features=None):
        super().__init__()
        self.config = config
        mcfg = config['model']
        tcfg = config.get('training', {})
        self.D = mcfg['feature_dim']
        self.input_D = int(mcfg.get('input_feature_dim', self.D))
        self.num_layers = mcfg['coupling_layers']
        self.align_loss_weight = tcfg.get('align_loss_weight', 0.003)
        self.mask_seen_items = tcfg.get('mask_seen_items', True)
        self.loss_type = tcfg.get('loss_type', 'ce')
        self.num_negative_samples = int(tcfg.get('num_negative_samples', 128))
        self.item_fusion_batch_size = int(mcfg.get('item_fusion_batch_size', 4096))
        self.use_image = bool(mcfg.get('use_image', True))
        self.use_text = bool(mcfg.get('use_text', True))
        self.use_category = bool(mcfg.get('use_category', True))
        if not (self.use_image or self.use_text or self.use_category):
            raise ValueError("At least one modality must be enabled.")
        self.modality_dropout_rate = float(mcfg.get('modality_dropout_rate', 0.0))
        self.use_collaborative_id = bool(mcfg.get('use_collaborative_id', True))
        self.use_item_bias = bool(mcfg.get('use_item_bias', False))
        self.use_short_interest = bool(mcfg.get('use_short_interest', False))
        self.short_interest_len = max(1, int(mcfg.get('short_interest_len', 5)))
        self.use_short_score = bool(mcfg.get('use_short_score', False))
        self.short_score_len = max(1, int(mcfg.get('short_score_len', 5)))
        self.short_score_alpha = float(mcfg.get('short_score_alpha', 0.0))

        self.aligner = Aligner(
            self.D,
            input_dim=self.input_D,
            temperature=mcfg['aligner_temperature'],
        )
        self.coupling_layers = nn.ModuleList([
            CouplingLayer(
                self.D,
                num_heads=mcfg['num_attention_heads'],
                dropout=mcfg['dropout_rate'],
            )
            for _ in range(self.num_layers)
        ])

        encoder_type = mcfg['sequence_encoder_type']
        encoder_hidden_dim = (
            mcfg.get('transformer_ff_dim', self.D * 4)
            if encoder_type in {'transformer', 'sasrec'}
            else mcfg.get('lstm_hidden_dim', self.D)
        )
        self.sequence_encoder = SequenceEncoder(
            feature_dim=self.D,
            hidden_dim=encoder_hidden_dim,
            encoder_type=encoder_type,
            num_layers=mcfg.get('sequence_encoder_layers', 2),
            dropout=mcfg['dropout_rate'],
            num_heads=mcfg['num_attention_heads'],
            max_seq_len=mcfg.get('max_seq_len', 200),
            position_encoding=mcfg.get('position_encoding', 'learnable'),
        )
        if self.use_short_interest:
            self.short_interest_gate = nn.Linear(self.D * 2, self.D)
            self.short_interest_norm = nn.LayerNorm(self.D)
            with torch.no_grad():
                self.short_interest_gate.bias.fill_(
                    float(mcfg.get('short_interest_gate_bias', 1.0))
                )
        else:
            self.short_interest_gate = None
            self.short_interest_norm = None
        self.short_score_norm = nn.LayerNorm(self.D) if self.use_short_score else None

        if item_features is not None:
            self._init_item_buffers(item_features)

        if self.use_collaborative_id:
            self.item_embedding = nn.Embedding(
                self.num_items_with_pad,
                self.D,
                padding_idx=0,
            )
            self.id_mm_gate = nn.Sequential(
                nn.Linear(self.D * 2, self.D),
                nn.Sigmoid(),
            )
            nn.init.normal_(self.item_embedding.weight, mean=0.0, std=0.02)
            with torch.no_grad():
                self.item_embedding.weight[0].zero_()
                self.id_mm_gate[0].bias.fill_(float(mcfg.get('id_gate_bias', 1.0)))
        else:
            self.item_embedding = None
            self.id_mm_gate = None

        if self.use_item_bias:
            self.item_bias = nn.Embedding(
                self.num_items_with_pad,
                1,
                padding_idx=0,
            )
            nn.init.zeros_(self.item_bias.weight)
        else:
            self.item_bias = None

        self.predictor = Predictor(
            self.D,
            item_feature_dim=self.D,
            similarity_metric=mcfg['similarity_metric'],
            logit_scale=mcfg.get('logit_scale', 20.0),
        )

    def initialize_item_bias_from_counts(self, item_counts, smoothing=1.0, scale=1.0):
        if self.item_bias is None:
            return

        if not isinstance(item_counts, torch.Tensor):
            item_counts = torch.tensor(item_counts, dtype=torch.float32)
        item_counts = item_counts.detach().float().cpu()

        if item_counts.numel() < self.num_items_with_pad:
            pad = item_counts.new_zeros(self.num_items_with_pad - item_counts.numel())
            item_counts = torch.cat([item_counts, pad], dim=0)
        item_counts = item_counts[:self.num_items_with_pad]

        bias = torch.log(item_counts + float(smoothing))
        valid_mask = torch.arange(self.num_items_with_pad) > 0
        if valid_mask.any():
            bias[valid_mask] = bias[valid_mask] - bias[valid_mask].mean()
        bias[0] = 0.0
        bias = bias * float(scale)

        with torch.no_grad():
            self.item_bias.weight.copy_(bias.view(-1, 1).to(self.item_bias.weight.device))

    def _to_tensor(self, x):
        if isinstance(x, torch.Tensor):
            return x.float()
        return torch.tensor(x, dtype=torch.float32)

    def _init_item_buffers(self, item_features):
        num_items = len(item_features)

        def stack_field(key, fallback_key=None):
            if fallback_key is None:
                fallback_key = 'image'
            mat = torch.stack(
                [
                    self._to_tensor(
                        item_features[i].get(
                            key,
                            torch.zeros_like(self._to_tensor(item_features[i][fallback_key])),
                        )
                    )
                    for i in range(num_items)
                ],
                dim=0,
            )
            mat = F.normalize(mat, dim=1)
            pad = torch.zeros(1, mat.size(1), dtype=mat.dtype)
            return torch.cat([pad, mat], dim=0)

        self.register_buffer('image_feats', stack_field('image'))
        self.register_buffer('text_feats', stack_field('text'))
        self.register_buffer('category_feats', stack_field('category'))
        self.register_buffer('id_feats', stack_field('id_embedding'))
        self.num_items_with_pad = num_items + 1

    def _zero_disabled_modalities(self, img_p, txt_p, cat_p):
        if not self.use_image:
            img_p = torch.zeros_like(img_p)
        if not self.use_text:
            txt_p = torch.zeros_like(txt_p)
        if not self.use_category:
            cat_p = torch.zeros_like(cat_p)
        return img_p, txt_p, cat_p

    def _active_modalities(self, img_p, txt_p, cat_p):
        active = []
        if self.use_image:
            active.append(img_p)
        if self.use_text:
            active.append(txt_p)
        if self.use_category:
            active.append(cat_p)
        return active

    def _fuse_projected_modalities(
        self,
        img_p,
        txt_p,
        cat_p,
        id_p,
        key_padding_mask=None,
        apply_modality_dropout=False,
    ):
        img_p, txt_p, cat_p = self._zero_disabled_modalities(img_p, txt_p, cat_p)

        if apply_modality_dropout:
            img_p, txt_p, cat_p, id_p = self._apply_modality_dropout(
                img_p,
                txt_p,
                cat_p,
                id_p,
            )

        active = self._active_modalities(img_p, txt_p, cat_p)
        fused = torch.stack(active, dim=0).mean(dim=0)
        if key_padding_mask is not None:
            fused = fused.masked_fill(key_padding_mask.unsqueeze(-1), 0.0)

        for layer in self.coupling_layers:
            fused = layer(
                img_p,
                txt_p,
                cat_p,
                fused,
                key_padding_mask=key_padding_mask,
                use_image=self.use_image,
                use_text=self.use_text,
                use_category=self.use_category,
            )

        return fused

    def _apply_modality_dropout(self, img_p, txt_p, cat_p, id_p):
        drop_rate = self.modality_dropout_rate
        if not self.training or drop_rate <= 0.0:
            return img_p, txt_p, cat_p, id_p

        entries = []
        if self.use_image:
            entries.append(('image', img_p))
        if self.use_text:
            entries.append(('text', txt_p))
        if self.use_category:
            entries.append(('category', cat_p))

        keep_prob = 1.0 - drop_rate
        keep_masks = [
            (torch.rand(*x.shape[:-1], 1, device=x.device) < keep_prob).to(x.dtype)
            for _, x in entries
        ]
        stacked_masks = torch.stack(keep_masks, dim=0)
        all_dropped = stacked_masks.sum(dim=0) == 0
        if all_dropped.any():
            keep_masks[0] = torch.where(
                all_dropped,
                torch.ones_like(keep_masks[0]),
                keep_masks[0],
            )

        out = {
            'image': torch.zeros_like(img_p),
            'text': torch.zeros_like(txt_p),
            'category': torch.zeros_like(cat_p),
        }
        for (name, x), mask in zip(entries, keep_masks):
            out[name] = x * mask
        return out['image'], out['text'], out['category'], id_p

    def _build_fused_item_representations(self):
        chunks = [
            self.image_feats.new_zeros(1, self.D),
        ]

        for start in range(1, self.num_items_with_pad, self.item_fusion_batch_size):
            end = min(start + self.item_fusion_batch_size, self.num_items_with_pad)
            img = self.image_feats[start:end]
            txt = self.text_feats[start:end]
            cat = self.category_feats[start:end]
            id_ = self.id_feats[start:end]

            zero_id = torch.zeros_like(id_)
            img_p, txt_p, cat_p, id_p = self.aligner.project(
                img,
                txt,
                cat,
                zero_id,
                use_image=self.use_image,
                use_text=self.use_text,
                use_category=self.use_category,
            )
            fused_items = self._fuse_projected_modalities(
                img_p.unsqueeze(1),
                txt_p.unsqueeze(1),
                cat_p.unsqueeze(1),
                id_p.unsqueeze(1),
            ).squeeze(1)
            chunks.append(fused_items)

        return torch.cat(chunks, dim=0)

    def _combine_collaborative_and_multimodal(self, item_ids, multimodal_reps):
        if not self.use_collaborative_id:
            return multimodal_reps

        id_reps = self.item_embedding(item_ids)
        gate = self.id_mm_gate(torch.cat([id_reps, multimodal_reps], dim=-1))
        final_reps = gate * id_reps + (1.0 - gate) * multimodal_reps

        pad_mask = item_ids == 0
        if pad_mask.any():
            final_reps = final_reps.masked_fill(pad_mask.unsqueeze(-1), 0.0)

        return final_reps

    def _build_final_item_representations(self):
        multimodal_item_reps = self._build_fused_item_representations()
        item_ids = torch.arange(
            self.num_items_with_pad,
            device=multimodal_item_reps.device,
        )
        return self._combine_collaborative_and_multimodal(
            item_ids,
            multimodal_item_reps,
        )

    def _project_valid_positions(self, seq_img, seq_txt, seq_cat, seq_id, valid_mask):
        B, L, input_dim = seq_img.size()
        flat_mask = valid_mask.reshape(-1)
        flat_img = seq_img.reshape(B * L, input_dim)
        flat_txt = seq_txt.reshape(B * L, input_dim)
        flat_cat = seq_cat.reshape(B * L, input_dim)
        flat_id = seq_id.reshape(B * L, input_dim)

        img_p = flat_img.new_zeros(B * L, self.D)
        txt_p = flat_txt.new_zeros(B * L, self.D)
        cat_p = flat_cat.new_zeros(B * L, self.D)
        id_p = flat_id.new_zeros(B * L, self.D)

        if flat_mask.any():
            zero_id = torch.zeros_like(flat_id[flat_mask])
            align_loss, valid_img, valid_txt, valid_cat, valid_id = self.aligner(
                flat_img[flat_mask],
                flat_txt[flat_mask],
                flat_cat[flat_mask],
                zero_id,
                use_image=self.use_image,
                use_text=self.use_text,
                use_category=self.use_category,
            )
            img_p[flat_mask] = valid_img
            txt_p[flat_mask] = valid_txt
            cat_p[flat_mask] = valid_cat
            id_p[flat_mask] = valid_id
        else:
            align_loss = flat_img.sum() * 0.0

        return (
            align_loss,
            img_p.view(B, L, self.D),
            txt_p.view(B, L, self.D),
            cat_p.view(B, L, self.D),
            id_p.view(B, L, self.D),
        )

    def _compute_recommendation_loss(self, scores, targets, user_sequences):
        if self.loss_type == 'ce':
            scores_for_loss = scores.clone()
            scores_for_loss[:, 0] = -1e9
            return F.cross_entropy(scores_for_loss, targets)
        if self.loss_type == 'bpr':
            return self._bpr_loss(scores, targets, user_sequences)
        raise ValueError(f"Unsupported loss_type: {self.loss_type}")

    def _bpr_loss(self, scores, targets, user_sequences):
        valid_mask = (targets > 0) & (targets < scores.size(1))
        if not valid_mask.any():
            return scores.sum() * 0.0

        valid_scores = scores[valid_mask]
        valid_targets = targets[valid_mask]
        valid_sequences = user_sequences[valid_mask]

        neg_items = self._sample_negative_items(
            valid_targets,
            valid_sequences,
            scores.size(1),
            max(1, self.num_negative_samples),
        )
        pos_scores = valid_scores.gather(1, valid_targets.view(-1, 1))
        neg_scores = valid_scores.gather(1, neg_items)
        return F.softplus(neg_scores - pos_scores).mean()

    def _sample_negative_items(self, targets, user_sequences, num_items, num_negatives):
        batch_size = targets.size(0)
        neg_items = torch.randint(
            1,
            num_items,
            (batch_size, num_negatives),
            device=targets.device,
        )

        for _ in range(10):
            invalid = neg_items.eq(targets.unsqueeze(1))
            invalid |= (neg_items.unsqueeze(2) == user_sequences.unsqueeze(1)).any(dim=2)
            if not invalid.any():
                break
            replacements = torch.randint(
                1,
                num_items,
                (int(invalid.sum().item()),),
                device=targets.device,
            )
            neg_items[invalid] = replacements

        invalid = neg_items.eq(targets.unsqueeze(1))
        invalid |= (neg_items.unsqueeze(2) == user_sequences.unsqueeze(1)).any(dim=2)
        if invalid.any():
            fallback = (targets % (num_items - 1)) + 1
            neg_items[invalid] = fallback.unsqueeze(1).expand_as(neg_items)[invalid]

        return neg_items

    def _build_short_interest_rep(self, fused_seq, valid_mask, sequence_lengths=None):
        if sequence_lengths is None:
            lengths = valid_mask.long().sum(dim=1)
        else:
            lengths = sequence_lengths.to(fused_seq.device).long()

        B, L, D = fused_seq.size()
        K = min(self.short_interest_len, L)
        offsets = torch.arange(K, device=fused_seq.device).view(1, K)
        last_indices = lengths.view(B, 1) - 1 - offsets
        short_mask = last_indices >= 0
        gather_indices = last_indices.clamp(min=0).unsqueeze(-1).expand(B, K, D)

        short_seq = fused_seq.gather(1, gather_indices)
        short_seq = short_seq * short_mask.unsqueeze(-1).to(short_seq.dtype)
        short_rep = short_seq.sum(dim=1) / short_mask.sum(dim=1, keepdim=True).clamp_min(1)
        return self.short_interest_norm(short_rep)

    def _combine_long_and_short_interest(self, long_rep, short_rep):
        if not self.use_short_interest:
            return long_rep
        gate = torch.sigmoid(self.short_interest_gate(torch.cat([long_rep, short_rep], dim=-1)))
        return gate * long_rep + (1.0 - gate) * short_rep

    def _build_recent_item_score_rep(self, fused_seq, valid_mask, sequence_lengths=None):
        if sequence_lengths is None:
            lengths = valid_mask.long().sum(dim=1)
        else:
            lengths = sequence_lengths.to(fused_seq.device).long()

        B, L, D = fused_seq.size()
        K = min(self.short_score_len, L)
        offsets = torch.arange(K, device=fused_seq.device).view(1, K)
        last_indices = lengths.view(B, 1) - 1 - offsets
        recent_mask = last_indices >= 0
        gather_indices = last_indices.clamp(min=0).unsqueeze(-1).expand(B, K, D)

        recent_seq = fused_seq.gather(1, gather_indices)
        recent_seq = recent_seq * recent_mask.unsqueeze(-1).to(recent_seq.dtype)
        recent_rep = recent_seq.sum(dim=1) / recent_mask.sum(dim=1, keepdim=True).clamp_min(1)
        return self.short_score_norm(recent_rep)

    def forward(self, user_sequences, sequence_lengths=None, targets=None, compute_metrics=True):
        B, L = user_sequences.size()
        flat_ids = user_sequences.reshape(-1)

        seq_img = self.image_feats.index_select(0, flat_ids).view(B, L, -1)
        seq_txt = self.text_feats.index_select(0, flat_ids).view(B, L, -1)
        seq_cat = self.category_feats.index_select(0, flat_ids).view(B, L, -1)
        seq_id = self.id_feats.index_select(0, flat_ids).view(B, L, -1)

        valid_mask = user_sequences > 0
        key_padding_mask = ~valid_mask
        align_loss, img_p, txt_p, cat_p, id_p = self._project_valid_positions(
            seq_img,
            seq_txt,
            seq_cat,
            seq_id,
            valid_mask,
        )

        fused_seq = self._fuse_projected_modalities(
            img_p,
            txt_p,
            cat_p,
            id_p,
            key_padding_mask=key_padding_mask,
            apply_modality_dropout=True,
        )
        fused_seq = self._combine_collaborative_and_multimodal(
            user_sequences,
            fused_seq,
        )

        user_rep = self.sequence_encoder(fused_seq, sequence_lengths)
        if self.use_short_interest:
            short_rep = self._build_short_interest_rep(
                fused_seq,
                valid_mask,
                sequence_lengths=sequence_lengths,
            )
            user_rep = self._combine_long_and_short_interest(user_rep, short_rep)
        final_item_reps = self._build_final_item_representations()
        scores = self.predictor(user_rep, final_item_reps)
        if self.use_short_score and self.short_score_alpha > 0.0:
            recent_rep = self._build_recent_item_score_rep(
                fused_seq,
                valid_mask,
                sequence_lengths=sequence_lengths,
            )
            scores = scores + self.short_score_alpha * self.predictor(
                recent_rep,
                final_item_reps,
            )
        if self.item_bias is not None:
            scores = scores + self.item_bias.weight.squeeze(-1).unsqueeze(0)

        out = {
            'scores': scores,
            'user_rep': user_rep,
            'align_loss': align_loss,
            'loss': torch.tensor(0.0, device=scores.device),
            'metrics': None,
        }

        if targets is not None:
            rec_loss = self._compute_recommendation_loss(scores, targets, user_sequences)
            out['loss'] = rec_loss + self.align_loss_weight * align_loss

            if compute_metrics:
                ks = self.config['training']['metrics']['k_values']
                seen_items = user_sequences if self.mask_seen_items else None
                out['metrics'] = self.predictor.compute_metrics(
                    scores.detach(),
                    targets.detach(),
                    ks,
                    seen_items=seen_items.detach() if seen_items is not None else None,
                )

        return out
