import torch
import torch.nn as nn


class CouplingLayer(nn.Module):
    def __init__(self, feature_dim, num_heads=4, dropout=0.1):
        super().__init__()
        self.feature_dim = feature_dim
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=feature_dim,
            nhead=num_heads,
            dim_feedforward=feature_dim * 2,
            dropout=dropout,
            batch_first=True,
        )
        self.modality_encoder = nn.TransformerEncoder(encoder_layer, num_layers=1)
        self.modality_embedding = nn.Parameter(torch.empty(4, feature_dim))
        self.pool = nn.Linear(feature_dim, 1)
        self.dropout = nn.Dropout(dropout)
        self.ln = nn.LayerNorm(feature_dim)

        nn.init.normal_(self.modality_embedding, mean=0.0, std=0.02)

    def forward(
        self,
        g_proj,
        t_proj,
        cat_proj,
        fused_prev,
        key_padding_mask=None,
        use_image=True,
        use_text=True,
        use_category=True,
    ):
        active_tokens = []
        if use_image:
            active_tokens.append(g_proj)
        if use_text:
            active_tokens.append(t_proj)
        if use_category:
            active_tokens.append(cat_proj)
        active_tokens.append(fused_prev)
        tokens = torch.stack(active_tokens, dim=2)

        bsz, seq_len, num_modalities, dim = tokens.size()
        tokens = tokens.reshape(bsz * seq_len, num_modalities, dim)
        tokens = tokens + self.modality_embedding[:num_modalities].unsqueeze(0)

        encoded = self.modality_encoder(tokens)
        weights = torch.softmax(self.pool(encoded), dim=1)
        fused = (weights * encoded).sum(dim=1)
        fused = fused.view(bsz, seq_len, dim)
        fused_out = self.ln(fused_prev + self.dropout(fused))

        if key_padding_mask is not None:
            fused_out = fused_out.masked_fill(key_padding_mask.unsqueeze(-1), 0.0)

        return fused_out
