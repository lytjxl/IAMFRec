import torch
import torch.nn as nn
import torch.nn.functional as F


class Aligner(nn.Module):
    def __init__(
        self,
        feature_dim,
        input_dim=None,
        temperature=0.07,
        num_negatives=32,
    ):
        super().__init__()
        self.temperature = temperature
        self.num_negatives = num_negatives
        self.input_dim = input_dim or feature_dim

        self.img_proj = self._make_proj(self.input_dim, feature_dim)
        self.txt_proj = self._make_proj(self.input_dim, feature_dim)
        self.cat_proj = self._make_proj(self.input_dim, feature_dim)
        self.id_proj = self._make_proj(self.input_dim, feature_dim)

    @staticmethod
    def _make_proj(input_dim, feature_dim):
        return nn.Sequential(
            nn.Linear(input_dim, feature_dim),
            nn.ReLU(inplace=True),
            nn.Linear(feature_dim, feature_dim),
        )

    def forward(self, img, txt, cat, id_, use_image=True, use_text=True, use_category=True):
        proj_img, proj_txt, proj_cat, proj_id = self.project(
            img,
            txt,
            cat,
            id_,
            use_image=use_image,
            use_text=use_text,
            use_category=use_category,
        )

        active = []
        if use_image:
            active.append(proj_img)
        if use_text:
            active.append(proj_txt)
        if use_category:
            active.append(proj_cat)

        if img.size(0) < 2 or len(active) < 2:
            zero_loss = proj_img.sum() * 0.0
            return zero_loss, proj_img, proj_txt, proj_cat, proj_id

        losses = []
        for i in range(len(active)):
            for j in range(i + 1, len(active)):
                losses.append(self._info_nce_loss_sampled(active[i], active[j]))
        loss = torch.stack(losses).mean()

        return loss, proj_img, proj_txt, proj_cat, proj_id

    def project(self, img, txt, cat, id_, use_image=True, use_text=True, use_category=True):
        base = self.img_proj(img)
        proj_img = base if use_image else torch.zeros_like(base)
        proj_txt = self.txt_proj(txt) if use_text else torch.zeros_like(base)
        proj_cat = self.cat_proj(cat) if use_category else torch.zeros_like(base)
        proj_id = torch.zeros_like(base)
        return (
            proj_img,
            proj_txt,
            proj_cat,
            proj_id,
        )

    def _info_nce_loss_sampled(self, z1, z2):
        batch_size = z1.size(0)
        z1 = F.normalize(z1, dim=1)
        z2 = F.normalize(z2, dim=1)

        sim_pos = torch.sum(z1 * z2, dim=1, keepdim=True) / self.temperature

        neg_count = min(self.num_negatives, batch_size - 1)
        base = torch.arange(batch_size, device=z1.device).unsqueeze(1)
        offsets = torch.randint(1, batch_size, (batch_size, neg_count), device=z1.device)
        neg_indices = (base + offsets) % batch_size

        z2_neg = z2[neg_indices]
        sim_neg = torch.bmm(z2_neg, z1.unsqueeze(2)).squeeze(2) / self.temperature

        logits = torch.cat([sim_pos, sim_neg], dim=1)
        labels = torch.zeros(batch_size, dtype=torch.long, device=z1.device)
        return F.cross_entropy(logits, labels)
