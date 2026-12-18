import torch
import torch.nn as nn
import torch.nn.functional as F


class Predictor(nn.Module):
    def __init__(
        self,
        feature_dim,
        item_feature_dim=None,
        similarity_metric='cosine',
        logit_scale=20.0,
    ):
        super().__init__()
        self.item_feature_dim = item_feature_dim or feature_dim
        if self.item_feature_dim != feature_dim:
            self.item_proj = nn.Linear(self.item_feature_dim, feature_dim)
        else:
            self.item_proj = nn.Identity()

        self.user_proj = nn.Linear(feature_dim, feature_dim)
        self.sim = similarity_metric
        self.logit_scale = float(logit_scale)

    def forward(self, user_rep, item_features):
        item_features = self.item_proj(item_features)
        user_rep = self.user_proj(user_rep)

        if self.sim == 'cosine':
            user_rep = F.normalize(user_rep, dim=1)
            item_features = F.normalize(item_features, dim=1)
            return (user_rep @ item_features.t()) * self.logit_scale
        elif self.sim != 'dot':
            raise ValueError(f"Unsupported similarity: {self.sim}")

        return user_rep @ item_features.t()

    @staticmethod
    def compute_metrics(scores, targets, k_values, seen_items=None):
        if scores.numel() == 0:
            return Predictor._empty_metrics(k_values)

        scores = scores.clone()
        num_items = scores.size(1)
        batch_size = scores.size(0)
        scores[:, 0] = float('-inf')

        valid_targets = (targets > 0) & (targets < num_items)
        if not valid_targets.any():
            return Predictor._empty_metrics(k_values)

        if seen_items is not None:
            seen_items = seen_items.clone()
            valid_seen = (
                (seen_items > 0)
                & (seen_items < num_items)
                & (seen_items != targets.unsqueeze(1))
            )
            safe_seen = seen_items.masked_fill(~valid_seen, 0)
            scores.scatter_(1, safe_seen, float('-inf'))
            scores[:, 0] = float('-inf')

        safe_targets = targets.clamp(0, num_items - 1)
        target_scores = scores.gather(1, safe_targets.view(-1, 1)).squeeze(1)
        ranks = (scores > target_scores.unsqueeze(1)).sum(dim=1) + 1
        ranks = ranks[valid_targets].float()
        denom = max(int(valid_targets.sum().item()), 1)

        metrics = {}
        for k in k_values:
            hits = ranks <= min(k, num_items - 1)
            hit_sum = hits.float().sum().item()
            metrics[f"HR@{k}"] = hit_sum / denom
            metrics[f"Recall@{k}"] = hit_sum / denom
            metrics[f"NDCG@{k}"] = (
                (hits.float() / torch.log2(ranks + 1.0)).sum().item() / denom
            )
            metrics[f"MRR@{k}"] = ((hits.float() / ranks).sum().item() / denom)

        return metrics

    @staticmethod
    def _empty_metrics(k_values):
        metrics = {f"HR@{k}": 0.0 for k in k_values}
        metrics.update({f"Recall@{k}": 0.0 for k in k_values})
        metrics.update({f"NDCG@{k}": 0.0 for k in k_values})
        metrics.update({f"MRR@{k}": 0.0 for k in k_values})
        return metrics
