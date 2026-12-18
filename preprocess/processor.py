import json
import os
import pickle
import gc
from collections import defaultdict
from urllib.parse import urlparse

import numpy as np
import torch
from tqdm import tqdm

from .clip_encoder import CLIPFeatureEncoder


class DataProcessor:
    """Encode item features and sequences from an already prepared review set.

    Output keeps the existing item_features.pt/user_sequences.pt schema, but image,
    text, and category are CLIP vectors in one shared semantic space. id_embedding is
    a zero vector for backward compatibility; collaborative id should be learned in
    the recommendation model instead of being randomly fixed here.
    """

    def __init__(self, config):
        self.config = config
        self.batch_size = int(config.get("batch_size", 4096))
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.output_dir = config["output_dir"]
        self.data_dir = config["data_dir"]
        self.image_source = config.get("image_source", "url").lower()
        self.local_image_dir = self._resolve_local_image_dir(config.get("local_image_dir", "images"))
        self.image_exts = (".jpg", ".jpeg", ".png", ".webp", ".gif")
        self.item_to_idx = {}
        self.idx_to_item = {}

        clip_cfg = config.get("clip_encoder", {})
        cache_dir = os.path.join(self.data_dir, clip_cfg.get("cache_dir", "clip_cache"))
        self.encoder = CLIPFeatureEncoder(
            model_name=clip_cfg.get("model_name", "openai/clip-vit-base-patch32"),
            device=self.device,
            cache_dir=cache_dir,
            request_retries=int(clip_cfg.get("request_retries", 3)),
        )
        self.feat_dim = int(config.get("feature_dim", self.encoder.feature_dim))
        if self.feat_dim != self.encoder.feature_dim:
            raise ValueError(
                f"feature_dim={self.feat_dim} does not match CLIP dim "
                f"{self.encoder.feature_dim}. Use feature_dim: {self.encoder.feature_dim}."
            )

        os.makedirs(self.output_dir, exist_ok=True)

    def _data_path(self, key):
        return os.path.join(self.data_dir, self.config[key])

    def _resolve_local_image_dir(self, image_dir):
        if not image_dir:
            return ""
        if os.path.isabs(image_dir):
            return image_dir
        return os.path.join(self.data_dir, image_dir)

    def _find_local_image_path(self, asin):
        if not self.local_image_dir:
            return ""
        for ext in self.image_exts:
            path = os.path.join(self.local_image_dir, f"{asin}{ext}")
            if os.path.exists(path) and os.path.getsize(path) > 0:
                return path
        return ""

    @staticmethod
    def _read_jsonl(path):
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue

    @staticmethod
    def _first_text(value):
        if isinstance(value, str):
            return value
        if isinstance(value, list):
            parts = []
            for item in value:
                text = DataProcessor._first_text(item)
                if text:
                    parts.append(text)
            return " ".join(parts)
        return ""

    @staticmethod
    def _flatten_strings(value):
        out = []
        if isinstance(value, str):
            if value.strip():
                out.append(value.strip())
        elif isinstance(value, list):
            for item in value:
                out.extend(DataProcessor._flatten_strings(item))
        return out

    @staticmethod
    def _is_valid_image_url(img_url):
        if not isinstance(img_url, str):
            return False
        img_url = img_url.strip()
        if not img_url or img_url.upper() in {"N/A", "NA", "NONE", "NULL"}:
            return False
        parsed = urlparse(img_url)
        return parsed.scheme in {"http", "https"} and bool(parsed.netloc)

    def _normalize_review_record(self, review, line_idx):
        user_id = str(review.get("reviewerID") or review.get("user_id") or "").strip()
        item_id = str(review.get("asin") or review.get("parent_asin") or "").strip()
        timestamp = review.get("unixReviewTime") or review.get("timestamp") or 0
        if not user_id or not item_id or not timestamp:
            return None
        return {
            "user_id": user_id,
            "item_id": item_id,
            "timestamp": int(timestamp),
            "line_idx": line_idx,
        }

    def _normalize_metadata(self, item):
        asin = str(item.get("asin") or item.get("parent_asin") or "").strip()
        if not asin:
            return None

        images = item.get("images") or []
        image_url = item.get("imUrl", "")
        if isinstance(images, list) and images:
            main = next((img for img in images if img.get("variant") == "MAIN"), images[0])
            image_url = main.get("hi_res") or main.get("large") or main.get("thumb") or image_url

        categories = item.get("categories", [])
        if categories and isinstance(categories, list) and categories and isinstance(categories[0], list):
            categories = categories[0]
        category_parts = self._flatten_strings(categories)
        main_category = item.get("main_category", "")
        if main_category:
            category_parts.insert(0, str(main_category))

        title = self._first_text(item.get("title", ""))
        description = self._first_text(item.get("description", ""))
        features = self._first_text(item.get("features", ""))
        brand = item.get("brand") or item.get("store") or ""
        details = item.get("details") if isinstance(item.get("details"), dict) else {}
        detail_text = " ".join(
            f"{k}: {v}" for k, v in details.items()
            if isinstance(k, str) and isinstance(v, (str, int, float))
        )
        text = " ".join(
            part for part in [title, brand, features, description, detail_text] if str(part).strip()
        ).strip() or "Unknown Product"
        category_text = " ".join(category_parts).strip() or "Unknown Category"

        return {
            "asin": asin,
            "title": title or "Unknown Product",
            "brand": brand or "Unknown",
            "price": item.get("price", 0.0),
            "image_path": self._find_local_image_path(asin) if self.image_source == "local" else "",
            "image_url": image_url if self._is_valid_image_url(image_url) else "",
            "text": text,
            "category_text": category_text,
            "categories": category_parts,
        }

    def _load_review_records(self):
        records = []
        path = self._data_path("reviews_file")
        for line_idx, review in enumerate(tqdm(self._read_jsonl(path), desc="Reading reviews")):
            record = self._normalize_review_record(review, line_idx)
            if record:
                records.append(record)
        return records

    def _load_metadata_for(self, target_asins):
        target_asins = set(target_asins)
        out = {}
        for item in self._read_jsonl(self._data_path("metadata_file")):
            meta = self._normalize_metadata(item)
            if meta and meta["asin"] in target_asins:
                out[meta["asin"]] = meta
                if len(out) == len(target_asins):
                    break
        return out

    def _fit_item_encoder(self, all_item_ids):
        self.item_to_idx = {item_id: idx for idx, item_id in enumerate(all_item_ids)}
        self.idx_to_item = {idx: item_id for item_id, idx in self.item_to_idx.items()}

    def _process_features(self, all_item_ids):
        item_features = {}
        zero = np.zeros(self.feat_dim, dtype=np.float32)
        total_batches = (len(all_item_ids) + self.batch_size - 1) // self.batch_size

        for batch_idx in range(total_batches):
            start = batch_idx * self.batch_size
            end = min(start + self.batch_size, len(all_item_ids))
            batch_asins = all_item_ids[start:end]
            metadata = self._load_metadata_for(batch_asins)

            for asin in tqdm(batch_asins, desc=f"CLIP features {batch_idx + 1}/{total_batches}"):
                meta = metadata.get(asin, {})
                image_source = meta.get("image_path", "")
                if self.image_source != "local":
                    image_source = image_source or meta.get("image_url", "")
                image_feat = self.encoder.encode_image(image_source)
                text_feat = self.encoder.encode_text(meta.get("text", "Unknown Product"))
                category_feat = self.encoder.encode_text(meta.get("category_text", "Unknown Category"))
                item_idx = self.item_to_idx[asin]
                item_features[item_idx] = {
                    "image": image_feat,
                    "text": text_feat,
                    "category": category_feat,
                    "id_embedding": zero.copy(),
                    "combined": np.concatenate([image_feat, text_feat, zero, category_feat]).astype(np.float32),
                    "original_id": asin,
                    "metadata": {
                        "title": meta.get("title", "Unknown Product"),
                        "brand": meta.get("brand", "Unknown"),
                        "price": meta.get("price", 0.0),
                        "categories": meta.get("categories", []),
                    },
                }
            del metadata
            gc.collect()

        return item_features

    def _build_user_sequences(self, records):
        by_user = defaultdict(list)
        for record in records:
            by_user[record["user_id"]].append(
                (record["item_id"], record["timestamp"], record["line_idx"])
            )

        return {
            user_id: [
                self.item_to_idx[item]
                for item, _, _ in sorted(values, key=lambda value: (value[1], value[2]))
            ]
            for user_id, values in by_user.items()
        }

    def _save_item_encoder(self):
        path = os.path.join(self.output_dir, "item_id_encoder.pkl")
        with open(path, "wb") as f:
            pickle.dump(
                {
                    "item_to_idx": self.item_to_idx,
                    "idx_to_item": self.idx_to_item,
                    "embedding_dim": self.feat_dim,
                    "embedding_weights": torch.zeros(len(self.item_to_idx), self.feat_dim),
                    "device": self.device,
                    "note": "CLIP preprocessing uses zero fixed id features; learn item ids in model.",
                },
                f,
            )

    def _save_results(self, item_features, user_sequences_idx):
        torch.save(item_features, os.path.join(self.output_dir, "item_features.pt"))
        torch.save(user_sequences_idx, os.path.join(self.output_dir, "user_sequences.pt"))
        self._save_item_encoder()

    def process(self):
        print("=" * 60)
        print("Starting CLIP Data Processing")
        print("=" * 60)
        print(f"CLIP model: {self.encoder.model_name}")
        print(f"feature_dim: {self.feat_dim}, device: {self.device}")
        print(f"image_source: {self.image_source}, local_image_dir: {self.local_image_dir}")
        records = self._load_review_records()
        if not records:
            raise ValueError("The input reviews contain no valid interactions")
        all_item_ids = sorted({record["item_id"] for record in records})
        self._fit_item_encoder(all_item_ids)
        item_features = self._process_features(all_item_ids)
        user_sequences_idx = self._build_user_sequences(records)
        self._save_results(item_features, user_sequences_idx)
        print("CLIP preprocessing completed.")
        return item_features, user_sequences_idx
