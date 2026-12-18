import hashlib
import os
import time
from io import BytesIO
from typing import Dict

import numpy as np
import requests
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm
from transformers import CLIPModel, CLIPProcessor


IMAGE_REQUEST_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    ),
    "Accept": "image/avif,image/webp,image/apng,image/svg+xml,image/*,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Connection": "close",
}


class CLIPFeatureEncoder:
    """Extract image/text/category features with one shared CLIP space."""

    def __init__(
        self,
        model_name="openai/clip-vit-base-patch32",
        device=None,
        cache_dir=None,
        request_retries=3,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_name = model_name
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.model = CLIPModel.from_pretrained(
            model_name,
            use_safetensors=True,
        ).to(self.device)
        self.model.eval()
        self.feature_dim = int(self.model.config.projection_dim)
        self.cache_dir = cache_dir
        self.request_retries = request_retries
        if self.cache_dir:
            os.makedirs(self.cache_dir, exist_ok=True)

    def _cache_path(self, prefix, key):
        if not self.cache_dir:
            return None
        digest = hashlib.md5(key.encode("utf-8")).hexdigest()
        return os.path.join(self.cache_dir, f"{prefix}_{digest}.npy")

    def _load_cache(self, path):
        if path and os.path.exists(path):
            try:
                return np.load(path).astype(np.float32)
            except Exception:
                os.remove(path)
        return None

    def _save_cache(self, path, feat):
        if not path:
            return
        tmp_path = path + ".tmp"
        with open(tmp_path, "wb") as f:
            np.save(f, feat.astype(np.float32))
        os.replace(tmp_path, path)

    @staticmethod
    def _candidate_urls(image_url):
        urls = [image_url]
        if image_url.startswith("http://"):
            urls.append("https://" + image_url[len("http://"):])
        return urls

    def _fetch_image(self, image_url):
        last_error = None
        for url in self._candidate_urls(image_url):
            for attempt in range(self.request_retries):
                try:
                    response = requests.get(
                        url,
                        headers=IMAGE_REQUEST_HEADERS,
                        timeout=(10, 60),
                    )
                    response.raise_for_status()
                    return Image.open(BytesIO(response.content)).convert("RGB")
                except Exception as exc:
                    last_error = exc
                    if attempt < self.request_retries - 1:
                        time.sleep(min(2 ** attempt, 8))
        raise last_error

    def _load_image(self, image_source):
        if os.path.exists(image_source):
            return Image.open(image_source).convert("RGB")
        return self._fetch_image(image_source)

    def encode_image(self, image_source):
        if not image_source:
            return np.zeros(self.feature_dim, dtype=np.float32)

        cache_key = os.path.abspath(image_source) if os.path.exists(image_source) else image_source
        cache_path = self._cache_path("image", cache_key)
        cached = self._load_cache(cache_path)
        if cached is not None:
            return cached

        try:
            image = self._load_image(image_source)
            inputs = self.processor(images=image, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.no_grad():
                feat = self.model.get_image_features(**inputs)
                feat = F.normalize(feat, dim=-1)
            feat_np = feat.squeeze(0).cpu().numpy().astype(np.float32)
            self._save_cache(cache_path, feat_np)
            return feat_np
        except Exception:
            return np.zeros(self.feature_dim, dtype=np.float32)

    def encode_text(self, text):
        text = (text or "").strip()
        if not text:
            return np.zeros(self.feature_dim, dtype=np.float32)

        cache_path = self._cache_path("text", text)
        cached = self._load_cache(cache_path)
        if cached is not None:
            return cached

        inputs = self.processor(
            text=[text],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=77,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            feat = self.model.get_text_features(**inputs)
            feat = F.normalize(feat, dim=-1)
        feat_np = feat.squeeze(0).cpu().numpy().astype(np.float32)
        self._save_cache(cache_path, feat_np)
        return feat_np

    def encode_texts_batch(self, texts_dict: Dict[str, str]):
        return {
            item_id: self.encode_text(text)
            for item_id, text in tqdm(texts_dict.items(), desc="Encoding CLIP texts")
        }
