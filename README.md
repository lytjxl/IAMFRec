# IAMFRec

IAMFRec is a multimodal sequential recommender that fuses image, text, and
category features with a cross-modal Transformer and adaptive pooling. The
fusion block also receives the previous fused representation, which is
initialized from the three content modalities.

## Setup

Use Python 3.10 and install the training dependencies:

```bash
python -m pip install -r requirements.txt
```

## Data and Training

### Optional CLIP Encoding

Install the encoding dependencies and pass a directory containing the
already prepared `qualified_reviews.jsonl` and `qualified_metadata.jsonl`:

```bash
python -m pip install -r preprocess/requirements.txt
python -m preprocess.encode games --input-dir /path/to/qualified/Games
```

The encoder uses `openai/clip-vit-base-patch32` to produce 512-dimensional
image, text, and category features. The default image source is the metadata
URL for Beauty and local `images/<asin>.<ext>` files for Toys, Games, and Sports.
Use `--images-dir` to point to a different local directory or
`--image-source` to change the source. Missing images produce zero vectors.
The command writes `item_features.pt`, `user_sequences.pt`, and
`item_id_encoder.pkl` to the corresponding training data directory below.
Review filtering and 5-core extraction are upstream steps.

### Training

From the repository root, place each preprocessed dataset under `data/` in
the directory shown below. Each directory must contain `item_features.pt`
(an item-indexed dictionary of image, text, and category vectors) and
`user_sequences.pt` (user interaction sequences using the same item indices).

| Dataset | Data directory | Config | Fusion layers | Short-term score weight |
| --- | --- | --- | ---: | ---: |
| Beauty | `data/Beauty_5core_clip` | `config/beauty.yaml` | 2 | 0.1 |
| Toys | `data/Toys_5core_clip` | `config/toys.yaml` | 2 | 0.3 |
| Games | `data/Games_5core_clip` | `config/games.yaml` | 1 | 0.2 |
| Sports | `data/Sports_5core_clip` | `config/sports.yaml` | 1 | 0.1 |

Run training with the configuration for your dataset:

```bash
python train.py --config config/games.yaml
```

The YAML files use the hyperparameters from the corresponding historical
experiments. Training with the released three-modality implementation produces
new checkpoints and metrics. Each run saves its configuration and outputs under
`results/` and writes a training log under `logs/`.
