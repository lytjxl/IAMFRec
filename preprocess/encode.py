import argparse
from pathlib import Path


DATASETS = {
    "beauty": ("Beauty", "url"),
    "toys": ("Toys", "local"),
    "games": ("Games", "local"),
    "sports": ("Sports", "local"),
}


def main():
    parser = argparse.ArgumentParser(description="Encode CLIP features from prepared Amazon reviews.")
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("--input-dir", type=Path, required=True,
                        help="Directory with qualified_reviews.jsonl and qualified_metadata.jsonl.")
    parser.add_argument("--output-dir", type=Path, help="Override the training data directory.")
    parser.add_argument("--images-dir", type=Path,
                        help="Local image directory override, resolved from the working directory.")
    parser.add_argument("--image-source", choices=("local", "url"),
                        help="Override the dataset's image source.")
    args = parser.parse_args()

    name, default_image_source = DATASETS[args.dataset]
    input_dir = args.input_dir.resolve()
    metadata_file = "qualified_metadata.jsonl"
    reviews_file = "qualified_reviews.jsonl"
    for filename in (metadata_file, reviews_file):
        if not (input_dir / filename).is_file():
            parser.error(f"Missing input file: {input_dir / filename}")

    from .processor import DataProcessor

    processor = DataProcessor({
        "data_dir": str(input_dir),
        "metadata_file": metadata_file,
        "reviews_file": reviews_file,
        "output_dir": str(args.output_dir or Path("data") / f"{name}_5core_clip"),
        "image_source": args.image_source or default_image_source,
        "local_image_dir": str(args.images_dir.resolve()) if args.images_dir else "images",
        "feature_dim": 512,
        "batch_size": 1024,
    })
    features, sequences = processor.process()
    print(f"Items: {len(features)}, users: {len(sequences)}")


if __name__ == "__main__":
    main()
