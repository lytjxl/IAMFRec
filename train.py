import argparse
import os

import torch
import yaml

from model.cmenrec import CMENRec
from trainer import Trainer
from utils import create_datasets, set_seed


def main():
    parser = argparse.ArgumentParser(description='Train IAMFRec.')
    parser.add_argument('--config', default='config/beauty.yaml', help='Training YAML file.')
    args = parser.parse_args()

    with open(args.config, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    seed = config['training'].get('seed', 2025)
    set_seed(seed)

    data_cfg = config['data']
    data_dir = data_cfg['data_dir']

    item_features = torch.load(
        os.path.join(data_dir, data_cfg['item_features']),
        weights_only=False,
    )
    sorted_item_ids = sorted(item_features.keys())
    item_features = [item_features[idx] for idx in sorted_item_ids]

    user_sequences = torch.load(
        os.path.join(data_dir, data_cfg['user_sequences']),
        weights_only=False,
    )

    train_dataset, val_dataset, test_dataset = create_datasets(
        user_sequences,
        max_seq_len=config['model']['max_seq_len'],
        split_strategy=data_cfg.get('split_strategy', 'user'),
        train_all_prefixes=data_cfg.get('train_all_prefixes', False),
        seed=seed,
    )

    model = CMENRec(config, item_features=item_features)
    model_cfg = config.get('model', {})
    if model_cfg.get('use_item_bias', False) and model_cfg.get('item_bias_init') == 'popularity':
        target_counts = torch.bincount(
            torch.tensor(train_dataset.targets, dtype=torch.long),
            minlength=len(item_features) + 1,
        ).float()
        model.initialize_item_bias_from_counts(
            target_counts,
            smoothing=model_cfg.get('item_bias_smoothing', 1.0),
            scale=model_cfg.get('item_bias_init_scale', 1.0),
        )

    trainer = Trainer(model, train_dataset, val_dataset, test_dataset, config)
    trainer.train()


if __name__ == "__main__":
    main()
