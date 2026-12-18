import argparse
import csv
import os
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from model.cmenrec import CMENRec
from trainer import sequence_collate_fn
from utils import create_datasets, set_seed


def load_config(config_path):
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def load_data(config):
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

    train_dataset, _, test_dataset = create_datasets(
        user_sequences,
        max_seq_len=config['model']['max_seq_len'],
        split_strategy=data_cfg.get('split_strategy', 'user'),
        train_all_prefixes=data_cfg.get('train_all_prefixes', False),
        seed=config['training'].get('seed', 2025),
    )
    return item_features, train_dataset, test_dataset


def initialize_train_priors(model, config, train_dataset, num_items):
    target_counts = torch.bincount(
        torch.tensor(train_dataset.targets, dtype=torch.long),
        minlength=num_items + 1,
    ).float()

    model_cfg = config.get('model', {})
    if model_cfg.get('use_item_bias', False) and model_cfg.get('item_bias_init') == 'popularity':
        model.initialize_item_bias_from_counts(
            target_counts,
            smoothing=model_cfg.get('item_bias_smoothing', 1.0),
            scale=model_cfg.get('item_bias_init_scale', 1.0),
        )


def evaluate(model, data_loader, device):
    model.eval()
    total_loss = 0.0
    total_align_loss = 0.0
    total_samples = 0
    k_values = model.config['training']['metrics']['k_values']
    metrics = {
        name: 0.0
        for k in k_values
        for name in (f'HR@{k}', f'Recall@{k}', f'NDCG@{k}', f'MRR@{k}')
    }

    with torch.inference_mode():
        pbar = tqdm(data_loader, desc='Test')
        for batch in pbar:
            batch = {
                'sequences': batch['sequences'].to(device, non_blocking=True),
                'targets': batch['targets'].to(device, non_blocking=True),
                'lengths': batch['lengths'].to(device, non_blocking=True),
            }
            batch_size = batch['targets'].size(0)
            out = model(batch['sequences'], batch['lengths'], batch['targets'])

            total_loss += out['loss'].item() * batch_size
            total_align_loss += out['align_loss'].item() * batch_size
            total_samples += batch_size
            for key, value in out['metrics'].items():
                metrics[key] += value * batch_size

            pbar.set_postfix(test_loss=total_loss / max(total_samples, 1))

    for key in metrics:
        metrics[key] /= max(total_samples, 1)

    return {
        'loss': total_loss / max(total_samples, 1),
        'align_loss': total_align_loss / max(total_samples, 1),
        **metrics,
    }


def checkpoint_config(checkpoint, fallback_config):
    return checkpoint.get('config') or fallback_config


def main():
    parser = argparse.ArgumentParser(description='Evaluate CMENRec checkpoint(s) on test set.')
    parser.add_argument('checkpoints', nargs='+', help='Checkpoint .pt file(s).')
    parser.add_argument('--config', default='config/beauty.yaml', help='Fallback config path.')
    parser.add_argument('--batch-size', type=int, default=None, help='Override test batch size.')
    parser.add_argument('--output', default=None, help='Optional output csv path.')
    parser.add_argument('--strict', action='store_true', help='Strictly load checkpoint state dict.')
    args = parser.parse_args()

    fallback_config = load_config(args.config)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    rows = []

    for checkpoint_path in args.checkpoints:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        config = checkpoint_config(checkpoint, fallback_config)
        if args.batch_size is not None:
            config['training']['batch_size'] = args.batch_size

        set_seed(config['training'].get('seed', 2025))
        item_features, train_dataset, test_dataset = load_data(config)
        model = CMENRec(config, item_features=item_features)
        initialize_train_priors(model, config, train_dataset, len(item_features))

        missing, unexpected = model.load_state_dict(
            checkpoint['model_state_dict'],
            strict=args.strict,
        )
        if missing or unexpected:
            print(
                f"[load_state_dict] {checkpoint_path} | "
                f"missing={list(missing)} | unexpected={list(unexpected)}"
            )

        model.to(device)
        test_loader = DataLoader(
            test_dataset,
            batch_size=config['training']['batch_size'],
            shuffle=False,
            collate_fn=sequence_collate_fn,
            num_workers=int(config['training'].get('num_workers', 0)),
            pin_memory=(device.type == 'cuda'),
        )

        result = evaluate(model, test_loader, device)
        epoch = checkpoint.get('epoch', '')
        row = {'checkpoint': checkpoint_path, 'epoch': epoch, **result}
        rows.append(row)
        metric_text = ', '.join(
            f"{key}={value:.4f}" for key, value in result.items()
        )
        print(f"{checkpoint_path} | epoch={epoch} | {metric_text}")

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = list(rows[0].keys()) if rows else []
        with open(output_path, 'w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print(f"Saved csv: {output_path}")


if __name__ == '__main__':
    main()
