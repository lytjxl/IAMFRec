import logging
import os
import time
import csv
from datetime import datetime

import torch
import torch.optim as optim
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm


def sequence_collate_fn(batch):
    seqs = [b['sequence'] for b in batch]
    tgts = [b['target'] for b in batch]
    lengths = [len(s) for s in seqs]
    max_len = max(lengths) if lengths else 0

    padded_seqs = []
    for seq in seqs:
        padded_seqs.append(seq + [0] * (max_len - len(seq)))

    return {
        'sequences': torch.tensor(padded_seqs, dtype=torch.long),
        'targets': torch.tensor(tgts, dtype=torch.long),
        'lengths': torch.tensor(lengths, dtype=torch.long),
    }


class Trainer:
    def __init__(self, model, train_dataset, val_dataset, test_dataset, config):
        self.model = model
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)

        tcfg = config['training']
        self.grad_accum_steps = max(1, int(tcfg.get('grad_accum_steps', 1)))
        self.grad_clip_norm = tcfg.get('grad_clip_norm', None)
        self.use_ema = bool(tcfg.get('use_ema', False))
        self.ema_decay = float(tcfg.get('ema_decay', 0.999))
        self.ema_start_epoch = int(tcfg.get('ema_start_epoch', 1))
        self.ema_shadow = {}
        self.pin_memory = bool(tcfg.get('pin_memory', self.device.type == 'cuda'))
        self.non_blocking = self.pin_memory and self.device.type == 'cuda'

        loader_kwargs = self._loader_kwargs()
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=tcfg['batch_size'],
            shuffle=True,
            collate_fn=sequence_collate_fn,
            **loader_kwargs,
        )
        self.val_loader = DataLoader(
            val_dataset,
            batch_size=tcfg['batch_size'],
            shuffle=False,
            collate_fn=sequence_collate_fn,
            **loader_kwargs,
        )
        self.test_loader = DataLoader(
            test_dataset,
            batch_size=tcfg['batch_size'],
            shuffle=False,
            collate_fn=sequence_collate_fn,
            **loader_kwargs,
        )

        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=tcfg['learning_rate'],
            weight_decay=tcfg['weight_decay'],
        )

        self.log_dir = config['logging']['log_dir']
        self.save_dir = config['logging']['save_dir']
        os.makedirs(self.log_dir, exist_ok=True)
        os.makedirs(self.save_dir, exist_ok=True)

        self.exp_start_time = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.checkpoint_dir = os.path.join(self.save_dir, self.exp_start_time)
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        self.config_snapshot_file = os.path.join(self.checkpoint_dir, "config.yaml")
        self.result_file = os.path.join(
            self.checkpoint_dir,
            f"{self.exp_start_time}_cmenrec.txt",
        )
        self.result_csv_file = os.path.join(
            self.checkpoint_dir,
            f"{self.exp_start_time}_cmenrec.csv",
        )
        self.log_file = os.path.join(self.log_dir, f"{self.exp_start_time}_train.log")
        self._save_config_snapshot()
        self._init_result_file()

        self.logger = logging.getLogger('CMENRec')
        self.logger.setLevel(logging.INFO)
        self.logger.propagate = False
        self.logger.handlers.clear()

        log_file_handler = logging.FileHandler(self.log_file, encoding='utf-8')
        log_file_handler.setFormatter(
            logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        )
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(
            logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        )
        self.logger.addHandler(log_file_handler)
        self.logger.addHandler(console_handler)

        self.early_stop_patience = int(tcfg.get('early_stop_patience', 10))
        self.early_stop_count = 0
        self.best_val_loss = float('inf')
        self.best_metric = -1.0
        self.best_epoch = 0
        self.max_k = max(tcfg['metrics']['k_values'])
        self.metric_key = tcfg.get('early_stop_metric', f"NDCG@{self.max_k}")
        self.min_delta = float(tcfg.get('early_stop_min_delta', 1e-5))

        self.val_freq = int(tcfg.get('val_freq', 1))
        self.test_freq = int(tcfg.get('test_freq', 5))
        self.top_val_checkpoints = max(1, int(tcfg.get('top_val_checkpoints', 1)))
        self.model_checkpoint_freq = max(0, int(tcfg.get('model_checkpoint_freq', 5)))
        self.reevaluate_top_val_checkpoints = bool(
            tcfg.get('reevaluate_top_val_checkpoints', True)
        )
        self.candidate_checkpoints = []
        if self.use_ema:
            self._init_ema()

    def _save_config_snapshot(self):
        with open(self.config_snapshot_file, 'w', encoding='utf-8') as f:
            yaml.safe_dump(self.config, f, allow_unicode=True, sort_keys=False)

    def _loader_kwargs(self):
        num_workers = int(self.config['training'].get('num_workers', 0))
        kwargs = {
            'num_workers': num_workers,
            'pin_memory': self.pin_memory,
        }
        if num_workers > 0:
            kwargs['persistent_workers'] = True
        return kwargs

    def _init_ema(self):
        self.ema_shadow = {
            name: param.detach().clone()
            for name, param in self.model.named_parameters()
            if param.requires_grad
        }

    def _update_ema(self, epoch):
        if not self._ema_active(epoch):
            return
        decay = self.ema_decay
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                if not param.requires_grad:
                    continue
                if name not in self.ema_shadow:
                    self.ema_shadow[name] = param.detach().clone()
                    continue
                self.ema_shadow[name].mul_(decay).add_(
                    param.detach(),
                    alpha=1.0 - decay,
                )

    def _ema_active(self, epoch):
        return bool(self.use_ema and self.ema_shadow and epoch >= self.ema_start_epoch)

    def _apply_ema(self):
        backup = {}
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                if name not in self.ema_shadow:
                    continue
                backup[name] = param.detach().clone()
                param.copy_(self.ema_shadow[name].to(param.device, dtype=param.dtype))
        return backup

    def _restore_from_backup(self, backup):
        if not backup:
            return
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                if name in backup:
                    param.copy_(backup[name].to(param.device, dtype=param.dtype))

    def _checkpoint_state_dict(self, epoch):
        state = {
            key: value.detach().clone()
            for key, value in self.model.state_dict().items()
        }
        if not self._ema_active(epoch):
            return state

        model_params = dict(self.model.named_parameters())
        for name, ema_value in self.ema_shadow.items():
            if name in state and name in model_params:
                param = model_params[name]
                state[name] = ema_value.detach().to(
                    device=param.device,
                    dtype=param.dtype,
                ).clone()
        return state

    def _init_result_file(self):
        with open(self.result_file, 'w', encoding='utf-8') as f:
            f.write(f"CMENRec results | start_time: {self.exp_start_time}\n")
            f.write(f"config: {self.config}\n")
            f.write("=" * 150 + "\n")
            f.write(f"{'Epoch':<6} {'Mode':<6} {'Loss':<10} {'Align_Loss':<12} ")
            for k in self.config['training']['metrics']['k_values']:
                f.write(f"HR@{k:<6} Recall@{k:<8} NDCG@{k:<8} MRR@{k:<8} ")
            f.write("\n")
            f.write("=" * 150 + "\n")

        header = ['epoch', 'mode', 'loss', 'align_loss']
        for k in self.config['training']['metrics']['k_values']:
            header.extend([f'HR@{k}', f'Recall@{k}', f'NDCG@{k}', f'MRR@{k}'])

        with open(self.result_csv_file, 'w', encoding='utf-8', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(header)

    def _write_result(self, epoch, mode, loss, align_loss, metrics):
        with open(self.result_file, 'a', encoding='utf-8') as f:
            f.write(f"{epoch:<6} {mode:<6} {loss:<10.4f} {align_loss:<12.4f} ")
            for k in self.config['training']['metrics']['k_values']:
                f.write(
                    f"{metrics.get(f'HR@{k}', 0.0):<8.4f} "
                    f"{metrics.get(f'Recall@{k}', 0.0):<10.4f} "
                    f"{metrics.get(f'NDCG@{k}', 0.0):<10.4f} "
                    f"{metrics.get(f'MRR@{k}', 0.0):<10.4f} "
                )
            f.write("\n")

        row = [epoch, mode, f"{loss:.6f}", f"{align_loss:.6f}"]
        for k in self.config['training']['metrics']['k_values']:
            row.extend([
                f"{metrics.get(f'HR@{k}', 0.0):.6f}",
                f"{metrics.get(f'Recall@{k}', 0.0):.6f}",
                f"{metrics.get(f'NDCG@{k}', 0.0):.6f}",
                f"{metrics.get(f'MRR@{k}', 0.0):.6f}",
            ])

        with open(self.result_csv_file, 'a', encoding='utf-8', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(row)

    def _to_device(self, batch):
        return {
            'sequences': batch['sequences'].to(self.device, non_blocking=self.non_blocking),
            'targets': batch['targets'].to(self.device, non_blocking=self.non_blocking),
            'lengths': batch['lengths'].to(self.device, non_blocking=self.non_blocking),
        }

    def _empty_train_metrics(self):
        metrics = {}
        for k in self.config['training']['metrics']['k_values']:
            metrics[f"HR@{k}"] = 0.0
            metrics[f"Recall@{k}"] = 0.0
            metrics[f"NDCG@{k}"] = 0.0
            metrics[f"MRR@{k}"] = 0.0
        return metrics

    def train_epoch(self, epoch):
        self.model.train()
        total_loss = 0.0
        total_align_loss = 0.0
        total_samples = 0

        self.optimizer.zero_grad(set_to_none=True)
        pbar = tqdm(self.train_loader, desc=f"Training Epoch {epoch}")
        num_batches = len(self.train_loader)

        for step, raw_batch in enumerate(pbar, start=1):
            batch = self._to_device(raw_batch)
            batch_size = batch['targets'].size(0)

            out = self.model(
                batch['sequences'],
                batch['lengths'],
                batch['targets'],
                compute_metrics=False,
            )
            loss = out['loss'] / self.grad_accum_steps
            loss.backward()

            should_step = (step % self.grad_accum_steps == 0) or (step == num_batches)
            if should_step:
                if self.grad_clip_norm is not None:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        float(self.grad_clip_norm),
                    )
                self.optimizer.step()
                self._update_ema(epoch)
                self.optimizer.zero_grad(set_to_none=True)

            total_loss += out['loss'].item() * batch_size
            total_align_loss += out['align_loss'].item() * batch_size
            total_samples += batch_size

            avg_loss = total_loss / max(total_samples, 1)
            avg_align = total_align_loss / max(total_samples, 1)
            pbar.set_postfix(loss=avg_loss, align_loss=avg_align)

        avg_loss = total_loss / max(total_samples, 1)
        avg_align = total_align_loss / max(total_samples, 1)
        self._write_result(epoch, "Train", avg_loss, avg_align, self._empty_train_metrics())
        self.logger.info(
            f"Epoch {epoch} - Train Loss: {avg_loss:.4f} | Align Loss: {avg_align:.4f}"
        )
        return avg_loss

    def evaluate(self, data_loader, epoch, mode="val", use_ema=True):
        ema_backup = None
        if use_ema and self._ema_active(epoch):
            ema_backup = self._apply_ema()

        self.model.eval()
        total_loss = 0.0
        total_align_loss = 0.0
        total_samples = 0
        metrics = self._empty_train_metrics()

        try:
            with torch.inference_mode():
                pbar = tqdm(data_loader, desc=f"{mode.capitalize()} Epoch {epoch}")
                for raw_batch in pbar:
                    batch = self._to_device(raw_batch)
                    batch_size = batch['targets'].size(0)
                    out = self.model(batch['sequences'], batch['lengths'], batch['targets'])

                    total_loss += out['loss'].item() * batch_size
                    total_align_loss += out['align_loss'].item() * batch_size
                    total_samples += batch_size

                    for key, value in out['metrics'].items():
                        metrics[key] += value * batch_size

                    pbar.set_postfix(**{f"{mode}_loss": total_loss / max(total_samples, 1)})
        finally:
            self._restore_from_backup(ema_backup)

        avg_loss = total_loss / max(total_samples, 1)
        avg_align_loss = total_align_loss / max(total_samples, 1)
        for key in metrics:
            metrics[key] /= max(total_samples, 1)

        self._write_result(epoch, mode.capitalize(), avg_loss, avg_align_loss, metrics)
        metric_str = ", ".join([f"{key}={value:.4f}" for key, value in metrics.items()])
        self.logger.info(
            f"Epoch {epoch} - {mode.capitalize()} Loss: {avg_loss:.4f} "
            f"| Align Loss: {avg_align_loss:.4f}"
        )
        if use_ema and self._ema_active(epoch):
            self.logger.info(
                f"Epoch {epoch} - {mode.capitalize()} evaluated with EMA "
                f"(decay={self.ema_decay}, start_epoch={self.ema_start_epoch})"
            )
        self.logger.info(f"Epoch {epoch} - {mode.capitalize()} Metrics: {metric_str}")

        return avg_loss, metrics

    def save_model(self, epoch, is_best=False):
        model_name = "best_model.pt" if is_best else f"model_epoch_{epoch}.pt"
        save_path = os.path.join(self.checkpoint_dir, model_name)
        torch.save({
            'epoch': epoch,
            'model_state_dict': self._checkpoint_state_dict(epoch),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_val_loss': self.best_val_loss,
            'best_metric': self.best_metric,
            'config': self.config,
            'ema_used': self._ema_active(epoch),
        }, save_path)
        self.logger.info(f"[Model Saved] Epoch {epoch} -> {save_path}")

    def save_candidate_model(self, epoch, val_loss, metric):
        if len(self.candidate_checkpoints) >= self.top_val_checkpoints:
            worst = min(self.candidate_checkpoints, key=lambda x: x['metric'])
            if metric <= worst['metric']:
                return
            self.candidate_checkpoints.remove(worst)
            if os.path.exists(worst['path']):
                os.remove(worst['path'])

        save_path = os.path.join(self.checkpoint_dir, f"top_val_epoch_{epoch}.pt")
        torch.save({
            'epoch': epoch,
            'model_state_dict': self._checkpoint_state_dict(epoch),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'val_loss': val_loss,
            'metric_key': self.metric_key,
            'metric': metric,
            'config': self.config,
            'ema_used': self._ema_active(epoch),
        }, save_path)
        self.candidate_checkpoints.append({
            'epoch': epoch,
            'path': save_path,
            'metric': metric,
            'val_loss': val_loss,
        })
        self.candidate_checkpoints.sort(key=lambda x: x['metric'], reverse=True)
        self.logger.info(
            f"[Candidate Saved] Epoch {epoch} | {self.metric_key}: {metric:.4f} "
            f"-> {save_path}"
        )

    def evaluate_candidate_checkpoints(self):
        if not self.candidate_checkpoints:
            self.logger.warning("No candidate checkpoints found for re-evaluation.")
            return

        self.logger.info("=" * 50)
        self.logger.info(
            f"Re-evaluating top {len(self.candidate_checkpoints)} validation checkpoints"
        )

        for rank, candidate in enumerate(self.candidate_checkpoints, start=1):
            checkpoint = torch.load(candidate['path'], map_location=self.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            test_loss, test_metrics = self.evaluate(
                self.test_loader,
                candidate['epoch'],
                mode=f"top{rank}_test",
                use_ema=False,
            )
            metric_str = ", ".join(
                [f"{key}={value:.4f}" for key, value in test_metrics.items()]
            )
            self.logger.info(
                f"Top-{rank} val checkpoint | epoch {candidate['epoch']} | "
                f"val {self.metric_key}: {candidate['metric']:.4f} | "
                f"test loss: {test_loss:.4f} | {metric_str}"
            )

    def train(self):
        start_time = time.time()
        self.logger.info("=" * 50)
        self.logger.info(
            f"CMENRec training started | device: {self.device} "
            f"| epochs: {self.config['training']['epochs']}"
        )
        self.logger.info(
            f"grad_accum_steps: {self.grad_accum_steps} | result_file: {self.result_file}"
        )
        self.logger.info(
            f"use_ema: {self.use_ema} | ema_decay: {self.ema_decay} "
            f"| ema_start_epoch: {self.ema_start_epoch}"
        )
        self.logger.info(f"checkpoint_dir: {self.checkpoint_dir}")
        self.logger.info(f"config_snapshot: {self.config_snapshot_file}")
        self.logger.info(f"log_file: {self.log_file}")
        self.logger.info("=" * 50)

        try:
            for epoch in range(1, self.config['training']['epochs'] + 1):
                self.train_epoch(epoch)
                is_best_epoch = False

                if epoch % self.val_freq == 0:
                    val_loss, val_metrics = self.evaluate(self.val_loader, epoch, mode="val")
                    current_metric = val_metrics[self.metric_key]
                    self.save_candidate_model(epoch, val_loss, current_metric)

                    if current_metric > self.best_metric + self.min_delta:
                        self.best_metric = current_metric
                        self.best_val_loss = val_loss
                        self.best_epoch = epoch
                        self.early_stop_count = 0
                        is_best_epoch = True
                        self.save_model(epoch, is_best=True)
                    else:
                        self.early_stop_count += 1
                        self.logger.warning(
                            f"Early stop count: {self.early_stop_count}/"
                            f"{self.early_stop_patience} "
                            f"({self.metric_key}: {current_metric:.4f}, "
                            f"best: {self.best_metric:.4f})"
                        )

                    if self.early_stop_count >= self.early_stop_patience:
                        self.logger.info(
                            f"Early stopping triggered after "
                            f"{self.early_stop_patience} non-improving validations."
                        )
                        break

                if self.test_freq > 0 and epoch % self.test_freq == 0:
                    self.evaluate(self.test_loader, epoch, mode="test")

                if (
                    self.model_checkpoint_freq > 0
                    and epoch % self.model_checkpoint_freq == 0
                    and not is_best_epoch
                ):
                    self.save_model(epoch)

        except Exception as e:
            self.logger.error(f"Training failed: {str(e)}", exc_info=True)
            raise

        self.logger.info("=" * 50)
        self.logger.info(f"Training finished | elapsed: {time.time() - start_time:.1f}s")
        self.logger.info(
            f"Best model: Epoch {self.best_epoch} | best {self.metric_key}: "
            f"{self.best_metric:.4f}"
        )
        if self.reevaluate_top_val_checkpoints:
            self.evaluate_candidate_checkpoints()

        best_model_path = os.path.join(self.checkpoint_dir, "best_model.pt")
        final_epoch = self.best_epoch
        if os.path.exists(best_model_path):
            checkpoint = torch.load(best_model_path, map_location=self.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
        else:
            self.logger.warning("No best_model.pt found; evaluating the current model.")
            final_epoch = epoch

        final_test_loss, final_test_metrics = self.evaluate(
            self.test_loader,
            final_epoch,
            mode="test",
        )
        final_metric_str = ", ".join(
            [f"{key}={value:.4f}" for key, value in final_test_metrics.items()]
        )
        self.logger.info("=" * 50)
        self.logger.info(f"Final test result (epoch {final_epoch}):")
        self.logger.info(
            f"Test Loss: {final_test_loss:.4f} | Test Metrics: {final_metric_str}"
        )
        self.logger.info(f"Full results saved to: {self.result_file}")
        self.logger.info("=" * 50)
