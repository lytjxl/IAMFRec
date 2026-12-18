import random

import torch
from torch.utils.data import Dataset


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


class SequenceDataset(Dataset):
    def __init__(
        self,
        user_sequences,
        max_seq_len=50,
        mode="train",
        split_strategy="user",
        train_all_prefixes=False,
    ):
        self.seqs = []
        self.targets = []
        self.mode = mode

        for seq in user_sequences.values():
            if len(seq) < 2:
                continue

            if mode == "train" and train_all_prefixes:
                self._add_prefix_train_samples(seq, max_seq_len)
                continue

            sample = self._build_single_sample(seq, mode, split_strategy)
            if sample is None:
                continue
            hist, tgt = sample
            self._append_sample(hist, tgt, max_seq_len)

    def _add_prefix_train_samples(self, seq, max_seq_len):
        if len(seq) < 4:
            return
        for target_pos in range(1, len(seq) - 2):
            hist = seq[:target_pos]
            tgt = seq[target_pos]
            self._append_sample(hist, tgt, max_seq_len)

    @staticmethod
    def _build_single_sample(seq, mode, split_strategy):
        if mode == "train":
            if split_strategy == "leave_one_out":
                if len(seq) < 4:
                    return None
                return seq[:-3], seq[-3]
            if len(seq) < 3:
                return None
            return seq[:-2], seq[-2]

        if mode == "val":
            if split_strategy == "leave_one_out":
                if len(seq) < 3:
                    return None
                return seq[:-2], seq[-2]
            return seq[:-1], seq[-1]

        if mode == "test":
            return seq[:-1], seq[-1]

        raise ValueError(f"Invalid mode: {mode}")

    def _append_sample(self, hist, tgt, max_seq_len):
        if not hist:
            return
        if len(hist) > max_seq_len:
            hist = hist[-max_seq_len:]

        self.seqs.append([x + 1 for x in hist])
        self.targets.append(tgt + 1)

    def __len__(self):
        return len(self.seqs)

    def __getitem__(self, idx):
        return {'sequence': self.seqs[idx], 'target': self.targets[idx]}


def create_datasets(
    user_sequences,
    max_seq_len=50,
    split_strategy="user",
    train_all_prefixes=False,
    seed=None,
):
    if split_strategy == "leave_one_out":
        train_dataset = SequenceDataset(
            user_sequences,
            max_seq_len,
            mode="train",
            split_strategy=split_strategy,
            train_all_prefixes=train_all_prefixes,
        )
        val_dataset = SequenceDataset(
            user_sequences,
            max_seq_len,
            mode="val",
            split_strategy=split_strategy,
        )
        test_dataset = SequenceDataset(
            user_sequences,
            max_seq_len,
            mode="test",
            split_strategy=split_strategy,
        )
    elif split_strategy == "user":
        user_ids = list(user_sequences.keys())
        rng = random.Random(seed)
        rng.shuffle(user_ids)

        total = len(user_ids)
        train_split = int(total * 0.7)
        val_split = int(total * 0.8)

        train_users = set(user_ids[:train_split])
        val_users = set(user_ids[train_split:val_split])
        test_users = set(user_ids[val_split:])

        train_seq = {u: user_sequences[u] for u in train_users}
        val_seq = {u: user_sequences[u] for u in val_users}
        test_seq = {u: user_sequences[u] for u in test_users}

        train_dataset = SequenceDataset(
            train_seq,
            max_seq_len,
            mode="train",
            split_strategy=split_strategy,
        )
        val_dataset = SequenceDataset(
            val_seq,
            max_seq_len,
            mode="val",
            split_strategy=split_strategy,
        )
        test_dataset = SequenceDataset(
            test_seq,
            max_seq_len,
            mode="test",
            split_strategy=split_strategy,
        )
    else:
        raise ValueError(f"Unsupported split_strategy: {split_strategy}")

    print(
        f"Split strategy: {split_strategy} | "
        f"Train size: {len(train_dataset)} | "
        f"Val size: {len(val_dataset)} | "
        f"Test size: {len(test_dataset)}"
    )
    return train_dataset, val_dataset, test_dataset
