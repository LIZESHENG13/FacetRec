"""Chronological next-item splits and batches."""

import pickle
from dataclasses import dataclass, fields
from itertools import chain

import numpy as np
import torch


def load_data(data_dir):
    """Load a trusted preprocessed interaction pickle."""
    with open(data_dir, "rb") as f:
        item_size, encoder_seq_len, user_seq = pickle.load(f)
    print(f"item_size: {item_size}, user_size: {len(user_seq)}, encoder_seq_len: {encoder_seq_len}")
    return item_size, encoder_seq_len, user_seq


@dataclass
class Prefixes:
    items: torch.Tensor
    targets: torch.Tensor
    users: torch.Tensor
    seen: torch.Tensor

    def select(self, index):
        return Prefixes(*(getattr(self, f.name)[index] for f in fields(self)))

    def __len__(self):
        return len(self.targets)


def prefix_sets(sequences, max_len, device):
    """Create the repository's training, validation, and test prefixes."""
    examples = {'train': [], 'validation': [], 'test': []}
    max_seen = max(map(len, sequences)) - 1
    for user, sequence in enumerate(sequences):
        for pos in range(1, len(sequence)):
            if pos < len(sequence) - 2:
                examples['train'].append((user, pos))
            elif pos == len(sequence) - 2:
                examples['validation'].append((user, pos))
            else:
                examples['test'].append((user, pos))
    output = {}
    for split, positions in examples.items():
        histories = np.zeros((len(positions), max_seen), dtype=np.int32)
        targets = np.empty(len(positions), dtype=np.int64)
        users = np.empty_like(targets)
        for index, (user, pos) in enumerate(positions):
            histories[index, :pos] = sequences[user][:pos][::-1]
            targets[index] = sequences[user][pos]
            users[index] = user
        seen = torch.as_tensor(histories, device=device)
        output[split] = Prefixes(
            seen[:, :max_len].contiguous().long(),
            torch.as_tensor(targets, device=device),
            torch.as_tensor(users, device=device),
            seen,
        )
    return output


class PackedPrefixes:
    """Index histories on demand from one chronological item buffer."""

    def __init__(self, items, offsets, users, positions, max_len, *, full_history):
        self._items = items
        self._offsets = offsets
        self._positions = positions
        self._lags = torch.arange(1, max_len + 1, device=items.device)
        self._full_history = full_history
        self.users = users
        self.targets = items[positions].long()

    def __len__(self):
        return len(self.targets)

    def select(self, index):
        users = self.users[index]
        end = self._positions[index]
        start = self._offsets[users]
        locations = end[:, None] - self._lags
        items = self._items[locations.clamp_min(0)].masked_fill_(locations < start[:, None], 0)
        seen = items
        if self._full_history and len(end):
            width = int((end - start).max())
            lags = torch.arange(1, width + 1, device=end.device)
            locations = end[:, None] - lags
            seen = self._items[locations.clamp_min(0)].masked_fill_(locations < start[:, None], 0)
        return Prefixes(items.long(), self.targets[index], users, seen)


def packed_prefix_sets(sequences, max_len, device, *, training=True, full_training_history=False):
    """Use linear storage with full histories for evaluation and windows for training."""
    lengths = np.fromiter(map(len, sequences), dtype=np.int64, count=len(sequences))
    max_len = min(max_len, max(0, int(lengths.max()) - 1))
    offsets = np.empty(len(lengths) + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(lengths, out=offsets[1:])
    items = np.fromiter(chain.from_iterable(sequences), dtype=np.int32, count=int(offsets[-1]))
    items = torch.as_tensor(items, device=device)
    starts = torch.as_tensor(offsets[:-1], device=device)
    ends = torch.as_tensor(offsets[1:], device=device)
    users = torch.arange(len(sequences), device=device)
    enough = torch.as_tensor(lengths, device=device)
    valid = users[enough >= 3]
    test = users[enough >= 2]
    output = {
        'validation': PackedPrefixes(items, starts, valid, ends[valid] - 2, max_len, full_history=True),
        'test': PackedPrefixes(items, starts, test, ends[test] - 1, max_len, full_history=True),
    }
    if training:
        counts = (enough - 3).clamp_min(0)
        size = int(np.maximum(lengths - 3, 0).sum())
        train_users = users.repeat_interleave(counts, output_size=size)
        first = starts + 1 - (counts.cumsum(dim=0) - counts)
        positions = torch.arange(size, device=device) + first[train_users]
        output['train'] = PackedPrefixes(items, starts, train_users, positions, max_len,
                                         full_history=full_training_history)
    return output


def chronological(items):
    """Reverse the observed prefix and keep its trailing padding in place."""
    length = items.ne(0).sum(dim=1, keepdim=True)
    positions = torch.arange(items.size(1), device=items.device)
    indices = (length - positions - 1).clamp_min(0)
    return items.gather(1, indices).masked_fill(positions >= length, 0)
