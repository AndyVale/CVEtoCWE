"""Data preparation helpers shared by the fine-tuning notebook and its checks."""

from __future__ import annotations

import math
import random

import torch
from torch.utils.data import Dataset, Sampler


class TokenizedCVEDataset(Dataset):
    """Cache truncated, unpadded IDs once, preserving row/target correspondence."""

    def __init__(self, descriptions, targets, tokenizer, max_length, chunk_size=1024):
        if len(descriptions) != len(targets):
            raise ValueError("Descriptions and targets must have the same length")
        if max_length <= 0 or chunk_size <= 0:
            raise ValueError("Tokenization lengths must be positive")
        self.targets = torch.as_tensor(targets, dtype=torch.float32)
        self.input_ids = []
        for start in range(0, len(descriptions), chunk_size):
            encoded = tokenizer(
                descriptions[start:start + chunk_size],
                padding=False,
                truncation=True,
                max_length=max_length,
                return_attention_mask=False,
            )
            self.input_ids.extend(encoded["input_ids"])
        self.lengths = [len(ids) for ids in self.input_ids]

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, index):
        return self.input_ids[index], self.targets[index]


class LengthBucketBatchSampler(Sampler):
    """Shuffle training batches while keeping nearby sequence lengths together."""

    def __init__(self, lengths, batch_size, shuffle=False, seed=42, bucket_batches=50):
        if batch_size <= 0 or bucket_batches <= 0:
            raise ValueError("Batch and bucket sizes must be positive")
        self.lengths = lengths
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.bucket_size = batch_size * bucket_batches
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return math.ceil(len(self.lengths) / self.batch_size)

    def __iter__(self):
        indices = list(range(len(self.lengths)))
        rng = random.Random(self.seed + self.epoch)
        if self.shuffle:
            rng.shuffle(indices)
        else:
            indices.sort(key=self.lengths.__getitem__)

        batches = []
        for start in range(0, len(indices), self.bucket_size):
            bucket = indices[start:start + self.bucket_size]
            bucket.sort(key=self.lengths.__getitem__)
            batches.extend(
                bucket[offset:offset + self.batch_size]
                for offset in range(0, len(bucket), self.batch_size)
            )
        if self.shuffle:
            rng.shuffle(batches)
        yield from batches


class CVECollator:
    """Dynamically pad cached IDs using the tokenizer's padding convention."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, batch):
        ids, targets = zip(*batch)
        encoded = self.tokenizer.pad(
            [{"input_ids": row} for row in ids],
            padding=True,
            return_tensors="pt",
        )
        return encoded["input_ids"], encoded["attention_mask"], torch.stack(targets)
