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


class MultilabelMetrics:
    """Accumulate loss/F1 sufficient statistics without per-batch CPU copies."""

    def __init__(self, num_labels, device):
        self.counts = torch.zeros(3, num_labels, dtype=torch.int64, device=device)
        self.loss_sum = torch.zeros((), device=device)
        self.sample_f1_sum = torch.zeros((), device=device)
        self.examples = 0

    @torch.no_grad()
    def update(self, logits, labels, loss):
        truth = labels > 0.5
        # Equivalent to sigmoid >= 0.5 without low-precision rounding near zero.
        predictions = logits >= 0
        tp = predictions & truth
        fp = predictions & ~truth
        fn = ~predictions & truth
        self.counts += torch.stack([x.sum(dim=0) for x in (tp, fp, fn)])
        self.loss_sum += loss.detach().float() * labels.shape[0]
        sample_tp = tp.sum(dim=1)
        sample_denominator = 2 * sample_tp + fp.sum(dim=1) + fn.sum(dim=1)
        self.sample_f1_sum += (2 * sample_tp / sample_denominator.clamp_min(1)).sum()
        self.examples += labels.shape[0]

    def compute(self):
        # Transfers happen once at epoch end. CPU float64 keeps summary arithmetic precise.
        tp, fp, fn = self.counts.detach().cpu().double()
        loss_sum, sample_f1_sum = torch.stack([self.loss_sum, self.sample_f1_sum]).cpu().tolist()
        per_label = 2 * tp / (2 * tp + fp + fn).clamp_min(1)
        support = tp + fn
        return {
            "examples": self.examples,
            "loss": loss_sum / self.examples if self.examples else None,
            "micro": (2 * tp.sum() / (2 * tp + fp + fn).sum().clamp_min(1)).item(),
            "macro": per_label.mean().item(),
            "weighted": ((per_label * support).sum() / support.sum().clamp_min(1)).item(),
            "samples": sample_f1_sum / self.examples if self.examples else 0.0,
            "predicted_labels_per_example": (
                (tp + fp).sum().item() / self.examples if self.examples else 0.0
            ),
        }


def select_amp_dtype(device, precision="auto"):
    """Choose supported autocasting; CPU auto stays in float32."""
    device = torch.device(device)
    if precision not in {"auto", "float32", "float16", "bfloat16"}:
        raise ValueError("Precision must be auto, float32, float16, or bfloat16")
    if precision == "float32" or (precision == "auto" and device.type == "cpu"):
        return None
    if not torch.amp.autocast_mode.is_autocast_available(device.type):
        if precision == "auto":
            return None
        raise ValueError(f"Autocasting is unavailable on {device.type}")
    if precision == "auto":
        if device.type == "cuda":
            return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        if device.type == "mps":
            return (
                torch.bfloat16 if torch.backends.mps.is_macos_or_newer(14, 0)
                else torch.float16
            )
        return None
    dtype = getattr(torch, precision)
    if dtype == torch.bfloat16:
        if device.type == "cuda" and not torch.cuda.is_bf16_supported():
            raise ValueError("This CUDA device does not support bfloat16")
        if device.type == "mps" and not torch.backends.mps.is_macos_or_newer(14, 0):
            raise ValueError("MPS bfloat16 requires macOS 14 or later")
    return dtype
