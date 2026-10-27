"""Checkpoint-compatible inference and metrics for the evaluation CLIs."""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import tempfile
import warnings

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from training_utils import CVECollator, LengthBucketBatchSampler, TokenizedCVEDataset

PROJECT_ROOT = Path(__file__).resolve().parent
AVERAGES = ("micro", "weighted", "macro")
CONFIG_KEYS = ("model_name", "model_revision", "num_cwe_classes", "rank", "alpha", "hidden_dimension", "dropout")


class LoRaUnit(nn.Module):
    def __init__(self, in_dim, out_dim, rank=8, alpha=16):
        super().__init__()
        self.A = nn.Linear(in_dim, rank, bias=False)
        self.B = nn.Linear(rank, out_dim, bias=False)
        self.scaling = alpha / rank
        nn.init.kaiming_normal_(self.A.weight)
        nn.init.zeros_(self.B.weight)

    def forward(self, x):
        return self.B(self.A(x)) * self.scaling


class LoRa(nn.Module):
    def __init__(self, nnmodule, rank=8, alpha=16):
        super().__init__()
        self.lora = LoRaUnit(nnmodule.in_features, nnmodule.out_features, rank, alpha)
        self.nnmodule = nnmodule
        for parameter in self.nnmodule.parameters():
            parameter.requires_grad = False

    def forward(self, x):
        return self.nnmodule(x) + self.lora(x)


class CVEtoCWE_LoRa(nn.Module):
    """Same module names, LoRA targets, head and pooling as the notebooks."""
    def __init__(self, model_name, num_cwe_classes, rank, alpha, hidden_dimension, dropout, model_revision=None):
        super().__init__()
        from transformers import AutoModel

        self.encoder = AutoModel.from_pretrained(model_name, revision=model_revision, token=False)
        for parameter in self.encoder.parameters():
            parameter.requires_grad = False
        target_modules = [
            name for name, module in self.encoder.named_modules()
            if name and name.rsplit(".", 1)[-1] in {"Wi", "Wo", "Wqkv"} and isinstance(module, nn.Linear)
        ]
        if not target_modules:
            raise ValueError("No ModernBERT LoRA target modules were found")
        for name in target_modules:
            parent_name, child_name = name.rsplit(".", 1)
            parent = self.encoder.get_submodule(parent_name)
            setattr(parent, child_name, LoRa(self.encoder.get_submodule(name), rank=rank, alpha=alpha))
        self.head = nn.Sequential(
            nn.Linear(self.encoder.config.hidden_size, hidden_dimension),
            nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dimension, num_cwe_classes),
        )

    def forward(self, input_ids, attention_mask):
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        summed = (hidden * mask).sum(dim=1, dtype=torch.float32)
        pooled = summed / mask.sum(dim=1, dtype=torch.float32).clamp_min(1.0)
        return self.head(pooled)


@torch.no_grad()
def merge_lora_layers(model):
    """Fold B @ A into each base weight once; never modify saved checkpoints."""
    for name, module in list(model.named_modules()):
        if name and isinstance(module, LoRa):
            module.nnmodule.weight.add_(module.lora.B.weight @ module.lora.A.weight, alpha=module.lora.scaling)
            parent_name, _, child_name = name.rpartition(".")
            setattr(model.get_submodule(parent_name), child_name, module.nnmodule)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def find_checkpoint(experiment_dir):
    saved_models = Path(experiment_dir) / "saved_models"
    if not saved_models.is_dir():
        raise ValueError(f"{experiment_dir}: missing saved_models directory")
    checkpoints = sorted(p for p in saved_models.iterdir() if p.is_file() and p.suffix.lower() in {".pth", ".pt"})
    if len(checkpoints) != 1:
        raise ValueError(f"{experiment_dir}: expected exactly one .pth/.pt checkpoint, found {len(checkpoints)}")
    return checkpoints[0]


def discover_experiments(results_dir):
    results_dir = Path(results_dir)
    experiments = sorted(p for p in results_dir.iterdir() if p.is_dir() and (p / "saved_models").is_dir())
    if not experiments:
        raise ValueError(f"No experiments containing saved_models found in {results_dir}")
    # Catch layout errors before resetting an existing comparison file.
    return [(p.name, find_checkpoint(p)) for p in experiments]


def read_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    required = set(CONFIG_KEYS) - {"model_revision"}
    required |= {"label_ids", "max_length", "trainable_state_dict"}
    if not isinstance(checkpoint, dict) or required - checkpoint.keys():
        missing = sorted(required - checkpoint.keys()) if isinstance(checkpoint, dict) else sorted(required)
        raise ValueError(f"{path}: incompatible checkpoint; missing metadata: {missing}")
    labels = checkpoint["label_ids"]
    if not isinstance(labels, list) or not labels or any(not isinstance(label, str) for label in labels):
        raise ValueError(f"{path}: label_ids must be a nonempty list of label names")
    if len(set(labels)) != len(labels) or checkpoint["num_cwe_classes"] != len(labels):
        raise ValueError(f"{path}: inconsistent checkpoint label mapping")
    for key in ("num_cwe_classes", "rank", "hidden_dimension", "max_length"):
        value = checkpoint[key]
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"{path}: {key} must be a positive integer")
    if not isinstance(checkpoint["model_name"], str) or not checkpoint["model_name"]:
        raise ValueError(f"{path}: model_name must be a nonempty string")
    if not isinstance(checkpoint["trainable_state_dict"], dict):
        raise ValueError(f"{path}: trainable_state_dict must be a mapping")
    return checkpoint


@dataclass
class LoadedExperiment:
    model: nn.Module
    tokenizer: object
    checkpoint: dict
    device: torch.device


def load_experiment(checkpoint_path, device):
    from transformers import AutoTokenizer

    checkpoint = read_checkpoint(checkpoint_path)
    if not checkpoint.get("model_revision"):
        warnings.warn(
            f"{checkpoint_path}: no pinned base-model revision; loading the available base model. "
            "Exact reproduction of the training encoder revision cannot be guaranteed.",
            UserWarning,
        )
    config = {key: checkpoint.get(key) for key in CONFIG_KEYS}
    model = CVEtoCWE_LoRa(**config)
    state = checkpoint["trainable_state_dict"]
    expected = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    if set(state) != expected:
        raise ValueError(f"{checkpoint_path}: LoRA/classifier parameter names do not match the saved architecture")
    incompatible = model.load_state_dict(state, strict=False)
    if incompatible.unexpected_keys or expected.intersection(incompatible.missing_keys):
        raise ValueError(f"{checkpoint_path}: could not restore every LoRA/classifier parameter")
    if "tokenizer_directory" in checkpoint:
        tokenizer_path = Path(checkpoint_path).parent / checkpoint["tokenizer_directory"]
        if not tokenizer_path.is_dir():
            raise ValueError(f"Missing saved tokenizer directory: {tokenizer_path}")
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    else:
        tokenizer = AutoTokenizer.from_pretrained(
            checkpoint["model_name"], revision=checkpoint.get("model_revision"), token=False,
        )
    model.float()
    merge_lora_layers(model)
    model.requires_grad_(False)
    model.to(device=device)
    model.eval()
    return LoadedExperiment(model, tokenizer, checkpoint, torch.device(device))


@dataclass
class SplitData:
    descriptions: list[str]
    targets: np.ndarray
    fingerprint: dict


def load_split(path, label_ids):
    path = Path(path)
    label_to_index = {label: index for index, label in enumerate(label_ids)}
    descriptions, rows = [], []
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"cve-id", "cve-description", "cwe-ids-list"}
        if required - set(reader.fieldnames or []):
            raise ValueError(f"{path}: missing CSV columns: {sorted(required - set(reader.fieldnames or []))}")
        for row_index, row in enumerate(reader, start=2):
            try:
                labels = json.loads(row["cwe-ids-list"])
            except (ValueError, TypeError) as error:
                raise ValueError(f"{path}, row {row_index}: invalid CWE label JSON") from error
            if not isinstance(labels, list) or not labels or any(not isinstance(label, str) for label in labels):
                raise ValueError(f"{path}, row {row_index}: expected a nonempty list of CWE labels")
            unknown = set(labels) - label_to_index.keys()
            if unknown:
                raise ValueError(f"{path}, row {row_index}: unknown labels: {sorted(unknown)}")
            target = np.zeros(len(label_ids), dtype=np.int8)
            for label in labels:
                target[label_to_index[label]] = 1
            descriptions.append(row["cve-description"] or "")
            rows.append(target)
    if not rows:
        raise ValueError(f"{path}: split is empty; evaluation requires a nonempty split")
    return SplitData(descriptions, np.stack(rows), {
        "path": str(path.resolve()), "sha256": sha256_file(path), "samples": len(rows),
    })


def _prediction_batches(experiment, data, batch_size, description):
    dataset = TokenizedCVEDataset(
        data.descriptions, data.targets, experiment.tokenizer, experiment.checkpoint["max_length"],
    )
    loader = DataLoader(
        dataset, batch_sampler=LengthBucketBatchSampler(dataset.lengths, batch_size),
        collate_fn=CVECollator(experiment.tokenizer), num_workers=0,
        pin_memory=(experiment.device.type == "cuda"),
    )
    experiment.model.eval()
    invalid_logits = torch.zeros((), dtype=torch.bool, device=experiment.device)
    for ids, mask, labels in tqdm(loader, desc=description, mininterval=2.0):
        with torch.inference_mode():
            logits = experiment.model(
                input_ids=ids.to(experiment.device, non_blocking=True),
                attention_mask=mask.to(experiment.device, non_blocking=True),
            )
            if logits.shape != labels.shape:
                raise ValueError(f"Model output shape {tuple(logits.shape)} does not match labels {tuple(labels.shape)}")
            invalid_logits.logical_or_(~torch.isfinite(logits).all())
            scores = torch.sigmoid(logits.float())
        # The sampler changes row order: return the targets from the same batch.
        yield scores, labels
    # Check once per split instead of synchronizing the accelerator every batch.
    if invalid_logits.item():
        raise ValueError("Model produced non-finite logits")


def iter_predictions(experiment, data, batch_size, description):
    for scores, labels in _prediction_batches(experiment, data, batch_size, description):
        yield scores.cpu().numpy(), labels.numpy().astype(np.int8)


def predict_split(experiment, data, batch_size, description):
    scores, labels = zip(*_prediction_batches(experiment, data, batch_size, description))
    return torch.cat(scores).cpu().numpy(), torch.cat(labels).numpy().astype(np.int8)


def confusion_counts(labels, predictions):
    truth = np.asarray(labels, dtype=bool)
    predictions = np.asarray(predictions, dtype=bool)
    tp = np.count_nonzero(truth & predictions, axis=0)
    fp = np.count_nonzero(~truth & predictions, axis=0)
    fn = np.count_nonzero(truth & ~predictions, axis=0)
    return np.stack((tp, fp, fn))


def metrics_from_counts(counts):
    tp, fp, fn = np.asarray(counts, dtype=np.float64)
    support = tp + fn
    per_label = np.stack((
        np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) != 0),
        np.divide(tp, support, out=np.zeros_like(tp), where=support != 0),
        np.divide(2 * tp, 2 * tp + fp + fn, out=np.zeros_like(tp), where=(2 * tp + fp + fn) != 0),
    ))
    global_tp, global_fp, global_fn = tp.sum(), fp.sum(), fn.sum()
    denominators = np.array((global_tp + global_fp, global_tp + global_fn, 2 * global_tp + global_fp + global_fn))
    micro = np.divide(
        np.array((global_tp, global_tp, 2 * global_tp)), denominators,
        out=np.zeros(3), where=denominators != 0,
    )
    weighted = (per_label * support).sum(axis=1) / support.sum() if support.sum() else np.zeros(3)
    return {
        average: dict(zip(("precision", "recall", "f1"), map(float, values)))
        for average, values in (("micro", micro), ("weighted", weighted), ("macro", per_label.mean(axis=1)))
    }


def best_threshold(labels, scores, mode="global"):
    if mode not in {"global", "per-label"}:
        raise ValueError("Threshold mode must be global or per-label")
    labels, scores = np.asarray(labels), np.asarray(scores)
    if labels.ndim != 2 or labels.shape != scores.shape or not labels.size:
        raise ValueError("Threshold search requires nonempty, matching 2D targets and scores")
    if not np.isin(labels, (0, 1)).all() or not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Threshold search requires binary targets and finite probabilities in [0, 1]")
    # Match NumPy's comparison with Python-float thresholds, including float32
    # rounding at grid boundaries. Integer probabilities compare in float64.
    dtype = scores.dtype if np.issubdtype(scores.dtype, np.floating) else np.float64
    grid = (np.arange(101) / 100).astype(dtype)
    last_positive_step = np.searchsorted(grid, scores, side="right") - 1
    keys = last_positive_step + np.arange(labels.shape[1]) * 101
    total_histogram = np.bincount(keys.ravel(), minlength=labels.shape[1] * 101).reshape(-1, 101).T
    positive_histogram = np.bincount(keys[labels.astype(bool)], minlength=labels.shape[1] * 101).reshape(-1, 101).T
    predicted = total_histogram[::-1].cumsum(axis=0)[::-1]
    true_positive = positive_histogram[::-1].cumsum(axis=0)[::-1]
    support = labels.sum(axis=0, dtype=np.int64)
    denominator = predicted + support
    per_label_f1 = np.divide(
        2 * true_positive, denominator, out=np.zeros_like(denominator, dtype=np.float64), where=denominator != 0,
    )
    if mode == "per-label":
        # Maximizing every label's F1 also maximizes their support-weighted mean.
        # Reversing the grid makes argmax select the higher threshold on ties.
        return (100 - per_label_f1[::-1].argmax(axis=0)) / 100
    weighted_f1 = (per_label_f1 * support).sum(axis=1) / max(int(support.sum()), 1)
    # Ascending grid; exact ties select the higher threshold.
    return int(np.flatnonzero(weighted_f1 == weighted_f1.max())[-1]) / 100


def validate_threshold(threshold, num_labels=None):
    values = np.asarray(threshold, dtype=np.float64)
    if values.ndim > 1 or not values.size:
        raise ValueError("Threshold must be a scalar or a nonempty one-dimensional vector")
    if values.ndim == 1 and num_labels is not None and len(values) != num_labels:
        raise ValueError(f"Threshold vector has {len(values)} entries; expected {num_labels} in checkpoint label order")
    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError("Threshold values must be finite and in [0, 1]")
    return float(values) if values.ndim == 0 else values


def format_threshold(threshold):
    return f"{float(threshold):.2f}" if np.ndim(threshold) == 0 else "per-label"


def evaluate_scores(labels, scores, threshold):
    scores = np.asarray(scores)
    dtype = scores.dtype if np.issubdtype(scores.dtype, np.floating) else np.float64
    threshold = np.asarray(validate_threshold(threshold, scores.shape[1]), dtype=dtype)
    return {"samples": len(labels), **metrics_from_counts(confusion_counts(labels, scores >= threshold))}


def evaluate_split(experiment, data, batch_size, threshold, description):
    threshold = torch.as_tensor(
        validate_threshold(threshold, len(experiment.checkpoint["label_ids"])),
        dtype=torch.float32, device=experiment.device,
    )
    counts = torch.zeros((3, len(experiment.checkpoint["label_ids"])), dtype=torch.int64, device=experiment.device)
    samples = 0
    for scores, labels in _prediction_batches(experiment, data, batch_size, description):
        truth = labels.to(experiment.device, non_blocking=True).bool()
        predictions = scores >= threshold
        counts += torch.stack((
            (truth & predictions).sum(dim=0),
            (~truth & predictions).sum(dim=0),
            (truth & ~predictions).sum(dim=0),
        ))
        samples += len(labels)
    return {"samples": samples, **metrics_from_counts(counts.cpu().numpy())}


def atomic_write_json(path, value):
    path = Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def read_results(path):
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"Missing {path}; run evaluation.py first")
    results = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(results, dict):
        raise ValueError(f"{path}: expected an experiment-name mapping")
    return results


def print_table(title, headers, rows):
    rows = [[str(value) for value in row] for row in rows]
    widths = [max(len(header), *(len(row[i]) for row in rows)) for i, header in enumerate(headers)]
    print(f"\n{title}")
    print("  ".join(header.ljust(width) for header, width in zip(headers, widths)))
    print("  ".join("-" * width for width in widths))
    for row in rows:
        print("  ".join(value.ljust(width) for value, width in zip(row, widths)))


def print_comparison(results):
    if not results:
        print("No completed evaluation results.")
        return
    for average in AVERAGES:
        rows = []
        for name, result in sorted(results.items(), key=lambda item: (-item[1]["validation"][average]["f1"], item[0])):
            values = []
            for split in ("train", "validation"):
                metrics = result.get(split)
                values.extend(f"{metrics[average][metric]:.4f}" if metrics else "--" for metric in ("precision", "recall", "f1"))
            rows.append([name, format_threshold(result["threshold"]), *values])
        print_table(f"{average.title()} metrics — sorted by validation F1", [
            "Model", "Threshold", "Train P", "Train R", "Train F1", "Val P", "Val R", "Val F1",
        ], rows)
    if any(not result.get("train") for result in results.values()):
        print("\n--: training evaluation was skipped.")


def print_test_metrics(name, threshold, metrics):
    print(f"\nModel: {name}; threshold: {format_threshold(threshold)}; test examples: {metrics['samples']:,}")
    print_table("Test metrics", ["Average", "Precision", "Recall", "F1"], [
        [average, *(f"{metrics[average][metric]:.4f}" for metric in ("precision", "recall", "f1"))]
        for average in AVERAGES
    ])


def positive_integer(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def add_common_arguments(parser):
    parser.add_argument("--results-dir", type=Path, default=PROJECT_ROOT / "results")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--batch-size", type=positive_integer, default=32)
    parser.add_argument("--device", default="auto", help="auto (CUDA, MPS, CPU), cpu, cuda[:index], or mps")


def select_device(requested):
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    device = torch.device(requested)
    if device.type == "cuda":
        if not torch.cuda.is_available() or (device.index or 0) >= torch.cuda.device_count():
            raise ValueError(f"Requested CUDA device is unavailable: {requested}")
    elif device.type == "mps":
        if not hasattr(torch.backends, "mps") or not torch.backends.mps.is_available():
            raise ValueError("Requested MPS device is unavailable")
    elif device.type != "cpu":
        raise ValueError("Supported devices are auto, cpu, cuda[:index], and mps")
    return device
