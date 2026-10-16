from __future__ import annotations

import argparse
import random
from collections import Counter
from decimal import Decimal, InvalidOperation, ROUND_FLOOR

import pandas as pd
from tqdm import tqdm

from build_dataset.common.errors import DatasetError

def percentage_arg(value: str) -> Decimal:
    try:
        percentage = Decimal(value)
    except InvalidOperation as exc:
        raise argparse.ArgumentTypeError("must be a number from 0 to 100") from exc
    if not percentage.is_finite() or percentage < 0 or percentage > 100:
        raise argparse.ArgumentTypeError("must be a number from 0 to 100")
    return percentage

def resolve_percentages(
    train: Decimal | None,
    validation: Decimal | None,
    test: Decimal | None,
) -> tuple[Decimal, Decimal, Decimal]:
    values: list[Decimal | None] = [train, validation, test]
    supplied = sum(value is not None for value in values)
    if supplied < 2:
        raise DatasetError("Provide percentages for at least two of train, validation, and test.")

    if supplied == 2:
        missing_index = values.index(None)
        values[missing_index] = Decimal(100) - sum(
            (value for value in values if value is not None), Decimal(0)
        )

    resolved = tuple(value for value in values if value is not None)
    if any(value < 0 or value > 100 for value in resolved):
        raise DatasetError("The inferred percentage must be between 0 and 100.")
    if sum(resolved, Decimal(0)) != Decimal(100):
        raise DatasetError("Train, validation, and test percentages must sum to 100.")
    return resolved

def split_counts(
    total: int, percentages: tuple[Decimal, Decimal, Decimal]
) -> tuple[int, int, int]:
    expected = [Decimal(total) * percentage / Decimal(100) for percentage in percentages]
    counts = [int(value.to_integral_value(rounding=ROUND_FLOOR)) for value in expected]
    remaining = total - sum(counts)
    order = sorted(range(3), key=lambda i: (-(expected[i] - counts[i]), i))
    for index in order[:remaining]:
        counts[index] += 1
    return counts[0], counts[1], counts[2]

def proportional_counts(total: int, weights: list[Decimal]) -> list[int]:
    weight_total = sum(weights, Decimal(0))
    if total == 0 or weight_total == 0:
        return [0] * len(weights)
    expected = [Decimal(total) * weight / weight_total for weight in weights]
    counts = [int(value.to_integral_value(rounding=ROUND_FLOOR)) for value in expected]
    remaining = total - sum(counts)
    order = sorted(range(len(weights)), key=lambda i: (-(expected[i] - counts[i]), i))
    for index in order[:remaining]:
        counts[index] += 1
    return counts

def partition_indices(
    frame: pd.DataFrame,
    percentages: tuple[Decimal, Decimal, Decimal],
    split_sizes: tuple[int, int, int],
    seed: int,
    *,
    balance_labels: bool = False,
) -> tuple[list[list[int]], list[str]]:
    """Keep identical texts together, prioritizing single/multi-label quotas.

    Rows and their labels are never merged. Only exact equality of the already
    cleaned description is used; near-duplicates are independent groups.
    Per-CWE balancing is a secondary objective when explicitly requested.
    """
    total = len(frame)
    if sum(split_sizes) != total or any(size < 0 for size in split_sizes):
        raise DatasetError("Split sizes must be non-negative and sum to the number of CVEs.")
    if not total:
        return [[], [], []], []
    active_splits = [i for i, size in enumerate(split_sizes) if size]
    weights = [percentages[i] if i in active_splits else Decimal(0) for i in range(3)]
    row_labels = [set(labels) for labels in frame["cwe-ids-list"].tolist()]
    numeric_order = lambda label: int(label.split("-")[1])
    supports = Counter(label for labels in row_labels for label in sorted(labels, key=numeric_order))

    total_multi = sum(len(labels) > 1 for labels in row_labels)
    multi_targets = proportional_counts(total_multi, weights)
    # Largest-remainder rounding can occasionally exceed a split's capacity.
    excess = sum(max(0, multi_targets[i] - split_sizes[i]) for i in range(3))
    multi_targets = [min(multi_targets[i], split_sizes[i]) for i in range(3)]
    for _ in range(excess):
        available = [i for i in active_splits if multi_targets[i] < split_sizes[i]]
        selected = max(available, key=lambda i: (
            total_multi * weights[i] / sum(weights) - multi_targets[i], -i,
        ))
        multi_targets[selected] += 1
    strata_targets = [
        (split_sizes[i] - multi_targets[i], multi_targets[i]) for i in range(3)
    ]

    label_targets = {}
    if balance_labels:
        for label, support in supports.items():
            quota = proportional_counts(support, weights)
            if support >= len(active_splits):
                for missing in active_splits:
                    if quota[missing]:
                        continue
                    donors = [i for i in active_splits if quota[i] > 1]
                    donor = max(donors, key=lambda i: (quota[i], weights[i], -i))
                    quota[donor] -= 1
                    quota[missing] += 1
            else:
                quota = [0, 0, 0]
                preferred = sorted(active_splits, key=lambda i: (-weights[i], i))
                for i in preferred[:support]:
                    quota[i] = 1
            label_targets[label] = quota

    descriptions = (
        frame["cve-description"].tolist() if "cve-description" in frame
        else list(range(total))
    )
    groups_by_description = {}
    for index, description in enumerate(descriptions):
        groups_by_description.setdefault(description, []).append(index)
    groups = []
    for indices in groups_by_description.values():
        multi = sum(len(row_labels[i]) > 1 for i in indices)
        labels = Counter(
            label for i in indices for label in sorted(row_labels[i], key=numeric_order)
        )
        groups.append((indices, (len(indices) - multi, multi), labels))

    rng = random.Random(seed)
    rng.shuffle(groups)
    # Place indivisible large groups first, then rare labels if requested.
    groups.sort(key=lambda group: (
        -len(group[0]),
        min((supports[label] for label in group[2]), default=total) if balance_labels else 0,
        -group[1][1],
    ))
    assigned_strata = [[0, 0] for _ in range(3)]
    assigned_labels = [Counter() for _ in range(3)]
    partitions = [[], [], []]
    for indices, strata, labels in tqdm(
        groups, desc="Splitting description groups", unit="group", dynamic_ncols=True,
    ):
        def score(split):
            overflow = 0.0
            fill = 0.0
            for kind in range(2):
                target = strata_targets[split][kind]
                before = assigned_strata[split][kind] - target
                after = before + strata[kind]
                # Exceeding a stratum quota takes priority over CWE balancing.
                overflow += (max(after, 0) ** 2 - max(before, 0) ** 2) / max(target, 1)
                fill += (after ** 2 - before ** 2) / max(target, 1)
            label_cost = 0.0
            if balance_labels:
                for label, count in labels.items():
                    before = assigned_labels[split][label] - label_targets[label][split]
                    label_cost += ((before + count) ** 2 - before ** 2) / supports[label]
            return overflow, label_cost, fill

        scores = {i: score(i) for i in active_splits}
        best = min(scores.values())
        selected = rng.choice([i for i in active_splits if scores[i] == best])
        partitions[selected].extend(indices)
        for kind in range(2):
            assigned_strata[selected][kind] += strata[kind]
        assigned_labels[selected].update(labels)
    for partition in partitions:
        rng.shuffle(partition)

    names = ("train", "validation", "test")
    def describe(counts):
        return ", ".join(f"{names[i]}={counts[i]}" for i in range(3))

    warnings = []
    actual_sizes = [len(partition) for partition in partitions]
    if actual_sizes != list(split_sizes):
        warnings.append(
            "Keeping identical-description groups intact yielded approximate split sizes. "
            f"Targets: {describe(split_sizes)}. Actual: {describe(actual_sizes)}."
        )
    actual_multi = [counts[1] for counts in assigned_strata]
    if actual_multi != multi_targets:
        warnings.append(
            "Multi-label groups yielded approximate quotas. "
            f"Targets: {describe(multi_targets)}. Actual: {describe(actual_multi)}."
        )
    if balance_labels:
        for label in sorted(supports, key=numeric_order):
            actual = [counts[label] for counts in assigned_labels]
            if supports[label] < len(active_splits):
                warnings.append(
                    f"{label}: {supports[label]} CVEs available; at least {len(active_splits)} "
                    f"are needed to include it in every non-empty split. Assigned: {describe(actual)}."
                )
            elif actual != label_targets[label]:
                warnings.append(
                    f"{label}: balanced quota was {describe(label_targets[label])}, "
                    "but identical-description groups and higher-priority multi-label quotas "
                    f"yielded {describe(actual)}."
                )
    return partitions, warnings


def balanced_partition_indices(
    frame: pd.DataFrame,
    percentages: tuple[Decimal, Decimal, Decimal],
    split_sizes: tuple[int, int, int],
    seed: int,
) -> tuple[list[list[int]], list[str]]:
    """Add per-CWE balancing after exact-text grouping and multi-label balancing."""
    return partition_indices(frame, percentages, split_sizes, seed, balance_labels=True)
