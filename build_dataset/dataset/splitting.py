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

def balanced_partition_indices(
    frame: pd.DataFrame,
    percentages: tuple[Decimal, Decimal, Decimal],
    split_sizes: tuple[int, int, int],
    seed: int,
) -> tuple[list[list[int]], list[str]]:
    """Assign CVEs to fixed-size splits while meeting per-CWE count targets."""
    row_labels = [set(value) for value in frame["cwe-ids-list"].tolist()]
    supports: Counter[str] = Counter(
        label for labels in row_labels for label in labels
    )
    total = len(row_labels)
    active_splits = [index for index, size in enumerate(split_sizes) if size > 0]
    if total == 0:
        return [[], [], []], []
    if not active_splits:
        raise DatasetError("Cannot balance a non-empty dataset across empty splits.")

    weights = [
        percentages[index] if index in active_splits else Decimal(0)
        for index in range(3)
    ]
    targets: dict[str, list[int]] = {}
    for label, support in supports.items():
        quota = proportional_counts(support, weights)
        if support >= len(active_splits):
            # Give every non-empty split at least one example of this label.
            for missing in active_splits:
                if quota[missing] != 0:
                    continue
                donors = [index for index in active_splits if quota[index] > 1]
                if not donors:
                    break
                donor = max(donors, key=lambda index: (quota[index], weights[index], -index))
                quota[donor] -= 1
                quota[missing] += 1
        else:
            # Spread scarce labels across as many requested splits as possible.
            quota = [0, 0, 0]
            preferred = sorted(active_splits, key=lambda index: (-weights[index], index))
            for index in preferred[:support]:
                quota[index] = 1
        targets[label] = quota

    rng = random.Random(seed)
    tie_order = list(range(total))
    rng.shuffle(tie_order)
    tie_rank = {row_index: rank for rank, row_index in enumerate(tie_order)}
    remaining = set(range(total))
    remaining_label_counts = supports.copy()
    assigned_by_label = {label: [0, 0, 0] for label in supports}
    remaining_capacity = list(split_sizes)
    assignments = [-1] * total

    progress = tqdm(
        total=total,
        desc="Balancing dataset",
        unit="CVE",
        dynamic_ncols=True,
    )
    while remaining:
        available_labels = [
            label for label, count in remaining_label_counts.items() if count > 0
        ]
        selected_label = min(
            available_labels,
            key=lambda label: (
                remaining_label_counts[label],
                supports[label],
                int(label.split("-")[1]),
            ),
        ) if available_labels else None

        if selected_label is None:
            candidates = sorted(remaining, key=tie_rank.__getitem__)
        else:
            candidates = [
                index for index in remaining if selected_label in row_labels[index]
            ]
            candidates.sort(key=lambda index: (
                -sum(
                    1 / max(remaining_label_counts[label], 1)
                    for label in sorted(
                        row_labels[index], key=lambda value: int(value.split("-")[1])
                    )
                ),
                tie_rank[index],
            ))

        if not candidates:
            raise DatasetError("Could not assign all CVEs while balancing CWE labels.")

        for row_index in candidates:
            if row_index not in remaining:
                continue
            possible_splits = [
                index for index, capacity in enumerate(remaining_capacity) if capacity > 0
            ]
            if not possible_splits:
                raise DatasetError("Split capacities were exhausted before all CVEs were assigned.")

            row_label_order = sorted(
                row_labels[row_index], key=lambda value: int(value.split("-")[1])
            )

            def split_score(split_index: int) -> tuple[float, float, float]:
                primary = 0
                if selected_label is not None:
                    primary = (
                        targets[selected_label][split_index]
                        - assigned_by_label[selected_label][split_index]
                    )
                secondary = sum(
                    max(
                        0,
                        targets[label][split_index]
                        - assigned_by_label[label][split_index],
                    ) / supports[label]
                    for label in row_label_order
                )
                capacity_fraction = (
                    remaining_capacity[split_index] / split_sizes[split_index]
                )
                return primary, secondary, capacity_fraction

            scores = {index: split_score(index) for index in possible_splits}
            best_score = max(scores.values())
            best_splits = [index for index in possible_splits if scores[index] == best_score]
            selected_split = rng.choice(best_splits)

            assignments[row_index] = selected_split
            remaining_capacity[selected_split] -= 1
            remaining.remove(row_index)
            for label in row_labels[row_index]:
                remaining_label_counts[label] -= 1
                assigned_by_label[label][selected_split] += 1
            progress.update()
    progress.close()

    partitions = [[], [], []]
    for row_index, split_index in enumerate(assignments):
        partitions[split_index].append(row_index)
    for partition in partitions:
        partition.sort(key=tie_rank.__getitem__)

    warnings: list[str] = []
    split_names = ("train", "validation", "test")
    for label in sorted(supports, key=lambda value: int(value.split("-")[1])):
        actual = assigned_by_label[label]
        quota = targets[label]
        if supports[label] < len(active_splits):
            actual_text = ", ".join(
                f"{split_names[index]}={actual[index]}" for index in range(3)
            )
            warnings.append(
                f"{label}: {supports[label]} CVEs available; at least {len(active_splits)} "
                f"are needed to include it in every non-empty split (one per split). "
                f"Assigned: {actual_text}."
            )
        elif actual != quota:
            required_text = ", ".join(
                f"{split_names[index]}={quota[index]}" for index in range(3)
            )
            actual_text = ", ".join(
                f"{split_names[index]}={actual[index]}" for index in range(3)
            )
            warnings.append(
                f"{label}: {supports[label]} CVEs available; balanced quota was "
                f"{required_text}, but overlapping labels/capacities yielded {actual_text}."
            )
    return partitions, warnings
