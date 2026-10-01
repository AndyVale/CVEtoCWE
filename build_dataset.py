#!/usr/bin/env python3
"""Create seeded CSV datasets from CVE List V5 records."""

from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
import sys
import unicodedata
from collections import Counter
from decimal import Decimal, InvalidOperation, ROUND_FLOOR
from pathlib import Path
from typing import Any, Iterable

import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUT_COLUMNS = ["cve-id", "cve-description", "cwe-ids-list"]
OFFICIAL_CVE_REPO_URL = "https://github.com/CVEProject/cvelistV5.git"
CWE_CODE_RE = re.compile(r"\bCWE[-_ ]?(\d+)\b", re.IGNORECASE)
CSV_CODE_RE = re.compile(r"\s*(?:CWE[-_ ]?)?(\d+)\s*\Z", re.IGNORECASE)


class DatasetError(Exception):
    """An expected error while preparing the dataset."""


def canonical_cwe_ids(value: Any, *, allow_bare_number: bool = False) -> set[str]:
    if isinstance(value, list):
        ids: set[str] = set()
        for item in value:
            ids.update(canonical_cwe_ids(item, allow_bare_number=allow_bare_number))
        return ids
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return {f"CWE-{int(value)}"} if float(value).is_integer() else set()
    if not isinstance(value, str):
        return set()
    matches = {f"CWE-{int(match)}" for match in CWE_CODE_RE.findall(value)}
    if not matches and allow_bare_number and re.fullmatch(r"\s*\d+\s*", value):
        matches.add(f"CWE-{int(value)}")
    return matches


def load_view_cwes(csv_path: Path) -> set[str]:
    """Read the fixed CWE-1003 identifiers from the CSV's first column."""
    try:
        frame = pd.read_csv(csv_path, usecols=[0], dtype=str, encoding="utf-8-sig")
    except (OSError, pd.errors.ParserError, UnicodeError, ValueError) as exc:
        raise DatasetError(f"Cannot read CWE list {csv_path}: {exc}") from exc

    cwes: set[str] = set()
    for value in frame.iloc[:, 0].dropna():
        match = CSV_CODE_RE.fullmatch(str(value).strip())
        if match:
            cwes.add(f"CWE-{int(match.group(1))}")
    if not cwes:
        raise DatasetError(f"No CWE identifiers were found in {csv_path}")
    return cwes


def run_git(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        ["git", "-C", str(repo), *args],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if check and result.returncode:
        detail = result.stderr.strip() or result.stdout.strip()
        raise DatasetError(f"git {' '.join(args)} failed in {repo}: {detail}")
    return result


def ensure_repository_is_current(repo: Path) -> None:
    """Fetch the configured upstream and fast-forward the CVE repository."""
    if not repo.is_dir():
        raise DatasetError(f"CVE repository directory does not exist: {repo}")

    valid_repo = run_git(repo, "rev-parse", "--is-inside-work-tree", check=False)
    if valid_repo.returncode or valid_repo.stdout.strip() != "true":
        raise DatasetError(
            f"{repo} is not a working Git checkout. Point --cve-repo to a cloned "
            "cvelistV5 repository with an upstream remote."
        )

    upstream_result = run_git(
        repo, "rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}", check=False
    )
    if upstream_result.returncode:
        raise DatasetError(
            f"The current branch in {repo} has no upstream branch configured; "
            "configure one before building the dataset."
        )

    run_git(repo, "fetch", "--quiet")
    local = run_git(repo, "rev-parse", "HEAD").stdout.strip()
    upstream = run_git(repo, "rev-parse", "@{u}").stdout.strip()
    if local == upstream:
        print(f"CVE repository is up to date: {repo}")
        return

    local_is_ancestor = run_git(
        repo, "merge-base", "--is-ancestor", "HEAD", "@{u}", check=False
    )
    if local_is_ancestor.returncode == 0:
        print(f"Updating CVE repository: {repo}")
        run_git(repo, "pull", "--ff-only")
        return

    upstream_is_ancestor = run_git(
        repo, "merge-base", "--is-ancestor", "@{u}", "HEAD", check=False
    )
    if upstream_is_ancestor.returncode == 0:
        print(f"CVE repository already contains the latest upstream commit: {repo}")
        return

    raise DatasetError(
        f"The local branch in {repo} has diverged from its upstream. "
        "Resolve the checkout before building the dataset."
    )


def clone_official_cve_repo(target: Path) -> Path:
    """Ask before cloning the official CVE List into the requested location."""
    try:
        answer = input(
            f"No local cvelistV5 directory was found. Clone the official repository "
            f"into {target}? [y/N]: "
        )
    except EOFError as exc:
        raise DatasetError(
            "No local cvelistV5 directory was found and interactive input is unavailable. "
            "Run the command interactively or pass --cve-repo."
        ) from exc

    if answer.strip().lower() not in {"y", "yes"}:
        raise DatasetError("Repository cloning declined; stopping.")

    if target.exists() and (not target.is_dir() or any(target.iterdir())):
        raise DatasetError(
            f"Cannot clone into {target} because it already exists and is not empty. "
            "Choose an empty destination with --cve-repo."
        )

    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"Cloning official CVE List repository from {OFFICIAL_CVE_REPO_URL} ...")
    result = subprocess.run(
        ["git", "clone", OFFICIAL_CVE_REPO_URL, str(target)],
        check=False,
    )
    if result.returncode:
        raise DatasetError(f"git clone failed with exit code {result.returncode}.")
    if not (target / "cves").is_dir():
        raise DatasetError(f"Clone completed, but the expected directory is missing: {target / 'cves'}")
    return target


def find_local_cve_repo(repo_option: Path | None) -> Path:
    """Find a local CVE List V5-shaped directory without requiring Git metadata."""
    if repo_option is not None:
        candidates = [repo_option.expanduser().resolve()]
    else:
        bases = []
        for base in (SCRIPT_DIR, Path.cwd()):
            resolved_base = base.resolve()
            if resolved_base not in bases:
                bases.append(resolved_base)

        named_candidates = [base / "cvelistV5" for base in bases]
        direct_candidates = bases
        candidates = named_candidates + direct_candidates

    seen: set[Path] = set()
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        if (candidate / "cves").is_dir():
            return candidate

    locations = ", ".join(str(path) for path in candidates)
    print(f"Could not find a local cvelistV5 directory. Searched: {locations}.")
    target = (
        repo_option.expanduser().resolve()
        if repo_option is not None
        else (SCRIPT_DIR / "cvelistV5").resolve()
    )
    return clone_official_cve_repo(target)


def _walk(node: Any) -> Iterable[dict[str, Any]]:
    if isinstance(node, dict):
        yield node
        for value in node.values():
            yield from _walk(value)
    elif isinstance(node, list):
        for value in node:
            yield from _walk(value)


def _description_cwes(description: Any) -> set[str]:
    if not isinstance(description, dict):
        return set()
    if "cweId" in description:
        return canonical_cwe_ids(description.get("cweId"), allow_bare_number=True)
    return canonical_cwe_ids(description.get("description"))


def record_cwes(record: dict[str, Any]) -> set[str]:
    """Collect explicit CWE IDs from CVE 5 problem types and legacy records."""
    ids: set[str] = set()
    containers = record.get("containers")
    for item in _walk(containers):
        problem_types = item.get("problemTypes")
        if not isinstance(problem_types, list):
            continue
        for problem_type in problem_types:
            if not isinstance(problem_type, dict):
                continue
            descriptions = problem_type.get("descriptions", [])
            if isinstance(descriptions, list):
                for description in descriptions:
                    ids.update(_description_cwes(description))

    for item in _walk(containers):
        legacy = item.get("x_legacyV4Record")
        if not isinstance(legacy, dict):
            continue
        problemtype = legacy.get("problemtype", {})
        if not isinstance(problemtype, dict):
            continue
        for problem in problemtype.get("problemtype_data", []):
            if not isinstance(problem, dict):
                continue
            description = problem.get("description", {})
            if not isinstance(description, dict):
                continue
            for entry in description.get("description_data", []):
                if isinstance(entry, dict):
                    ids.update(canonical_cwe_ids(entry.get("value")))
    return ids


def extract_cve_id(record: dict[str, Any], path: Path) -> str:
    metadata = record.get("cveMetadata")
    if isinstance(metadata, dict) and metadata.get("cveId"):
        return str(metadata["cveId"])
    if record.get("cveId"):
        return str(record["cveId"])
    return path.stem


def clean_description(value: str) -> str:
    """Remove invisible controls and normalize unnecessary description spacing."""
    text = unicodedata.normalize("NFC", value)
    text = (
        text.replace("\r\n", "\n")
        .replace("\r", "\n")
        .replace("\x85", "\n")
        .replace("\u2028", "\n")
        .replace("\u2029", "\n")
    )
    text = "".join(
        char for char in text
        if char in "\n\t" or unicodedata.category(char) not in {"Cc", "Cf", "Cs"}
    )
    lines = [re.sub(r"\s+", " ", line).strip() for line in text.split("\n")]
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_description(record: dict[str, Any]) -> str:
    containers = record.get("containers")
    cna = containers.get("cna") if isinstance(containers, dict) else None
    if isinstance(cna, dict):
        descriptions = cna.get("descriptions", [])
        if isinstance(descriptions, list):
            candidates = [
                description for description in descriptions
                if isinstance(description, dict) and isinstance(description.get("value"), str)
            ]
            for description in candidates:
                if str(description.get("lang", "")).lower().startswith("en"):
                    return clean_description(description["value"])
            if candidates:
                return clean_description(candidates[0]["value"])

    # Older CVE records may only provide a description in their legacy fields.
    for item in _walk(containers):
        legacy = item.get("x_legacyV4Record")
        if not isinstance(legacy, dict):
            continue
        description = legacy.get("description", {})
        if not isinstance(description, dict):
            continue
        entries = description.get("description_data", [])
        if isinstance(entries, list):
            for entry in entries:
                if isinstance(entry, dict) and isinstance(entry.get("value"), str):
                    return clean_description(entry["value"])
    return ""


def read_cve(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as input_file:
            record = json.load(input_file)
    except (OSError, json.JSONDecodeError) as exc:
        raise DatasetError(f"Cannot read CVE record {path}: {exc}") from exc
    if not isinstance(record, dict):
        raise DatasetError(f"CVE record is not a JSON object: {path}")
    return record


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
    return resolved  # type: ignore[return-value]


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


def write_csv(path: Path, frame: pd.DataFrame) -> None:
    output = frame.loc[:, OUTPUT_COLUMNS].copy()
    output["cwe-ids-list"] = output["cwe-ids-list"].map(
        lambda ids: json.dumps(ids, ensure_ascii=False, separators=(",", ":"))
    )
    output.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Filter CVE List V5 records to the CWE IDs in 1003.csv and create "
            "seeded train/validation/test CSV files."
        )
    )
    parser.add_argument("--cve-repo", type=Path,
                        help="path to a local cvelistV5 directory (the parent of 'cves')")
    parser.add_argument("--update-cves", action="store_true",
                        help="check the Git upstream and pull cvelistV5 if it is behind")
    parser.add_argument("--cwe-csv", type=Path, default=SCRIPT_DIR / "1003.csv",
                        help="fixed CWE-1003 CSV file (default: ./1003.csv)")
    parser.add_argument("--output-dir", type=Path, default=SCRIPT_DIR / "output",
                        help="directory for output CSV files (default: ./output)")
    parser.add_argument("--seed", type=int, required=True, help="integer random seed for the split")
    parser.add_argument("--train-percentage", "--train-pct", dest="train_percentage",
                        type=percentage_arg, help="percentage assigned to train")
    parser.add_argument("--validation-percentage", "--validation-pct", "--val-pct",
                        dest="validation_percentage", type=percentage_arg,
                        help="percentage assigned to validation; may be 0")
    parser.add_argument("--test-percentage", "--test-pct", dest="test_percentage",
                        type=percentage_arg, help="percentage assigned to test")
    parser.add_argument("--enforce-balance", action="store_true",
                        help="balance each CWE label across the non-empty splits")
    parser.add_argument("--keep-filtered", action="store_true",
                        help="also write output/filtered.csv before the split")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        percentages = resolve_percentages(
            args.train_percentage, args.validation_percentage, args.test_percentage
        )
        csv_path = args.cwe_csv.expanduser().resolve()
        output_dir = args.output_dir.expanduser().resolve()

        repo = find_local_cve_repo(args.cve_repo)
        if args.update_cves:
            ensure_repository_is_current(repo)
        cves_dir = repo / "cves"
        if not cves_dir.is_dir():
            raise DatasetError(f"CVE records directory does not exist: {cves_dir}")
        allowed_cwes = load_view_cwes(csv_path)

        rows: list[dict[str, Any]] = []
        for path in sorted(cves_dir.rglob("CVE-*.json")):
            record = read_cve(path)
            cwe_ids = sorted(
                record_cwes(record) & allowed_cwes,
                key=lambda cwe: int(cwe.split("-")[1]),
            )
            if cwe_ids:
                rows.append({
                    "cve-id": extract_cve_id(record, path),
                    "cve-description": extract_description(record),
                    "cwe-ids-list": cwe_ids,
                })

        frame = pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
        counts = split_counts(len(frame), percentages)
        train_count, validation_count, test_count = counts

        if args.enforce_balance:
            partitions, balance_warnings = balanced_partition_indices(
                frame, percentages, counts, args.seed
            )
            train_frame, validation_frame, test_frame = [
                frame.iloc[indices].reset_index(drop=True) for indices in partitions
            ]
            for warning in balance_warnings:
                print(f"warning: {warning}", file=sys.stderr)
        else:
            indices = list(range(len(frame)))
            random.Random(args.seed).shuffle(indices)
            shuffled = frame.iloc[indices].reset_index(drop=True)
            train_end = train_count
            validation_end = train_count + validation_count
            train_frame = shuffled.iloc[:train_end]
            validation_frame = shuffled.iloc[train_end:validation_end]
            test_frame = shuffled.iloc[validation_end:]

        output_dir.mkdir(parents=True, exist_ok=True)
        if args.keep_filtered:
            write_csv(output_dir / "filtered.csv", frame)

        write_csv(output_dir / "train.csv", train_frame)
        write_csv(output_dir / "validation.csv", validation_frame)
        write_csv(output_dir / "test.csv", test_frame)

        print(f"Matched CVEs: {len(frame)}")
        print(f"Train: {train_count} ({percentages[0]}%)")
        print(f"Validation: {validation_count} ({percentages[1]}%)")
        print(f"Test: {test_count} ({percentages[2]}%)")
        print(f"Dataset files: {output_dir}")
        return 0
    except DatasetError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"error: cannot write dataset output: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
