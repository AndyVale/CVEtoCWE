#!/usr/bin/env python3
"""Create seeded CSV datasets from CVE List V5 records."""

from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
import sys
from decimal import Decimal, InvalidOperation, ROUND_FLOOR
from pathlib import Path
from typing import Any, Iterable

import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUT_COLUMNS = ["cve-id", "cve-description", "cwe-ids-list"]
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
                    return description["value"]
            if candidates:
                return candidates[0]["value"]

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
                    return entry["value"]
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
    parser.add_argument("--cve-repo", type=Path, default=SCRIPT_DIR / "cvelistV5",
                        help="path to the cloned cvelistV5 Git repository (default: ./cvelistV5)")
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
    parser.add_argument("--keep-filtered", action="store_true",
                        help="also write output/filtered.csv before the split")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        percentages = resolve_percentages(
            args.train_percentage, args.validation_percentage, args.test_percentage
        )
        repo = args.cve_repo.expanduser().resolve()
        csv_path = args.cwe_csv.expanduser().resolve()
        output_dir = args.output_dir.expanduser().resolve()

        allowed_cwes = load_view_cwes(csv_path)
        ensure_repository_is_current(repo)
        cves_dir = repo / "cves"
        if not cves_dir.is_dir():
            raise DatasetError(f"CVE records directory does not exist: {cves_dir}")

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
        indices = list(range(len(frame)))
        random.Random(args.seed).shuffle(indices)
        shuffled = frame.iloc[indices].reset_index(drop=True)
        train_count, validation_count, test_count = counts
        train_end = train_count
        validation_end = train_count + validation_count

        output_dir.mkdir(parents=True, exist_ok=True)
        if args.keep_filtered:
            write_csv(output_dir / "filtered.csv", frame)

        write_csv(output_dir / "train.csv", shuffled.iloc[:train_end])
        write_csv(output_dir / "validation.csv", shuffled.iloc[train_end:validation_end])
        write_csv(output_dir / "test.csv", shuffled.iloc[validation_end:])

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
