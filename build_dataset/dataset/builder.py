from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from build_dataset.common.config import OUTPUT_COLUMNS, PROJECT_ROOT
from build_dataset.common.errors import DatasetError
from build_dataset.cve_list.records import extract_cve_id, extract_description, read_cve, record_cwes
from build_dataset.cve_list.repository import find_local_cve_repo
from build_dataset.dataset.csv import write_csv
from build_dataset.dataset.cwe import load_view_cwes
from build_dataset.dataset.splitting import (
    balanced_partition_indices,
    percentage_arg,
    resolve_percentages,
    split_counts,
)
from build_dataset.dataset.synthetic import load_synthetic_csv, resolve_synthetic_path


def load_filtered_cves(
    repo: Path,
    csv_path: Path,
    allowed_cwes: set[str] | None = None,
) -> pd.DataFrame:
    """Load CVE rows whose explicit labels intersect the CWE-1003 view."""
    cves_dir = repo / "cves"
    if not cves_dir.is_dir():
        raise DatasetError(f"CVE records directory does not exist: {cves_dir}")
    if allowed_cwes is None:
        allowed_cwes = load_view_cwes(csv_path)

    rows: list[dict[str, object]] = []
    paths = sorted(cves_dir.rglob("CVE-*.json"))
    for path in tqdm(
        paths,
        desc="Reading CVE records",
        unit="CVE",
        dynamic_ncols=True,
    ):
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
    return pd.DataFrame(rows, columns=OUTPUT_COLUMNS)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Filter CVE List V5 records to the CWE IDs in 1003.csv and create "
            "seeded train/validation/test CSV files."
        )
    )
    parser.add_argument("--cve-repo", type=Path,
                        help="path to a local cvelistV5 directory (the parent of 'cves')")
    parser.add_argument("--synthetic", metavar="FILENAME",
                        help="synthetic CSV filename from the adjacent synthetic/ directory")
    parser.add_argument("--cwe-csv", type=Path, default=PROJECT_ROOT / "1003.csv",
                        help="fixed CWE-1003 CSV file (default: ./1003.csv)")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "data",
                        help="directory for dataset CSV files (default: ./data)")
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
                        help="also write data/filtered.csv before the split")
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
        allowed_cwes = load_view_cwes(csv_path)
        frame = load_filtered_cves(repo, csv_path, allowed_cwes=allowed_cwes)
        synthetic_frame = None
        if args.synthetic is not None:
            synthetic_path = resolve_synthetic_path(repo, args.synthetic)
            synthetic_frame = load_synthetic_csv(synthetic_path, allowed_cwes)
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
        if synthetic_frame is not None:
            train_frame = pd.concat([train_frame, synthetic_frame], ignore_index=True)

        output_count = 3 + int(args.keep_filtered)
        with tqdm(
            total=output_count,
            desc="Writing dataset files",
            unit="file",
            dynamic_ncols=True,
        ) as progress:
            if args.keep_filtered:
                progress.set_postfix_str("filtered.csv")
                write_csv(output_dir / "filtered.csv", frame)
                progress.update()

            for filename, output_frame in (
                ("train_dataset.csv", train_frame),
                ("val_dataset.csv", validation_frame),
                ("test_dataset.csv", test_frame),
            ):
                progress.set_postfix_str(filename)
                write_csv(output_dir / filename, output_frame)
                progress.update()

        print(f"Matched CVEs: {len(frame)}")
        if synthetic_frame is None:
            print(f"Train: {train_count} ({percentages[0]}%)")
        else:
            print(f"Real train: {train_count} ({percentages[0]}%)")
            print(f"Synthetic training examples: {len(synthetic_frame)}")
            print(f"Train CSV rows: {len(train_frame)}")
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
