from __future__ import annotations

import argparse
import sys
from pathlib import Path
from urllib.parse import urlparse

from build_dataset.common.config import PROJECT_ROOT
from build_dataset.common.errors import DatasetError
from build_dataset.cve_list.repository import find_local_cve_repo
from build_dataset.augmentation.generator import augment_dataset


def non_negative_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a non-negative integer") from exc
    if number < 0:
        raise argparse.ArgumentTypeError("must be a non-negative integer")
    return number


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate synthetic CVE descriptions for underrepresented CWE-1003 labels."
    )
    parser.add_argument("--key", required=True, help="API key for the OpenAI-compatible endpoint")
    parser.add_argument("--model", required=True, help="model name accepted by the endpoint")
    parser.add_argument("--base-url", required=True, help="OpenAI-compatible API base URL")
    parser.add_argument(
        "--max-cwe-examples", required=True, type=non_negative_int,
        help="augment CWEs with fewer real examples than this threshold",
    )
    parser.add_argument(
        "--target-examples", required=True, type=non_negative_int,
        help="target real-plus-new synthetic examples per selected CWE",
    )
    parser.add_argument(
        "--output-filename", required=True,
        help="new CSV filename to create inside the adjacent synthetic/ folder",
    )
    parser.add_argument("--cve-repo", type=Path, help="local cvelistV5 directory (parent of 'cves')")
    parser.add_argument(
        "--cwe-csv", type=Path, default=PROJECT_ROOT / "1003.csv",
        help="CWE-1003 CSV file (default: ./1003.csv)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    parsed_url = urlparse(args.base_url)
    if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
        print("error: --base-url must be an HTTP(S) URL", file=sys.stderr)
        return 2
    try:
        repo = find_local_cve_repo(args.cve_repo)
        output_path = augment_dataset(
            repo=repo,
            cwe_csv=args.cwe_csv,
            api_key=args.key,
            model=args.model,
            base_url=args.base_url,
            max_cwe_examples=args.max_cwe_examples,
            target_examples=args.target_examples,
            output_filename=args.output_filename,
        )
        print(f"Synthetic dataset: {output_path}")
        return 0
    except DatasetError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"error: cannot write synthetic dataset: {exc}", file=sys.stderr)
        return 2
