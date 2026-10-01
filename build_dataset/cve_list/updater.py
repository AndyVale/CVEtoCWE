from __future__ import annotations

import argparse
import sys
from pathlib import Path

from build_dataset.common.errors import DatasetError
from build_dataset.cve_list.repository import ensure_repository_is_current, find_local_cve_repo


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fetch and fast-forward a local CVE List V5 checkout."
    )
    parser.add_argument(
        "--cve-repo", type=Path,
        help="path to a local cvelistV5 directory (the parent of 'cves')",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        repo = find_local_cve_repo(args.cve_repo)
        ensure_repository_is_current(repo)
        return 0
    except DatasetError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"error: cannot update CVE repository: {exc}", file=sys.stderr)
        return 2
