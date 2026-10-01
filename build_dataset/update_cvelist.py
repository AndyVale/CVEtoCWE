#!/usr/bin/env python3
"""Update a local CVE List V5 checkout from its configured upstream."""

from __future__ import annotations

import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from build_dataset.cve_list.updater import main


if __name__ == "__main__":
    raise SystemExit(main())
