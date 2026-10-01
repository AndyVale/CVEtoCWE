#!/usr/bin/env python3
"""Create seeded train, validation, and test CSVs from CVE List V5."""

from __future__ import annotations

import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from build_dataset.dataset.builder import main


if __name__ == "__main__":
    raise SystemExit(main())
