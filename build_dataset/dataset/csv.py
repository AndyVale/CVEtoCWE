from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from build_dataset.common.config import OUTPUT_COLUMNS

def write_csv(path: Path, frame: pd.DataFrame) -> None:
    output = frame.loc[:, OUTPUT_COLUMNS].copy()
    output["cwe-ids-list"] = output["cwe-ids-list"].map(
        lambda ids: json.dumps(ids, ensure_ascii=False, separators=(",", ":"))
    )
    output.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")
