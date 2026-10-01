from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from build_dataset.common.config import OUTPUT_COLUMNS

def serialize_csv(frame: pd.DataFrame) -> str:
    output = frame.loc[:, OUTPUT_COLUMNS].copy()
    output["cwe-ids-list"] = output["cwe-ids-list"].map(
        lambda ids: json.dumps(ids, ensure_ascii=False, separators=(",", ":"))
    )
    return output.to_csv(index=False, lineterminator="\n")


def write_csv(path: Path, frame: pd.DataFrame) -> None:
    path.write_text(serialize_csv(frame), encoding="utf-8")


def write_new_csv(path: Path, frame: pd.DataFrame) -> None:
    """Create a CSV without replacing an existing file."""
    with path.open("x", encoding="utf-8", newline="") as output_file:
        output_file.write(serialize_csv(frame))
