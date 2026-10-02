from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from build_dataset.common.config import OUTPUT_COLUMNS
from build_dataset.common.errors import DatasetError
from build_dataset.dataset.cwe import canonical_cwe_ids

SYNTHETIC_ID_RE = re.compile(r"SCVE-(\d+)-(\d{6,})\Z")


def resolve_synthetic_path(repo: Path, filename: str) -> Path:
    if (
        not filename
        or Path(filename).name != filename
        or "/" in filename
        or "\\" in filename
        or not filename.lower().endswith(".csv")
    ):
        raise DatasetError("--synthetic must be a CSV filename, not a path")
    return repo.parent / "synthetic" / filename


def load_synthetic_csv(path: Path, allowed_cwes: set[str]) -> pd.DataFrame:
    try:
        frame = pd.read_csv(path, dtype=str, encoding="utf-8-sig", keep_default_na=False)
    except (OSError, pd.errors.ParserError, UnicodeError, ValueError) as exc:
        raise DatasetError(f"Cannot read synthetic dataset {path}: {exc}") from exc

    missing = set(OUTPUT_COLUMNS) - set(frame.columns)
    if missing:
        raise DatasetError(
            f"Synthetic dataset {path} is missing required columns: {sorted(missing)}"
        )

    frame = frame.loc[:, OUTPUT_COLUMNS].copy()
    seen_ids: set[str] = set()
    normalized_labels: list[list[str]] = []
    for row_number, row in enumerate(frame.itertuples(index=False, name=None), start=2):
        synthetic_id, description, raw_labels = row
        id_match = SYNTHETIC_ID_RE.fullmatch(str(synthetic_id))
        if not id_match:
            raise DatasetError(
                f"Synthetic dataset {path} has an invalid SCVE ID on row {row_number}"
            )
        if synthetic_id in seen_ids:
            raise DatasetError(f"Synthetic dataset {path} repeats ID {synthetic_id}")
        seen_ids.add(synthetic_id)
        if not str(description).strip():
            raise DatasetError(
                f"Synthetic dataset {path} has an empty description on row {row_number}"
            )
        try:
            parsed_labels = json.loads(raw_labels)
        except json.JSONDecodeError as exc:
            raise DatasetError(
                f"Synthetic dataset {path} has invalid CWE JSON on row {row_number}"
            ) from exc
        if not isinstance(parsed_labels, list) or not parsed_labels:
            raise DatasetError(
                f"Synthetic dataset {path} must have a non-empty CWE array on row {row_number}"
            )

        labels: set[str] = set()
        for value in parsed_labels:
            item_ids = canonical_cwe_ids(value, allow_bare_number=True)
            if len(item_ids) != 1:
                raise DatasetError(
                    f"Synthetic dataset {path} has an invalid CWE ID on row {row_number}"
                )
            labels.update(item_ids)
        id_cwe = f"CWE-{int(id_match.group(1))}"
        if labels != {id_cwe}:
            raise DatasetError(
                f"Synthetic ID {synthetic_id} must carry only the matching label {id_cwe}"
            )
        if labels - allowed_cwes:
            raise DatasetError(
                f"Synthetic dataset {path} contains a CWE outside the CWE-1003 view "
                f"on row {row_number}"
            )
        normalized_labels.append(sorted(labels, key=lambda item: int(item.split("-")[1])))

    frame["cwe-ids-list"] = normalized_labels
    return frame
