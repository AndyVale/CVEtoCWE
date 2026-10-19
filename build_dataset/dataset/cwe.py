from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from build_dataset.common.errors import DatasetError

CWE_CODE_RE = re.compile(r"\bCWE[-_ ]?(\d+)\b", re.IGNORECASE)
CSV_CODE_RE = re.compile(r"\s*(?:CWE[-_ ]?)?(\d+)\s*\Z", re.IGNORECASE)


@dataclass(frozen=True)
class CweDefinition:
    cwe_id: str
    name: str
    description: str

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
        frame = pd.read_csv(
            csv_path, usecols=[0], dtype=str, encoding="utf-8-sig", skipinitialspace=True,
        )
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


def load_view_definitions(csv_path: Path) -> dict[str, CweDefinition]:
    """Load CWE names and descriptions from the current CWE-1003 export layout.

    This export stores numeric IDs in column 1, names in column 2, and
    descriptions in column 5, despite the intervening headers being shifted.
    """
    try:
        frame = pd.read_csv(
            csv_path, dtype=str, encoding="utf-8-sig", keep_default_na=False,
            skipinitialspace=True,
        )
    except (OSError, pd.errors.ParserError, UnicodeError, ValueError) as exc:
        raise DatasetError(f"Cannot read CWE metadata {csv_path}: {exc}") from exc

    if frame.shape[1] < 5:
        raise DatasetError(
            f"CWE metadata {csv_path} has {frame.shape[1]} columns; at least 5 are required"
        )

    definitions: dict[str, CweDefinition] = {}
    for row in frame.itertuples(index=False, name=None):
        match = CSV_CODE_RE.fullmatch(str(row[0]).strip())
        if not match:
            continue
        cwe_id = f"CWE-{int(match.group(1))}"
        name = str(row[1]).strip()
        description = str(row[4]).strip()
        definitions[cwe_id] = CweDefinition(cwe_id, name, description)

    if not definitions:
        raise DatasetError(f"No CWE definitions were found in {csv_path}")
    return definitions
