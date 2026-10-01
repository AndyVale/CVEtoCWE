from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Iterable

from build_dataset.common.errors import DatasetError
from build_dataset.dataset.cwe import canonical_cwe_ids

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

def clean_description(value: str) -> str:
    """Remove invisible controls and normalize unnecessary description spacing."""
    text = unicodedata.normalize("NFC", value)
    text = (
        text.replace("\r\n", "\n")
        .replace("\r", "\n")
        .replace("\x85", "\n")
        .replace("\u2028", "\n")
        .replace("\u2029", "\n")
    )
    text = "".join(
        char for char in text
        if char in "\n\t" or unicodedata.category(char) not in {"Cc", "Cf", "Cs"}
    )
    lines = [re.sub(r"\s+", " ", line).strip() for line in text.split("\n")]
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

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
                    return clean_description(description["value"])
            if candidates:
                return clean_description(candidates[0]["value"])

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
                    return clean_description(entry["value"])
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
