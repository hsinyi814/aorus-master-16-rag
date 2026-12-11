"""Stable evidence schema, no inheritance from another applicant's repository."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import json

@dataclass(frozen=True)
class Evidence:
    eid: str
    variant: str
    field: str
    label: str
    value: str
    source_url: str

    @property
    def text(self) -> str:
        return f"AORUS MASTER 16 AM6H | SKU={self.variant} | {self.label}: {self.value}"


def load_evidence(path: str | Path) -> list[Evidence]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    url = raw["source_url"]
    records = raw["records"]
    keys = [(r["variant"], r["field"]) for r in records]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate SKU+field records; refusing ambiguous evidence")
    allowed = {"ALL", "BZH", "BYH", "BXH"}
    if any(r["variant"] not in allowed for r in records):
        raise ValueError("Unknown SKU in specification snapshot")
    return [Evidence(eid=f"SPEC-{i:03d}", source_url=url, **r) for i, r in enumerate(records, 1)]
