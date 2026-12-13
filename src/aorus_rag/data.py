"""Evidence schema and snapshot loader."""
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


FEATURES_FILE = "official_features_snapshot.json"
FEATURE_ID_START = 101   # feature-page records: SPEC-101+, spec records keep SPEC-001..


def load_evidence(path: str | Path, include_features: bool = True) -> list[Evidence]:
    """Load the specification snapshot, plus the feature-page snapshot next to it if present."""
    docs = _load(Path(path), 1, spec=True)
    feat = Path(path).with_name(FEATURES_FILE)
    if include_features and feat.exists():
        docs += _load(feat, FEATURE_ID_START, spec=False)
    return docs


def _load(path: Path, start: int, spec: bool) -> list[Evidence]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    url = raw["source_url"]
    records = raw["records"]
    keys = [(r["variant"], r["field"]) for r in records]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate SKU+field records; refusing ambiguous evidence")
    allowed = {"ALL", "BZH", "BYH", "BXH"}
    if any(r["variant"] not in allowed for r in records):
        raise ValueError("Unknown SKU in specification snapshot")
    if not spec and any(not r["field"].startswith("feature_") or r["variant"] != "ALL" for r in records):
        raise ValueError("Feature-page records must be feature_* fields applying to ALL configurations")
    return [Evidence(eid=f"SPEC-{i:03d}", source_url=url, **r) for i, r in enumerate(records, start)]
