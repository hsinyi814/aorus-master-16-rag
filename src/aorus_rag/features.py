"""Official product feature page (marketing copy) as a *secondary* evidence source.

The specification page is authoritative. The feature page answers questions the
spec table cannot (cooling design, GiMATE, speaker design, DLSS / Reflex, fast
charging), but it is marketing copy, so it is ingested with three rules:

1. Spec precedence: every verifiable quantity (GB, TB, Hz, GHz, Wh, nits, inch)
   in a feature sentence must exist in an ALL-configuration spec record.
   A sentence that contradicts the spec, or has no spec support, is removed.
2. SKU isolation: a quantity found only in one SKU's spec record (e.g. "24GB
   GDDR7", "175 瓦" belong to BZH) is removed, because feature text applies to
   all configurations and would leak BZH numbers into BXH answers. GPU model names
   (RTX 5090 / 5080 / 5070 Ti) are treated the same way.
Checks run per DOM text node, the page's own smallest unit, so one bad number
removes only that label (and an orphaned "最高可達" before it), not a whole block.
3. Out-of-scope sections are excluded with a recorded reason (navigation,
   time-limited third-party bundles, icon-only labels that duplicate the spec).

Removed sentences and excluded sections are written to the snapshot's
``audit`` block so the decision is reviewable (Retrieval Filtering + Audit).
"""
from __future__ import annotations
import argparse
from datetime import date
import json
from pathlib import Path
import re
import unicodedata
from bs4 import BeautifulSoup
from .data import Evidence

FEATURE_URL = "https://www.gigabyte.com/tw/Laptop/AORUS-MASTER-16-AM6H"

# section id or class on the page -> (field, label)
SECTIONS = {
    "section-kv": ("feature_overview", "產品總覽 (官方產品介紹頁)"),
    "section-feature-icon": ("feature_overview", "產品總覽 (官方產品介紹頁)"),
    "s-performance": ("feature_performance", "效能技術 (官方產品介紹頁)"),
    "s-thermal": ("feature_thermal", "散熱設計 (官方產品介紹頁)"),
    "s-display": ("feature_display", "螢幕技術 (官方產品介紹頁)"),
    "s-outlook": ("feature_design", "外觀設計 (官方產品介紹頁)"),
    "s-sound": ("feature_sound", "音效設計 (官方產品介紹頁)"),
    "s-productivity": ("feature_productivity", "續航與連線 (官方產品介紹頁)"),
    "s-gimate": ("feature_gimate", "GiMATE AI 助理 (官方產品介紹頁)"),
}
EXCLUDED = {
    "sticky-dots": "page navigation, no product content",
    "s-io": "icon-only port labels; ports are answered from the specification page",
    "section-xboxgamepass": "time- and region-limited third-party bundle promotion, not a product feature",
}
NOTE_SECTION = "section-tip"   # test-condition disclaimer, attached as a footnote

UNIT_PATTERNS = [   # (regex, canonical unit)
    (r"(\d+(?:\.\d+)?)\s*(GB)\b", "GB"), (r"(\d+(?:\.\d+)?)\s*(TB)\b", "TB"),
    (r"(\d+(?:\.\d+)?)\s*(GHz)\b", "GHz"), (r"(\d+(?:\.\d+)?)\s*(Hz)\b", "Hz"),
    (r"(\d+(?:\.\d+)?)\s*(Wh)\b", "Wh"), (r"(\d+(?:\.\d+)?)\s*(nits|尼特)", "nits"),
    (r"(\d+(?:\.\d+)?)\s*(吋|inch|\")", "inch"), (r"(\d+(?:\.\d+)?)\s*(W|瓦)(?![a-zA-Z])", "W"),
    (r"(\d+(?:\.\d+)?)\s*(AI TOPS|TOPS)\b", "TOPS"),
    (r"RTX(?:™|TM)?\s*(50[6-9]0(?:\s*Ti)?)", "GPU-model"),   # SKU-specific GPU names (NFKC turns ™ into TM)
]
# W is only checked against SKU-specific GPU power; the thermal "230 瓦" is a cooling
# capacity with no spec counterpart, so W values not in any spec record are allowed.
STRICT_UNITS = {"GB", "TB", "GHz", "Hz", "Wh", "nits", "inch", "TOPS"}
QUALIFIERS = {"最高可達", "最高搭載", "最高", "最高配備", "up to", "最高達"}


def quantities(text: str) -> set[tuple[str, str]]:
    t = unicodedata.normalize("NFKC", text)
    out = set()
    for pattern, unit in UNIT_PATTERNS:
        for m in re.finditer(pattern, t, re.I):
            value = m.group(1).rstrip("0").rstrip(".") if "." in m.group(1) else m.group(1)
            out.add((re.sub(r"\s+", " ", value), unit))
    return out


def spec_quantities(spec: list[Evidence]) -> tuple[set, set]:
    """Quantities in ALL-configuration records, and those found only in one SKU's records."""
    common, per_sku = set(), set()
    for doc in spec:
        (common if doc.variant == "ALL" else per_sku).update(quantities(doc.value))
    return common, per_sku - common


def check_sentence(sentence: str, common: set, sku_only: set) -> str | None:
    """Return a removal reason, or None if the sentence may be used."""
    for q in quantities(sentence):
        if q in sku_only:
            return f"sku_specific_quantity {q[0]}{q[1]}"
        if q[1] in STRICT_UNITS and q not in common:
            return f"unsupported_by_spec {q[0]}{q[1]}"
    return None


def section_key(tag) -> str:
    if tag.get("id"):
        return tag["id"]
    classes = tag.get("class") or []
    return next((c for c in classes if c in SECTIONS or c in EXCLUDED or c == NOTE_SECTION),
                classes[-1] if classes else "")


def parse_feature_html(html: str) -> tuple[list[dict], str, list[dict]]:
    """Return (sections, footnote, excluded) from a saved official feature page."""
    soup = BeautifulSoup(html, "html.parser")
    for t in soup(["script", "style", "noscript", "svg"]):
        t.decompose()
    root = soup.find(id="kf-container")
    if root is None:
        raise ValueError("kf-container not found: not the saved AM6H feature page")
    sections, excluded, note = [], [], ""
    for tag in root.find_all(recursive=False):
        key = section_key(tag)
        nodes = [re.sub(r"\s+", " ", n).strip() for n in tag.get_text("\n").split("\n")]
        nodes = [n for n in nodes if n and n not in ("®", "™", "\u200b")]
        text = " ".join(nodes)
        if key == NOTE_SECTION:
            note = text
        elif key in SECTIONS:
            sections.append({"section": key, "text": text, "nodes": nodes})
        else:
            excluded.append({"section": key, "reason": EXCLUDED.get(key, "unknown section, not mapped"),
                             "chars": len(text)})
    if not sections:
        raise ValueError("no feature sections recognised")
    return sections, note, excluded


def build_feature_snapshot(html: str, spec: list[Evidence]) -> dict:
    sections, note, excluded = parse_feature_html(html)
    common, sku_only = spec_quantities(spec)
    merged: dict[str, list[str]] = {}
    removed = []
    for sec in sections:
        field, _ = SECTIONS[sec["section"]]
        nodes = sec["nodes"]
        drop = set()
        for i, node in enumerate(nodes):
            reason = check_sentence(node, common, sku_only)
            # A quantity split across two DOM nodes ("175" + "瓦") is checked on the pair.
            if not reason and i + 1 < len(nodes):
                pair = node + " " + nodes[i + 1]
                if quantities(pair) - quantities(node) - quantities(nodes[i + 1]):
                    reason = check_sentence(pair, common, sku_only)
                    if reason:
                        drop.add(i + 1)
            if reason:
                drop.add(i)
                if i > 0 and nodes[i - 1].casefold() in QUALIFIERS:
                    drop.add(i - 1)   # do not leave an orphaned "最高可達"
                removed.append({"section": sec["section"], "reason": reason, "text": node})
        kept = [n for i, n in enumerate(nodes) if i not in drop]
        if kept:
            merged.setdefault(field, []).append(" ".join(kept))
    records = []
    labels = {f: l for f, l in SECTIONS.values()}
    for field, sentences in merged.items():
        value = " ".join(sentences)
        if note and field in ("feature_thermal", "feature_performance"):
            value += " *" + note
        records.append({"variant": "ALL", "field": field, "label": labels[field], "value": value})
    return {"source_url": FEATURE_URL, "source_type": "feature_page", "captured_on": date.today().isoformat(),
            "precedence": "specification page wins; feature text is secondary marketing description",
            "records": records,
            "audit": {"removed_sentences": removed, "excluded_sections": excluded}}


def main() -> None:
    from .data import load_evidence
    p = argparse.ArgumentParser(description="Build the feature-page snapshot from a browser-saved HTML file")
    p.add_argument("--html", type=Path, default=Path("data/official_am6h_features.html"))
    p.add_argument("--spec", type=Path, default=Path("data/official_snapshot.json"))
    p.add_argument("--out", type=Path, default=Path("data/official_features_snapshot.json"))
    a = p.parse_args()
    snap = build_feature_snapshot(a.html.read_text(encoding="utf-8"), load_evidence(a.spec, include_features=False))
    a.out.write_text(json.dumps(snap, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    aud = snap["audit"]
    print(f"{len(snap['records'])} feature records -> {a.out}; removed {len(aud['removed_sentences'])} sentences; "
          f"excluded {len(aud['excluded_sections'])} sections. Review the audit block before use.")


if __name__ == "__main__":
    main()
