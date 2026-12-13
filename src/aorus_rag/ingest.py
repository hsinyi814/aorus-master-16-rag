"""Official-page HTML importer; intentionally fail closed on ambiguous SKU mapping.

Supports <table> or <dl> key/value blocks. The GIGABYTE comparison page is
interactive and may alter its markup, so unrecognized layout requires manual
review instead of silent column guessing. An audited snapshot ships separately.
"""
from __future__ import annotations
import argparse
import json
import re
from datetime import date
from pathlib import Path
from bs4 import BeautifulSoup

OFFICIAL_URL = "https://www.gigabyte.com/tw/Laptop/AORUS-MASTER-16-AM6H/sp"
LABEL_MAP = {
 "中央處理器":"cpu", "顯示晶片":"gpu", "顯示器":"display", "記憶體":"memory", "儲存裝置":"storage",
 "電池":"battery", "變壓器":"adapter", "尺寸":"dimension", "重量":"weight", "顏色":"color",
 "通訊":"wireless", "視訊鏡頭":"camera", "連接埠":"ports",
 "作業系統":"os", "鍵盤種類":"keyboard", "音效":"audio", "安全裝置":"security",
}
# Labels seen on the page but not in LABEL_MAP are reported, never silently dropped.
UNMAPPED: set[str] = set()


def _nuxt_page_specs(soup: BeautifulSoup) -> list[dict]:
    """Read Nuxt SSR's index-referenced JSON payload, never guess a variant by column order.

    Nuxt serializes values in a top-level array. Dictionary values (and array elements)
    are references to entries of that array. Resolve only the well-defined product
    specification fields; do not interpret arbitrary application strings as specs.
    """
    script = soup.find("script", id="__NUXT_DATA__", attrs={"type": "application/json"})
    if script is None or not script.string:
        return []
    try:
        payload = json.loads(script.string)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Malformed Nuxt JSON: {exc}") from exc
    if not isinstance(payload, list):
        raise ValueError("Nuxt data is not an indexed array")

    def resolve(index, expected=None):
        if type(index) is not int or not 0 <= index < len(payload):
            raise ValueError("Invalid Nuxt reference")
        value = payload[index]
        if expected is not None and not isinstance(value, expected):
            raise ValueError("Nuxt value has unexpected type")
        return value

    candidates = []
    for item in payload:
        if not (isinstance(item, dict) and "tabSpec" in item and "baseInfo" in item):
            continue
        try:
            base = resolve(item["baseInfo"], dict)
            info = resolve(base["info"], dict)
            model = resolve(info["modelName"], str)
            if model != "AORUS MASTER 16 AM6H":
                continue
            groups = resolve(item["tabSpec"], list)
            # This must be a page for the requested model, with three explicit SKUs.
            parsed = {}
            for group_ref in groups:
                group = resolve(group_ref, dict)
                title = resolve(group["title"], str)
                sku_match = re.fullmatch(r"AORUS MASTER 16 (BZH|BYH|BXH)", title.strip(), re.I)
                if not sku_match:
                    raise ValueError(f"Unexpected product specification title: {title!r}")
                sku = sku_match.group(1).upper()
                if sku in parsed:
                    raise ValueError(f"Duplicate Nuxt spec group for {sku}")
                fields = {}
                for spec_ref in resolve(group["specItem"], list):
                    spec = resolve(spec_ref, dict)
                    label = resolve(spec["itemTitle"], str).strip()
                    field = LABEL_MAP.get(label)
                    if not field:
                        UNMAPPED.add(label)
                        continue
                    raw = resolve(spec["itemContent"], str)
                    # HTML fragments contain <br> and footnote elements; normalize to text.
                    value = BeautifulSoup(raw, "html.parser").get_text(" ", strip=True)
                    value = re.sub(r"\s+", " ", value).strip()
                    if not value:
                        continue
                    if field == "ports":
                        # Page represents both sides inside one HTML key/value record.
                        # Preserve the structural Left Side / Right Side boundaries.
                        side_match = re.search(r"\bLeft Side\s*:(.*?)\bRight Side\s*:(.*)", value, re.I | re.S)
                        if not side_match:
                            raise ValueError(f"Could not separate port sides for {sku}")
                        for side, content in zip(("ports_left", "ports_right"), side_match.groups()):
                            content = content.strip()
                            if not content:
                                raise ValueError(f"Empty {side} for {sku}")
                            fields[side] = {"variant": sku, "field": side, "label": label + " / " + side, "value": content}
                        continue
                    if field in fields and fields[field]["value"] != value:
                        raise ValueError(f"Conflicting {sku}/{field} entries")
                    fields[field] = {"variant": sku, "field": field, "label": label, "value": value}
                if "gpu" not in fields:
                    raise ValueError(f"Missing explicit GPU field for {sku}")
                parsed[sku] = fields
            if set(parsed) != {"BZH", "BYH", "BXH"}:
                raise ValueError("Expected exactly BZH, BYH, and BXH spec groups")
            candidates.append(parsed)
        except (KeyError, TypeError) as exc:
            raise ValueError("Malformed Nuxt product specification structure") from exc

    if len(candidates) > 1:
        raise ValueError("Multiple matching Nuxt product specification trees")
    if not candidates:
        return []
    parsed = candidates[0]
    # Common fields must have EXACTLY equal normalized text across all three SKUs.
    # Otherwise preserve per-variant values; never conflate variant differences.
    all_fields = sorted(set().union(*(set(f) for f in parsed.values())))
    result = []
    for field in all_fields:
        rows = [parsed[sku].get(field) for sku in ("BZH", "BYH", "BXH")]
        if field != "gpu" and all(rows) and len({row["value"] for row in rows}) == 1:
            result.append({**rows[0], "variant": "ALL"})
        else:
            result.extend(row for row in rows if row)
    return result


def parse_html(html: str) -> list[dict]:
    soup = BeautifulSoup(html, "html.parser")
    result = _nuxt_page_specs(soup)
    # Product comparison should encode variants explicitly in headers. Do not assume column order.
    for table in soup.find_all("table"):
        headers = [t.get_text(" ", strip=True).upper() for t in table.find_all("th")]
        variants = [next((v for v in ("BZH", "BYH", "BXH") if re.search(rf"\b{v}\b", h)), None) for h in headers]
        if len([v for v in variants if v]) != 3:
            continue
        for tr in table.find_all("tr"):
            cells = tr.find_all(["td", "th"], recursive=False)
            if not cells:
                continue
            key = cells[0].get_text(" ", strip=True)
            field = LABEL_MAP.get(key)
            if not field:
                continue
            # Explicit header alignment is required; never silently offset values.
            if len(cells) != len(headers):
                continue
            for i, v in enumerate(variants):
                if not v or i == 0:
                    continue
                value = cells[i].get_text(" ", strip=True)
                if value:
                    result.append({"variant":v,"field":field,"label":key,"value":value})
    # Key/value <dl> sections are only acceptable as common fields when not SKU-sensitive.
    for dl in soup.find_all("dl"):
        for dt in dl.find_all("dt"):
            key = dt.get_text(" ", strip=True)
            field = LABEL_MAP.get(key)
            dd = dt.find_next_sibling("dd")
            if dd and field and field != "gpu":
                val = dd.get_text(" ", strip=True)
                if val:
                    result.append({"variant":"ALL","field":field,"label":key,"value":val})
    unique = {}
    for row in result:
        k = (row["variant"],row["field"])
        if k in unique and unique[k]["value"] != row["value"]:
            raise ValueError(f"Conflicting source values for {k}; inspect HTML manually")
        unique[k] = row
    if not unique:
        raise ValueError("No unambiguous structured HTML fields found. Page markup may need a dedicated parser; do NOT treat raw page text as model-specific values.")
    return list(unique.values())


def main():
    p = argparse.ArgumentParser(description="Generate reviewable structured snapshot from official HTML")
    p.add_argument("--html", type=Path, help="Saved official HTML; preferred reproducible source")
    p.add_argument("--fetch", action="store_true", help="Request the official page directly")
    p.add_argument("--out", type=Path, default=Path("results/candidate_from_html.json"))
    args = p.parse_args()
    if args.fetch == bool(args.html):
        p.error("Select exactly one: --html PATH or --fetch")
    if args.fetch:
        import requests
        response = requests.get(OFFICIAL_URL, timeout=25, headers={"User-Agent":"Mozilla/5.0"})
        response.raise_for_status()
        html = response.text
    else:
        html = args.html.read_text(encoding="utf-8")
    rows = parse_html(html)
    document = {"source_url":OFFICIAL_URL,"captured_on":date.today().isoformat(),"review_required":True,
                "unmapped_labels":sorted(UNMAPPED),"records":rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(document, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Extracted {len(rows)} records to {args.out}; review SKU mappings manually before use")
    if UNMAPPED:
        print(f"WARNING: unmapped spec labels (add to LABEL_MAP): {sorted(UNMAPPED)}")

if __name__ == "__main__": main()
