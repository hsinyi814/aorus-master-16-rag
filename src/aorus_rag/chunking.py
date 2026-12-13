"""Structure-aware chunking for key-value product specifications.

Why not fixed-size windows over the whole page?
A specification page is already a list of (label, value) records. Splitting it
blindly by character count would cut a value away from its label (e.g. "240Hz"
without "螢幕") or merge two SKUs' GPU rows into one chunk. So chunking works in
three layers, all on a single record, never across records:

1. Footnote split: "*The storage capacity may differ..." style disclaimers are
   separated from the specification body and marked ``kind="footnote"``.
2. Item split: list-like values ("1 x HDMI 2.1 1 x Type-A ...", "VESA ...
   Pantone® Validated ...") are split into atomic items so a question about
   one port or one certification matches a short, precise chunk.
3. Window fallback: any remaining item longer than ``max_chars`` is cut into
   overlapping windows on whitespace.

Every chunk carries its parent record's label (a contextual header) so the
vector of "1 x HDMI 2.1" still knows it belongs to "左側連接埠".

Retrieval scores chunks, then pools them back to the parent record
(small-to-big): the LLM always receives the complete parent record, so SKU
and footnote context is never lost and citations stay at ``SPEC-xxx`` level.
"""
from __future__ import annotations
from dataclasses import dataclass
import re
from .data import Evidence

# Footnote markers start with one or more '*' followed by a capitalised word,
# e.g. " *The weight..." or " **If there is...". "Up to 64GB * 2x SO-DIMM"
# (star + space + digit) and "Dynamic Boost*" (no leading space) are NOT footnotes.
FOOTNOTE = re.compile(r"\s\*{1,3}(?=[A-Z])")

# Boundaries where a new list item starts inside a flattened value.
ITEM_START = re.compile(
    r"(?<=\S)\s+(?="
    r"\d+\s*x\s"                       # 1 x HDMI 2.1 / 1x PCIe Gen5
    r"|NVIDIA®|VESA\s|Pantone®|TÜV\s|Dolby\s"
    r"|Windows\s\d|UEFI\s"
    r"|Up to\s|LAN:|Bluetooth\s|Microphone|Smart Amp"
    r"|AI Boost\s"
    r")"
)


@dataclass(frozen=True)
class Chunk:
    cid: str          # e.g. "SPEC-005#2"
    parent: Evidence
    text: str         # text that is embedded (header + item)
    body: str         # item text without the header
    kind: str         # "spec" | "footnote"


def split_footnotes(value: str) -> tuple[str, list[str]]:
    parts = FOOTNOTE.split(" " + value.strip())
    body = parts[0].strip()
    notes = [p.strip().lstrip("*").strip() for p in parts[1:] if p.strip()]
    return body, notes


def split_items(body: str) -> list[str]:
    items = [s.strip().rstrip("*").strip() for s in ITEM_START.split(body)]
    return [s for s in items if s] or [body]


def windows(text: str, max_chars: int, overlap: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    words = text.split()
    out, cur = [], []
    for w in words:
        if cur and len(" ".join(cur + [w])) > max_chars:
            out.append(" ".join(cur))
            # keep a word-aligned tail of about `overlap` characters
            tail, size = [], 0
            for t in reversed(cur):
                if size + len(t) + 1 > overlap:
                    break
                tail.insert(0, t)
                size += len(t) + 1
            cur = tail
        cur.append(w)
    if cur:
        out.append(" ".join(cur))
    return out


def chunk_record(doc: Evidence, max_chars: int = 160, overlap: int = 40) -> list[Chunk]:
    header = f"AORUS MASTER 16 AM6H | {doc.variant} | {doc.label}"
    body, notes = split_footnotes(doc.value)
    chunks: list[Chunk] = []
    # The whole body is always one chunk too, so broad questions ("螢幕有哪些特色")
    # still match the record as a unit; item chunks add precision.
    pieces = [body]
    items = split_items(body)
    if len(items) > 1:
        pieces += [i for i in items if i != body]
    for piece in pieces:
        for w in windows(piece, max_chars, overlap):
            chunks.append(Chunk(f"{doc.eid}#{len(chunks)}", doc, f"{header}: {w}", w, "spec"))
    for note in notes:
        chunks.append(Chunk(f"{doc.eid}#{len(chunks)}", doc, f"{header} (note): {note}", note, "footnote"))
    return chunks


def chunk_records(docs: list[Evidence], **kw) -> list[Chunk]:
    return [c for d in docs for c in chunk_record(d, **kw)]
