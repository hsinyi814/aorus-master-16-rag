"""Output-side lexical checks that apply to every field (not tied to one question).

1. Truncated standard names. A name in the retrieved evidence made of capitalised words
   followed by a number ("VESA DisplayHDR True Black 500", "NVIDIA GeForce RTX 5090")
   must not appear in the answer with words dropped before the number
   ("DisplayHDR 500", "GeForce 5090"): that silently names a different standard or model.
2. Incomplete ending. An answer that ends with a conjunction ("與", "和", "and", "with")
   or an enumeration comma was cut off.

This is a rejection guard, not a semantic fact checker: it never rewrites an answer.
Meaning-level rules (do not translate names, do not add meanings the evidence does not
state) are given to the model in the system prompt.
"""
from __future__ import annotations
import re
import unicodedata
from .retrieval import Hit

# Two or more capitalised words, then a whole number: "VESA ClearMR 10000", "Core Ultra 9".
NAME_WITH_NUMBER = re.compile(r"((?:[A-Z][A-Za-z]+\s+){2,6})(\d+)\b")
INCOMPLETE_ENDING = re.compile(r"(?:\bDol\b|、|與|和|\band|\bwith)\s*$", re.I)


def _plain(text: str) -> str:
    """Drop ®/™ (NFKC turns ™ into 'TM') so "RTX™ 5090" and "RTX 5090" compare equal."""
    t = unicodedata.normalize("NFKC", text)
    t = re.sub(r"(?<=[A-Za-z])TM\b|[®©]", "", t)
    return re.sub(r"\s+", " ", t)


def standard_names(hits: list[Hit]) -> list[tuple[list[str], str]]:
    names = []
    for h in hits:
        for m in NAME_WITH_NUMBER.finditer(_plain(h.doc.value)):
            words = m.group(1).split()
            names.append((words, m.group(2)))
    return names


def truncated_name(answer: str, hits: list[Hit]) -> str | None:
    text = _plain(answer)
    for words, number in standard_names(hits):
        full = " ".join(words) + " " + number
        if full in text:
            continue
        # Any word except the last one directly followed by the number = words dropped.
        for w in words[:-1]:
            if re.search(rf"\b{re.escape(w)}\s+{number}\b", text):
                return full
    return None


def term_integrity_issue(answer: str, hits: list[Hit]) -> str | None:
    """Return a stable rejection reason, or None."""
    text = re.sub(r"\[SPEC-\d{3}\]", "", answer, flags=re.I).strip()
    if not text or not hits:
        return None
    if truncated_name(text, hits):
        return "truncated_standard_name"
    if INCOMPLETE_ENDING.search(text):
        return "incomplete_ending"
    return None
