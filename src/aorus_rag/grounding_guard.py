"""Narrow output-side checks for malformed display standard names.

This is a lexical *rejection* guard, not a semantic fact checker. It never
rewrites a generation or invents a citation. Only run when filtered evidence
includes an approved display record. Other source fields are left alone.
"""
from __future__ import annotations
import re
from .retrieval import Hit


def display_claim_issue(answer: str, hits: list[Hit]) -> str | None:
    """Return a stable, non-sensitive rejection reason or None."""
    if not any(h.doc.field == 'display' for h in hits):
        return None
    text = re.sub(r'\[SPEC-\d{3}\]', '', answer, flags=re.I).strip()
    if not text:
        return None


    if re.search(r'\bdisplayhdr\s+500\b', text, flags=re.I):
        return 'displayhdr_missing_true_black'
    if re.search(r'\btrue\s+black\s+500\s*(?:色準|色彩準確度|color\s+accuracy)\b', text, flags=re.I):
        return 'displayhdr_misdescribed_as_color_accuracy'
    if re.search(r'\b(?:clearmr\s*)?10000\s*(?:色準|色彩準確度|color\s+accuracy)\b', text, flags=re.I):
        return 'clearmr_misdescribed_as_color_accuracy'
    if re.search(r'\bpantone\s*(?:®\s*)?(?:風格|style)\s*(?:驗證|認證|validated)?', text, flags=re.I):
        return 'pantone_standard_misnamed'

    # Only flag a very narrow clearly truncated suffix rather than trying
    # to guess whether all outputs ending without punctuation are incomplete.
    if re.search(r'(?:\bDol\b|(?:、|與|和|and|with))\s*$', text, flags=re.I):
        return 'incomplete_display_ending'
    return None
