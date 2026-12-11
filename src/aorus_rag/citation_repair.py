"""Conservative numeric citation validation for output moderation.

This is a lexical numeric grounding guard, not a full factual entailment verifier.
Only auto-repair missing citations when a single allowed, field-routed evidence
record covers every numeric expression and there is no pre-existing citation.
"""
from __future__ import annotations
import hashlib
import re
import unicodedata
from .retrieval import Hit, route_fields

# Recognize number spans plus optional technical units. Protect unit mismatches,
# e.g. source 240Hz does NOT license generated 240W or 240ms.
NUMBER_RE = re.compile(
    r"(?<![A-Za-z0-9])"
    r"(\d[\d,.]*(?:\s*[x×:~/-]\s*\d[\d,.]*)*)"
    r"\s*(ghz|mhz|hz|ms|gb|tb|mb|wh|w|kg|mm|cm|nits?|%|fps)?",
    re.I,
)
CITATION_RE = re.compile(r"\[SPEC-\d{3}\]", re.I)


def numeric_facts(text: str) -> list[tuple[str, str]]:
    # Remove citations so SPEC-002 is not mistaken for a claimed specification.
    # NFKC turns the trademark symbol into ASCII 'TM': Thunderbolt™5 ->
    # ThunderboltTM5. This wrongly hides the generation number from NUMBER_RE.
    # Remove *symbols* before normalization, preserving the literal digits.
    # Do not drop arbitrary letters or units: 240W must not match 240Hz.
    cleaned_symbols = text.replace('™', ' ').replace('®', ' ')
    clean = CITATION_RE.sub(' ', unicodedata.normalize('NFKC', cleaned_symbols))
    facts=[]
    for m in NUMBER_RE.finditer(clean):
        raw=m.group(1)
        # Canonicalize formatting but not the units or numeric magnitude.
        number=re.sub(r"\s+", "", raw).replace('×','x').replace(',','')
        number=number.casefold()
        if not number:
            continue
        unit=(m.group(2) or '').casefold()
        if unit == 'nit': unit='nits'
        facts.append((number,unit))
    return facts


def unsupported_numeric_facts(answer: str, hits: list[Hit]) -> list[tuple[str,str]]:
    """Fail closed for numeric claims absent from ALL permitted evidence values."""
    supported = set()
    for h in hits:
        supported.update(numeric_facts(h.doc.value))
    return [f for f in numeric_facts(answer) if f not in supported]


def repair_missing_citation(query: str, answer: str, hits: list[Hit]) -> tuple[str, str]:
    """Return (answer, status). Never invent or borrow unverified source IDs.

    Only one field-routed evidence document may sponsor a missing citation.
    Existing citations remain untouched for separate policy validation.
    """
    if CITATION_RE.search(answer):
        return answer, 'existing_citation'
    claims = numeric_facts(answer)
    if not claims:
        return answer, 'no_numeric_claims'
    if unsupported_numeric_facts(answer, hits):
        return answer, 'unsupported_numeric_claim'
    fields = set(route_fields(query))
    if not fields:
        return answer, 'unrouted_question'
    candidates = [h for h in hits if h.doc.field in fields
                  and all(x in numeric_facts(h.doc.value) for x in claims)]
    if len(candidates) != 1:
        return answer, 'ambiguous_evidence'
    # Evidence IDs can only originate from the approved filtered set.
    return answer.rstrip() + f' [{candidates[0].doc.eid}]', 'repaired'


def numeric_failure_diagnostics(answer: str, hits: list[Hit]) -> dict:
    """Privacy-conscious rejection diagnostics, without raw generated text.

    Hashes identify repeat failures in local logs; they are NOT an anonymous
    security mechanism for low-entropy numbers. Avoid printing the hash as a
    substitute for actual evidence review.
    """
    unsupported = unsupported_numeric_facts(answer, hits)
    return {
        'unsupported_numeric_count': len(unsupported),
        'unsupported_numeric_units': [unit for _, unit in unsupported],
        'unsupported_numeric_hashes': [
            hashlib.sha256((number + '|' + unit).encode('utf-8')).hexdigest()[:12]
            for number, unit in unsupported
        ],
        'numeric_claim_count': len(numeric_facts(answer)),
    }
