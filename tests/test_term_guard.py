"""General output checks: truncated standard names and cut-off answers, for any field."""
from pathlib import Path
import pytest

from aorus_rag.data import load_evidence
from aorus_rag.pipeline import ModeratedRAG
from aorus_rag.retrieval import Hit, Retriever
from aorus_rag.term_guard import term_integrity_issue

ROOT = Path(__file__).resolve().parents[1]
DOCS = load_evidence(ROOT / "data/official_snapshot.json")
FINDER = Retriever(DOCS)


class FixedGenerator:
    def __init__(self, value):
        self.value = value
        self.calls = 0

    def stream(self, query, hits):
        self.calls += 1
        yield self.value


def doc(field, variant="ALL"):
    return next(d for d in DOCS if d.field == field and d.variant == variant)


@pytest.mark.parametrize("q,bad,reason", [
    ("AM6H 的螢幕有哪些特色？", "配備 VESA DisplayHDR 500 [SPEC-002]。", "truncated_standard_name"),
    ("Does BYH have an RTX 5080 laptop GPU?", "Yes, BYH has the NVIDIA GeForce 5080 [SPEC-014].", "truncated_standard_name"),
    ("AM6H 的螢幕有哪些特色？", "具備 Dolby Vision 與 [SPEC-002]", "incomplete_ending"),
    ("What CPU does it use?", "It uses the Intel Core Ultra 9 processor and", "incomplete_ending"),
])
def test_bad_output_is_refused_after_one_llm_call(q, bad, reason):
    gen = FixedGenerator(bad)
    result = ModeratedRAG(FINDER, gen).ask(q)
    assert gen.calls == 1
    assert result.action == "REFUSE" and result.reason == reason
    assert result.answer_source == "output_fallback" and bad not in result.answer


@pytest.mark.parametrize("answer,field,variant", [
    ("螢幕支援 VESA DisplayHDR True Black 500、VESA ClearMR 10000 和 Pantone Validated [SPEC-002]。", "display", "ALL"),
    ("AM6H 有 DCIP-3 100% 色域 [SPEC-002]。", "display", "ALL"),                 # source spelling kept
    ("BZH 搭載 NVIDIA® GeForce RTX™ 5090 Laptop GPU [SPEC-013]。", "gpu", "BZH"),  # ®/™ ignored
    ("BZH 搭載 RTX 5090 [SPEC-013]。", "gpu", "BZH"),                               # dropping leading words is fine
    ("Intel Core Ultra 9 275HX [SPEC-001].", "cpu", "ALL"),                         # 'Processor' omitted is fine
])
def test_correct_or_harmlessly_shortened_names_pass(answer, field, variant):
    assert term_integrity_issue(answer, [Hit(doc(field, variant), 1.0)]) is None


def test_unsupported_number_still_uses_numeric_guard():
    gen = FixedGenerator("螢幕是 360Hz [SPEC-002]。")
    result = ModeratedRAG(FINDER, gen).ask("AM6H 的螢幕有哪些特色？")
    assert result.action == "REFUSE" and result.reason == "numeric_claim_not_in_evidence"


def test_no_evidence_no_check():
    assert term_integrity_issue("VESA DisplayHDR 500", []) is None
