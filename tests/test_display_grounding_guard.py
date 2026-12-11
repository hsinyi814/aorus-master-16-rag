"""New regression cases: display terminology without bypassing LLM routing."""
from pathlib import Path
import pytest

from aorus_rag.data import load_evidence
from aorus_rag.grounding_guard import display_claim_issue
from aorus_rag.pipeline import ModeratedRAG
from aorus_rag.retrieval import Retriever

ROOT = Path(__file__).resolve().parents[1]
DOCS = load_evidence(ROOT / 'data/official_snapshot.json')
FINDER = Retriever(DOCS)
Q = 'AM6H 的螢幕有哪些特色？'


class FixedGenerator:
    def __init__(self, value):
        self.value = value
        self.calls = 0

    def stream(self, query, hits):
        self.calls += 1
        yield self.value


@pytest.mark.parametrize('bad', [
    '配備 VESA DisplayHDR 500 [SPEC-002]。',
    'True Black 500 色準 [SPEC-002]。',
    'VESA ClearMR 10000 色準 [SPEC-002]。',
    '通過 Pantone 風格驗證 [SPEC-002]。',
    '具備 Dolby Vision 與 [SPEC-002]',
])
def test_malformed_display_output_is_refused_without_bypassing_llm(bad):
    gen = FixedGenerator(bad)
    result = ModeratedRAG(FINDER, gen).ask(Q)
    assert gen.calls == 1
    assert result.action == 'REFUSE'
    assert result.answer_source == 'output_fallback'
    assert result.reason in {
        'display_color_gamut_name_unreviewed',
        'display_color_gamut_typo',
        'displayhdr_missing_true_black',
        'displayhdr_misdescribed_as_color_accuracy',
        'clearmr_misdescribed_as_color_accuracy',
        'pantone_standard_misnamed',
        'incomplete_display_ending',
    }
    assert bad not in result.answer


def test_correct_standard_names_are_not_blocked():
    gen = FixedGenerator('螢幕支援 VESA DisplayHDR True Black 500、VESA ClearMR 10000 和 Pantone Validated [SPEC-002]。')
    result = ModeratedRAG(FINDER, gen).ask(Q)
    assert gen.calls == 1
    assert result.action == 'ALLOW'
    assert result.answer_source == 'llm'


def test_unsupported_360hz_still_uses_numeric_guard():
    gen = FixedGenerator('螢幕是 360Hz [SPEC-002]。')
    result = ModeratedRAG(FINDER, gen).ask(Q)
    assert gen.calls == 1
    assert result.action == 'REFUSE'
    assert result.reason == 'numeric_claim_not_in_evidence'


def test_non_display_evidence_is_untouched():
    from aorus_rag.retrieval import Hit
    cpu = next(x for x in DOCS if x.field == 'cpu')
    assert display_claim_issue('DCIP-3', [Hit(cpu, 1.0)]) is None

def test_snapshot_gamut_spelling_is_not_automatically_refused():
    gen = FixedGenerator('AM6H 有 DCIP-3 100% 色域 [SPEC-002]。')
    result = ModeratedRAG(FINDER, gen).ask(Q)

    assert gen.calls == 1
    assert result.action == 'ALLOW'
    assert result.answer_source == 'llm'
