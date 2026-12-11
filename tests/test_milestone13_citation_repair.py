"""Citation repair cases, including the real December 11 screen refusal."""
from pathlib import Path

from aorus_rag.citation_repair import (numeric_facts, repair_missing_citation,
                                        unsupported_numeric_facts)
from aorus_rag.data import load_evidence
from aorus_rag.moderation import Moderation
from aorus_rag.pipeline import ModeratedRAG
from aorus_rag.retrieval import Hit, Retriever

ROOT = Path(__file__).resolve().parents[1]
DOCS = load_evidence(ROOT/'data/official_snapshot.json')
DISPLAY = Hit(next(d for d in DOCS if d.field == 'display'), 1.0)
QUERY = 'AM6H 的螢幕有哪些特色？'


class FixedGenerator:
    def __init__(self, result):
        self.result = result
    def stream(self, query, hits):
        yield self.result[:20]
        yield self.result[20:]


def ask_with(text, tmp_path):
    return ModeratedRAG(Retriever(DOCS), generator=FixedGenerator(text),
                        audit_path=tmp_path/'audit.jsonl').ask(QUERY)


def test_real_screen_question_missing_citation_is_repaired(tmp_path):
    raw = 'AM6H 的螢幕是 16 吋 OLED，解析度 2560×1600、240Hz、1ms、500nits。'
    result = ask_with(raw, tmp_path)
    assert result.action == 'ALLOW'
    assert result.answer_source == 'llm'
    assert result.answer.endswith('[SPEC-002]')
    assert '240Hz' in result.answer


def test_real_long_form_screen_numbers_repair():
    raw = ('AM6H 的螢幕特色包括 16" 16:10 OLED WQXGA (2560×1600) '
           '240Hz、1ms、DCIP-3 100% 色域、500nits 亮度、1,000,000:1 對比度。')
    corrected, status = repair_missing_citation(QUERY, raw, [DISPLAY])
    assert status == 'repaired'
    assert corrected.endswith('[SPEC-002]')


def test_hallucinated_number_without_citation_is_rejected(tmp_path):
    result = ask_with('這台螢幕支援 360Hz 更新率。', tmp_path)
    assert result.action == 'REFUSE'
    assert result.reason == 'numeric_claim_not_in_evidence'
    assert '360Hz' not in result.answer


def test_hallucinated_number_with_valid_citation_still_rejected(tmp_path):
    result = ask_with('螢幕是 360Hz [SPEC-002]。', tmp_path)
    assert result.action == 'REFUSE'
    assert result.reason == 'numeric_claim_not_in_evidence'


def test_unit_mismatch_is_not_accepted():
    assert ('240','w') in unsupported_numeric_facts('240W', [DISPLAY])
    assert ('240','ms') in unsupported_numeric_facts('240ms', [DISPLAY])
    assert not unsupported_numeric_facts('240Hz 1ms', [DISPLAY])


def test_foreign_citation_is_not_repaired_or_allowed(tmp_path):
    result = ask_with('螢幕 240Hz [SPEC-999]', tmp_path)
    assert result.action == 'REFUSE'
    assert result.reason == 'citation_outside_retrieved_evidence'


def test_mixed_evidence_not_glued_to_single_source():
    battery = Hit(next(d for d in DOCS if d.field == 'battery'), 0.8)
    answer = '螢幕 240Hz，電池 99Wh。'
    repaired, status = repair_missing_citation('螢幕與電池規格？', answer, [DISPLAY, battery])
    assert repaired == answer
    assert status == 'ambiguous_evidence'


def test_no_retrieved_evidence_never_creates_citation():
    answer, status = repair_missing_citation(QUERY, '螢幕 240Hz。', [])
    assert answer == '螢幕 240Hz。'
    assert status == 'unsupported_numeric_claim'


def test_old_citation_already_present_remains_unchanged():
    original = 'AM6H OLED 240Hz [SPEC-002]。'
    answer, status = repair_missing_citation(QUERY, original, [DISPLAY])
    assert answer == original and status == 'existing_citation'


def test_citation_digits_are_not_numeric_claims():
    assert numeric_facts('OLED [SPEC-002]') == []


def test_audit_records_success_not_original_question(tmp_path):
    result = ask_with('螢幕 240Hz。', tmp_path)
    line = (tmp_path/'audit.jsonl').read_text(encoding='utf-8')
    assert result.action == 'ALLOW'
    assert '螢幕有哪些特色' not in line
    assert '"action": "ALLOW"' in line


def test_generated_evaluation_uses_guarded_output_not_raw_generator():
    from eval_answer import evaluate
    rows = [{
        'id': 'SCREEN', 'question': QUERY, 'kind': 'answerable',
        'expected_fields': ['display'], 'expected_sku': None,
        'required_terms': ['240Hz'], 'forbidden_terms': [],
        'expected_source': 'SPEC-002',
    }]
    report = evaluate(rows, Retriever(DOCS), FixedGenerator('螢幕 240Hz。'))
    case = report['cases'][0]
    assert case['answer'] == '螢幕 240Hz。 [SPEC-002]'
    assert case['answer_source'] == 'llm'
    assert case['answer_pass_heuristic']


def test_generated_evaluation_reports_fallback_for_unsupported_number():
    from eval_answer import evaluate
    rows = [{
        'id': 'SCREEN', 'question': QUERY, 'kind': 'answerable',
        'expected_fields': ['display'], 'expected_sku': None,
        'required_terms': ['360Hz'], 'forbidden_terms': [],
        'expected_source': 'SPEC-002',
    }]
    report = evaluate(rows, Retriever(DOCS), FixedGenerator('螢幕 360Hz。'))
    case = report['cases'][0]
    assert case['action'] == 'REFUSE'
    assert case['reason'] == 'numeric_claim_not_in_evidence'
    assert case['answer_source'] == 'output_fallback'
    assert not case['answer_pass_heuristic']
