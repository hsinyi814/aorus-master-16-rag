"""Regressions found in the 2026-12-11 generated-answer review."""
from pathlib import Path

from aorus_rag.data import load_evidence
from aorus_rag.generation import clean_generated_answer
from aorus_rag.pipeline import normalize_citations
from aorus_rag.retrieval import Retriever
from aorus_rag.spec_answer import direct_answer
from eval_answer import grade_text

ROOT = Path(__file__).resolve().parents[1]

def test_trademark_marks_are_lexically_equivalent_without_confusing_models():
    bzh = {'required_terms': ['RTX 5090'], 'forbidden_terms': ['RTX 5080', 'RTX 5070'], 'expected_source': 'SPEC-013'}
    byh = {'required_terms': ['RTX 5080'], 'forbidden_terms': ['RTX 5090'], 'expected_source': 'SPEC-014'}
    assert grade_text('NVIDIA GeForce RTX™ 5090 [SPEC-013]', bzh)['pass_']
    assert grade_text('NVIDIA GeForce RTX®5080 [SPEC-014]', byh)['pass_']
    assert not grade_text('NVIDIA GeForce RTX™ 5080 [SPEC-013]', bzh)['pass_']
    assert not grade_text('NVIDIA GeForce RTX™5090 [SPEC-014]', byh)['pass_']

def test_evidence_echo_removed_but_normal_answer_preserved():
    answer = 'The display is 2560×1600 [SPEC-002].\n\n[SPEC-002] 螢幕 display | Value: very long source record'
    assert clean_generated_answer(answer) == 'The display is 2560×1600 [SPEC-002].'
    assert clean_generated_answer('The display is 2560×1600 [SPEC-002].') == 'The display is 2560×1600 [SPEC-002].'
    assert clean_generated_answer('Answer [SPEC-002]\nSource [SPEC-002] | Applies to all') == 'Answer [SPEC-002]'

def test_citation_normalization_does_not_remove_distinct_sources():
    assert normalize_citations('BZH [SPEC-013]。[SPEC-013]') == 'BZH [SPEC-013]。'
    assert '[SPEC-014]' in normalize_citations('BZH [SPEC-013] and BYH [SPEC-014]')

def test_ssd_answer_does_not_claim_four_tb_per_slot():
    retriever = Retriever(load_evidence(ROOT / 'data/official_snapshot.json'))
    query = 'Can I install an additional SSD?'
    answer = direct_answer(query, retriever.search(query))
    assert answer is not None and '[SPEC-004]' in answer
    assert 'two M.2 slots' in answer
    assert 'not a per-slot' in answer
    assert 'single M.2 slot' not in answer

def test_color_field_is_allowed_by_source_moderation():
    from aorus_rag.moderation import Moderation
    evidence = load_evidence(ROOT / 'data/official_snapshot.json')
    color = next(e for e in evidence if e.field == 'color')
    assert Moderation.approved_source(color)
