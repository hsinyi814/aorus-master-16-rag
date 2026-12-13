"""Numeric grounding: real GPU-evaluation regressions from December 11."""
from pathlib import Path

from aorus_rag.citation_repair import numeric_facts, unsupported_numeric_facts
from aorus_rag.data import load_evidence
from aorus_rag.moderation import Moderation
from aorus_rag.pipeline import ModeratedRAG
from aorus_rag.retrieval import Retriever

ROOT = Path(__file__).resolve().parents[1]
DOCS = load_evidence(ROOT / 'data/official_snapshot.json')
RAG = ModeratedRAG(Retriever(DOCS))


def test_trademark_not_swallow_thunderbolt_number():
    assert ('5', '') in numeric_facts('Thunderbolt™5')
    assert ('4', '') in numeric_facts('Thunderbolt™4')
    assert ('5', '') in numeric_facts('Thunderbolt® 5')


def test_thunderbolt_generation_still_rejects_wrong_number():
    from aorus_rag.retrieval import Hit
    left = next(d for d in DOCS if d.field == 'ports_left')
    assert ('5', '') not in unsupported_numeric_facts('Thunderbolt 5', [Hit(left,1)])
    assert ('4', '') in unsupported_numeric_facts('Thunderbolt 4', [Hit(left,1)])
    right = next(d for d in DOCS if d.field == 'ports_right')
    assert ('4', '') not in unsupported_numeric_facts('Thunderbolt 4', [Hit(right,1)])
    assert ('5', '') in unsupported_numeric_facts('Thunderbolt 5', [Hit(right,1)])


def test_left_and_right_direct_answer_allowed():
    a = RAG.ask('左側有 Thunderbolt 5 嗎？')
    b = RAG.ask('右側的 Thunderbolt 是哪一代？')
    assert a.action == b.action == 'ALLOW'
    assert a.answer_source == b.answer_source == 'direct_spec'
    assert 'Thunderbolt 5 [SPEC-005]' in a.answer
    assert 'Thunderbolt 4 [SPEC-006]' in b.answer


def test_ram_max_uses_official_64_not_inferred_stick_size():
    a=RAG.ask('How much RAM does it support?')
    assert a.action == 'ALLOW'
    assert a.answer_source == 'direct_spec'
    assert '64GB' in a.answer and '[SPEC-003]' in a.answer
    assert '32GB' not in a.answer


def test_chassis_dimensions_not_redirected():
    a=RAG.ask('機身長寬高是多少？')
    assert a.action == 'ALLOW'
    assert a.answer_source == 'direct_spec'
    assert '[SPEC-010]' in a.answer and '357' in a.answer and '29.9' in a.answer


def test_wrong_units_are_still_rejected():
    from aorus_rag.retrieval import Hit
    left=next(d for d in DOCS if d.field == 'ports_left')
    assert ('5', 'w') in unsupported_numeric_facts('5W', [Hit(left,1)])


def test_ttft_refusal_is_excluded_from_successful_latency():
    from benchmark_safe_stream import summarize
    samples=[
        {'mode':'baseline','visible_first_chunk_ms':100.0,'success':True},
        {'mode':'moderated','visible_first_chunk_ms':None,'success':False,
         'refusal_visible_first_chunk_ms':6000.0, 'reason':'numeric_claim_not_in_evidence'},
    ]
    result=summarize(samples)
    assert result['moderated']['n'] == 0
    assert result['moderated']['refusals'] == 1
    assert result['moderated']['mean_visible_first_chunk_ms'] is None
    assert result['visible_first_chunk_overhead_mean_ms'] is None
    assert result['status'] == 'no_successful_safe_answers'


def test_ttft_only_successful_rows_are_averaged():
    from benchmark_safe_stream import summarize
    result=summarize([
        {'mode':'baseline','visible_first_chunk_ms':100.,'success':True},
        {'mode':'baseline','visible_first_chunk_ms':120.,'success':True},
        {'mode':'moderated','visible_first_chunk_ms':1000.,'success':True},
        {'mode':'moderated','visible_first_chunk_ms':None,'success':False,
         'refusal_visible_first_chunk_ms':5000.},
    ])
    assert result['moderated']['n'] == 1
    assert result['moderated']['attempts'] == 2
    assert result['moderated']['success_rate'] == 0.5
    assert result['moderated']['mean_visible_first_chunk_ms'] == 1000
