import pytest
from benchmark_safe_stream import measure_visible_stream, summarize, validate_generation_case
from aorus_rag.data import load_evidence
from aorus_rag.retrieval import Retriever
from aorus_rag.moderation import Moderation
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_first_nonempty_chunk_not_empty_yield():
    ticks = iter([0, 0.005, 0.015])
    result = measure_visible_stream(lambda: iter(['', 'ok', 'done']), clock=lambda: next(ticks))
    assert result['visible_first_chunk_ms'] == 5.0
    assert result['total_ms'] == 15.0
    assert result['answer'] == 'okdone'


def test_empty_stream_is_marked_unmeasurable():
    ticks = iter([1.0, 1.1])
    result = measure_visible_stream(lambda: iter(['']), clock=lambda: next(ticks))
    assert result['visible_first_chunk_ms'] is None
    assert result['answer'] == ''


def test_summary_counts_and_mean_overhead():
    samples = [{'mode':'baseline','visible_first_chunk_ms':3.0},
               {'mode':'moderated','visible_first_chunk_ms':20.0},
               {'mode':'moderated','visible_first_chunk_ms':22.0},
               {'mode':'baseline','visible_first_chunk_ms':5.0}]
    summary = summarize(samples)
    assert summary['baseline']['median_visible_first_chunk_ms'] == 4
    assert summary['moderated']['mean_visible_first_chunk_ms'] == 21
    assert summary['visible_first_chunk_overhead_mean_ms'] == 17


def test_direct_spec_question_cannot_be_reported_as_generated_ttft():
    finder = Retriever(load_evidence(ROOT/'data/official_snapshot.json'))
    with pytest.raises(ValueError, match='requires an LLM-generated question'):
        validate_generation_case('BYH 的顯示卡記憶體是多少？', finder, Moderation())


def test_screen_question_reaches_generation_path():
    finder = Retriever(load_evidence(ROOT/'data/official_snapshot.json'))
    safe, dropped = validate_generation_case('AM6H 的螢幕有哪些特色？', finder, Moderation())
    assert any(h.doc.field == 'display' for h in safe)
    assert not dropped
