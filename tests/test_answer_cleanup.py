"""Answer cleanup regressions based on the user-observed GPU evaluation."""
from pathlib import Path

from aorus_rag.data import load_evidence
from aorus_rag.generation import clean_generated_answer
from aorus_rag.retrieval import Retriever
from aorus_rag.spec_answer import direct_answer
from eval_answer import grade_text

ROOT = Path(__file__).resolve().parents[1]
RETRIEVER = Retriever(load_evidence(ROOT / 'data/official_snapshot.json'))


def answer(query):
    return direct_answer(query, RETRIEVER.search(query))


def test_a08_conditional_yes_with_evidence_and_no_slot_capacity_claim():
    text = answer('Can I install an additional SSD?')
    assert text is not None and text.startswith('Yes,')
    assert 'if a compatible M.2 slot is available' in text
    assert 'two M.2 slots' in text and '[SPEC-004]' in text
    assert 'not a per-slot' in text
    assert grade_text(text, {
        'required_terms': ['Yes|可以|能夠|支援|支持'],
        'forbidden_terms': [], 'expected_source': 'SPEC-004',
    })['pass_']


def test_a08_chinese_answer_keeps_qualifier():
    text = answer('可以加裝 SSD 嗎？')
    assert text is not None and '可以在有相容且可用' in text
    assert '[SPEC-004]' in text


def test_a01_a02_a19_concise_models_with_correct_variant():
    for query, sku, gpu, source in [
        ('BZH 的 GPU 是什麼？', 'BZH', 'RTX 5090', 'SPEC-013'),
        ('Which graphics card is in BYH?', 'BYH', 'RTX 5080', 'SPEC-014'),
        ('BZH 的 graphics model?', 'BZH', 'RTX 5090', 'SPEC-013'),
    ]:
        text = answer(query)
        assert text is not None
        assert sku in text and gpu in text and f'[{source}]' in text
        assert 'AI Boost' not in text and 'MHz' not in text
        assert text.count(f'[{source}]') == 1


def test_gpu_vram_still_uses_existing_more_specific_answer():
    assert '16GB GDDR7 [SPEC-014]' in answer('BYH 的顯示卡記憶體是多少？')


def test_a02_inline_echo_in_chinese_is_removed():
    raw = ('The graphics card in BYH is NVIDIA GeForce RTX 5080 [SPEC-014]. '
           '顯示晶片 GPU BYH | 值: NVIDIA GeForce RTX 5080 Laptop GPU 16GB')
    assert clean_generated_answer(raw) == 'The graphics card in BYH is NVIDIA GeForce RTX 5080 [SPEC-014].'


def test_existing_newline_echo_and_normal_answer():
    raw = '2560×1600 [SPEC-002].\n[SPEC-002] 螢幕 display | Value: 2560×1600'
    assert clean_generated_answer(raw) == '2560×1600 [SPEC-002].'
    plain = 'The right side includes Thunderbolt 4 [SPEC-006].'
    assert clean_generated_answer(plain) == plain


def test_grader_flags_a02_raw_field_record_if_not_cleaned():
    case = {'required_terms': ['RTX 5080'], 'forbidden_terms': ['RTX 5090'],
            'expected_source': 'SPEC-014'}
    bad = ('The GPU is RTX 5080 [SPEC-014]. '
           '顯示晶片 GPU BYH | 值: NVIDIA GeForce RTX 5080')
    assert grade_text(bad, case)['raw_internal_format']
    assert not grade_text(bad, case)['pass_']
    assert grade_text(clean_generated_answer(bad), case)['pass_']
