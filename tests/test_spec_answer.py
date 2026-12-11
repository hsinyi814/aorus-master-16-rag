from pathlib import Path
from aorus_rag.data import load_evidence
from aorus_rag.retrieval import Retriever
from aorus_rag.spec_answer import direct_answer
from eval_answer import grade_text

ROOT = Path(__file__).resolve().parents[1]
retriever = Retriever(load_evidence(ROOT/'data/official_snapshot.json'))

def answer(q):
    return direct_answer(q, retriever.search(q))

def test_gpu_memory_is_graphics_not_ram():
    a = answer('BYH 的顯示卡記憶體是多少？')
    assert '16GB GDDR7' in a and '[SPEC-014]' in a and '64GB' not in a

def test_gpu_memory_other_sku():
    assert '12GB GDDR7' in answer('BXH 的 GPU VRAM 是多少？')
    assert '24GB GDDR7' in answer('Does BZH have 24GB graphics memory?')

def test_port_generation_cannot_confuse_dp_version():
    a = answer('右側的 Thunderbolt 是哪一代？')
    assert 'Thunderbolt 4' in a and 'DisplayPort 1.4' not in a
    assert 'Thunderbolt 5' in answer('左側有 Thunderbolt 5 嗎？')

def test_adapter_wattage_not_weight():
    a = answer('330W adapter 的輸出額定功率是？')
    assert '330W' in a and 'SPEC-008' in a and '電壓' in a
    assert answer('變壓器重量是多少公斤？') is None

def test_ambiguous_gpu_does_not_guess():
    assert answer('AM6H GPU memory?') is None

def test_number_equivalence_but_not_mismatched():
    case = {'required_terms':['two'], 'forbidden_terms':[], 'expected_source':'SPEC-003'}
    assert grade_text('有兩個 SO-DIMM 插槽 [SPEC-003]',case)['pass_']
    assert grade_text('有一個 SO-DIMM 插槽 [SPEC-003]',case)['pass_'] is False
