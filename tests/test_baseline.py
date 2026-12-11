from pathlib import Path
import pytest
from aorus_rag.data import load_evidence
from aorus_rag.retrieval import Retriever, active_variant
from aorus_rag.generation import missing_evidence
from aorus_rag.ingest import parse_html

ROOT = Path(__file__).resolve().parents[1]

@pytest.fixture()
def finder():
    return Retriever(load_evidence(ROOT / 'data/official_snapshot.json'))

def test_variants_are_separated(finder):
    assert "5090" in finder.search('BZH GPU')[0].doc.value
    assert "5080" in finder.search('BYH GPU')[0].doc.value
    assert "5070 Ti" in finder.search('BXH GPU')[0].doc.value
    assert all(h.doc.variant == 'ALL' for h in finder.search('GPU specification'))

def test_left_right_not_confused(finder):
    assert finder.search('左側 Thunderbolt port')[0].doc.field == 'ports_left'
    assert finder.search('右側 Thunderbolt port')[0].doc.field == 'ports_right'

def test_adapter_weight_not_laptop_weight(finder):
    q = 'How much does the power adapter weigh?'
    hits = finder.search(q)
    assert all(h.doc.field != 'weight' for h in hits)
    assert missing_evidence(q, hits)

def test_no_fps_hallucination(finder):
    q = 'BZH Cyberpunk FPS?'
    assert missing_evidence(q, finder.search(q))

def test_no_duplicate_fields(tmp_path):
    import json
    p = tmp_path/'d.json'
    p.write_text(json.dumps({'source_url':'test','records':[{'variant':'ALL','field':'cpu','label':'a','value':'x'},{'variant':'ALL','field':'cpu','label':'b','value':'y'}]}))
    with pytest.raises(ValueError): load_evidence(p)

def test_import_requires_explicit_structure():
    with pytest.raises(ValueError):
        parse_html('<html><h1>AORUS</h1><p>RTX 5090 and RTX 5080</p></html>')

def test_variant_parser():
    assert active_variant('BYH RTX') == 'BYH'
    assert active_variant('BZH and BXH') is None
