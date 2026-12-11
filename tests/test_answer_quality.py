import json
from pathlib import Path
from aorus_rag.data import load_evidence
from aorus_rag.retrieval import Retriever
from aorus_rag.generation import refusal, render_context
from eval_answer import grade_text,evaluate
ROOT=Path(__file__).resolve().parents[1]

def test_qa_dataset_evidence():
    retriever=Retriever(load_evidence(ROOT/'data/official_snapshot.json'))
    cases=json.loads((ROOT/'data/eval_answer_cases.json').read_text(encoding='utf-8'))
    report=evaluate(cases,retriever)
    assert report['evidence_total']['passed']==len(cases), [r for r in report['cases'] if not r['evidence_pass']]

def test_raw_record_prefixes_not_passed_to_generator():
    r=Retriever(load_evidence(ROOT/'data/official_snapshot.json'))
    text=render_context(r.search('BZH GPU'))
    assert 'SKU=' not in text
    assert 'SPEC-013' in text

def test_refusal_respects_query_language():
    assert '官方' in refusal('變壓器重量多少？')
    assert 'official' in refusal('How much does the adapter weigh?')
    assert 'BZH' in refusal('Which GPU does AM6H have?')

def test_answer_grade_rejects_wrong_sku_and_internal_record():
    case={'required_terms':['RTX 5090'],'forbidden_terms':['RTX 5080'],'expected_source':'SPEC-013'}
    assert grade_text('BZH uses RTX 5090 [SPEC-013].',case)['pass_']
    assert not grade_text('BZH uses RTX 5080 [SPEC-013].',case)['pass_']
    assert not grade_text('SKU=ALL / RTX 5090 [SPEC-013]',case)['pass_']
