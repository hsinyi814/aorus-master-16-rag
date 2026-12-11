import copy
import json
from pathlib import Path
import pytest
from aorus_rag.promote_official import prepare_reviewed_snapshot
from aorus_rag.data import load_evidence
from aorus_rag.retrieval import Retriever
from aorus_rag.spec_answer import direct_answer

ROOT=Path(__file__).resolve().parents[1]
def read(name): return json.loads((ROOT/name).read_text(encoding='utf8'))

def fixture():
    return read('tests/fixtures/official_snapshot_original.json'),read('tests/fixtures/candidate_from_html.json'),read('tests/fixtures/official_source_audit.json')

def test_proposed_snapshot_preserves_all_existing_ids_and_adds_color(tmp_path):
    old,candidate,audit=fixture()
    proposed,summary=prepare_reviewed_snapshot(old,candidate,audit)
    assert len(proposed['records'])==16
    assert [ (x['variant'],x['field']) for x in proposed['records'][:15] ] == [(x['variant'],x['field']) for x in old['records']]
    assert summary['new_evidence_ids']==['SPEC-016']
    assert proposed['records'][15]['field']=='color'
    assert proposed['review_status']=='pending_manual_approval'
    path=tmp_path/'review.json'
    path.write_text(json.dumps(proposed,ensure_ascii=False),encoding='utf8')
    docs=load_evidence(path)
    assert [d.eid for d in docs]==[f'SPEC-{i:03d}' for i in range(1,17)]
    retriever=Retriever(docs)
    assert '16GB GDDR7' in direct_answer('BYH 的顯示卡記憶體是多少？',retriever.search('BYH 的顯示卡記憶體是多少？'))
    assert 'Thunderbolt 4' in direct_answer('右側的 Thunderbolt 是哪一代？',retriever.search('右側的 Thunderbolt 是哪一代？'))
    assert 'Thunderbolt 5' in direct_answer('左側有 Thunderbolt 5 嗎？',retriever.search('左側有 Thunderbolt 5 嗎？'))

def test_audit_with_issues_is_rejected():
    old,candidate,audit=fixture()
    audit['issues']=['uncertain page']
    with pytest.raises(ValueError,match='unresolved issues'):
        prepare_reviewed_snapshot(old,candidate,audit)

def test_candidate_changed_after_audit_is_rejected():
    old,candidate,audit=fixture()
    candidate['records'][7]['value']='OTHER PRODUCT'
    with pytest.raises(ValueError,match='differs from audited'):
        prepare_reviewed_snapshot(old,candidate,audit)

def test_missing_existing_field_is_rejected():
    old,candidate,audit=fixture()
    candidate['records']=[x for x in candidate['records'] if x['field']!='battery']
    audit['candidate_records']=candidate['records']
    audit['parsed_record_count']=len(candidate['records'])
    with pytest.raises(ValueError,match='omits'):
        prepare_reviewed_snapshot(old,candidate,audit)
