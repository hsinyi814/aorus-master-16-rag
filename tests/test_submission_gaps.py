import json
from pathlib import Path
from aorus_rag.source_audit import verify_snapshot,audit_html
from aorus_rag.pipeline import normalize_citations

ROOT=Path(__file__).resolve().parents[1]
SNAPSHOT=json.loads((ROOT/'data/official_snapshot.json').read_text(encoding='utf8'))

def test_curated_snapshot_matches_known_gpu_variant_mappings():
    assert verify_snapshot(SNAPSHOT)['pass']

def test_cannot_promote_unstructured_webpage_into_index():
    report=audit_html('<h1>AORUS MASTER 16 AM6H</h1><p>RTX 5090 / 5080 / 5070 Ti</p>',SNAPSHOT)
    assert not report['pass']
    assert report['candidate_records']==[]
    assert not report['trusted_evidence_modified']

def test_structured_explicit_variant_html_is_parsed():
    html='''<h1>AORUS MASTER 16 AM6H</h1><table><tr><th>規格</th><th>BZH</th><th>BYH</th><th>BXH</th></tr><tr><td>顯示晶片</td><td>RTX 5090 24GB</td><td>RTX 5080 16GB</td><td>RTX 5070 Ti 12GB</td></tr></table>'''
    report=audit_html(html,SNAPSHOT)
    assert report['parsed_record_count']==3
    assert report['candidate_records'][0]['variant']=='BZH'
    assert len(report['differences_needing_review'])==3

def test_duplicate_citation_removed():
    assert normalize_citations('RTX [SPEC-013]。[SPEC-013]')=='RTX [SPEC-013]。'


def test_saved_official_nuxt_fixture_parses_explicit_skus():
    # Compact, synthetic fixture using Nuxt's index-referenced structure.
    # No production index numbers should appear in the parser.
    from aorus_rag.ingest import parse_html
    from bs4 import BeautifulSoup
    import json
    sku_rows = [
        ('BZH', 'NVIDIA GeForce RTX 5090 Laptop GPU 24GB GDDR7'),
        ('BYH', 'NVIDIA GeForce RTX 5080 Laptop GPU 16GB GDDR7'),
        ('BXH', 'NVIDIA GeForce RTX 5070 Ti Laptop GPU 12GB GDDR7'),
    ]
    payload = []
    def add(v):
        payload.append(v)
        return len(payload) - 1
    model = add('AORUS MASTER 16 AM6H')
    info = add({'modelName': model})
    base = add({'info': info})
    groups = []
    for sku, gpu in sku_rows:
        title = add('AORUS MASTER 16 ' + sku)
        label = add('顯示晶片')
        content = add(gpu)
        item = add({'itemTitle': label, 'itemContent': content})
        items = add([item])
        groups.append(add({'title': title, 'specItem': items}))
    group_ref = add(groups)
    add({'baseInfo': base, 'tabSpec': group_ref})
    html = '<h1>AORUS MASTER 16 AM6H</h1><script id="__NUXT_DATA__" type="application/json">' + json.dumps(payload) + '</script>'
    rows = parse_html(html)
    assert len(rows) == 3
    assert {r['variant']: r['value'] for r in rows} == dict(sku_rows)


def test_nuxt_invalid_duplicate_sku_fails_closed():
    from aorus_rag.ingest import parse_html
    import pytest
    import json
    p=['AORUS MASTER 16 AM6H']
    p.extend([{'modelName':0},{'info':1},'AORUS MASTER 16 BZH',
              '顯示晶片','RTX 5090',{'itemTitle':4,'itemContent':5},[6],
              {'title':3,'specItem':7},[8,8,8],{'baseInfo':2,'tabSpec':9}])
    html='<script id="__NUXT_DATA__" type="application/json">'+json.dumps(p)+'</script>'
    with pytest.raises(ValueError,match='Duplicate'):
        parse_html(html)
