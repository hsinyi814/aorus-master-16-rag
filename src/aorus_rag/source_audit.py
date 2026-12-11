"""Auditable, conservative comparison between live official markup and a reviewed RAG snapshot.

Never automatically promotes newly parsed HTML into trusted evidence. A reviewer must
inspect the candidate, confirm SKU mapping and then approve a controlled update.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from bs4 import BeautifulSoup
from .ingest import OFFICIAL_URL, parse_html

GPU_EXPECTED = {'BZH':('5090','24GB'), 'BYH':('5080','16GB'), 'BXH':('5070 Ti','12GB')}

def verify_snapshot(snapshot: dict) -> dict:
    issues = []
    if snapshot.get('source_url') != OFFICIAL_URL:
        issues.append('snapshot URL differs from the exact official URL')
    records = snapshot.get('records', [])
    keyed = {}
    for row in records:
        key=(row.get('variant'),row.get('field'))
        if key in keyed: issues.append(f'duplicate field {key}')
        keyed[key] = row.get('value', '')
    for sku,(model,mem) in GPU_EXPECTED.items():
        value = keyed.get((sku,'gpu'),'')
        if model.casefold() not in value.casefold() or mem.casefold() not in value.casefold():
            issues.append(f'{sku} GPU mapping is missing or inconsistent with the reviewed official reference')
    return {'pass':not issues,'issues':issues,'snapshot_record_count':len(records)}

def audit_html(html: str, snapshot: dict) -> dict:
    """Extract trustworthy explicit structures; do not infer SKU from text order."""
    soup=BeautifulSoup(html,'html.parser')
    text=soup.get_text(' ',strip=True)
    report=verify_snapshot(snapshot)
    report['html_sha256']=hashlib.sha256(html.encode('utf8')).hexdigest()
    report['official_product_heading_found']=bool(re.search(r'AORUS\s+MASTER\s+16\s+AM6H',text,re.I))
    if not report['official_product_heading_found']:
        report['issues'].append('product heading not verified')
    try:
        candidate=parse_html(html)
        report['candidate_records']=candidate
        report['parsed_record_count']=len(candidate)
    except ValueError as exc:
        report['candidate_records']=[]
        report['parsed_record_count']=0
        report['issues'].append('structured parser: '+str(exc))
    indexed={(r['variant'],r['field']):r['value'] for r in report['candidate_records']}
    mismatches=[]
    for row in snapshot.get('records',[]):
        key=(row['variant'],row['field'])
        if key in indexed and re.sub(r'\s+','',row['value']).casefold() != re.sub(r'\s+','',indexed[key]).casefold():
            mismatches.append({'variant':key[0],'field':key[1], 'snapshot_value':row['value'], 'candidate_value':indexed[key]})
    report['differences_needing_review']=mismatches
    report['captured_at_utc']=datetime.now(timezone.utc).isoformat()
    report['trusted_evidence_modified']=False
    report['pass']=not report['issues'] and not mismatches
    return report

def main():
    parser=argparse.ArgumentParser(description='Official webpage / curated evidence audit; never writes production evidence')
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--fetch',action='store_true')
    group.add_argument('--html',type=Path)
    parser.add_argument('--snapshot',type=Path,default=Path('data/official_snapshot.json'))
    parser.add_argument('--out',type=Path,default=Path('results/official_source_audit.json'))
    a=parser.parse_args()
    if a.fetch:
        import requests
        r=requests.get(OFFICIAL_URL, timeout=30,headers={'User-Agent':'Mozilla/5.0 (compatible; source-audit/1.0)'})
        r.raise_for_status()
        html=r.text
        a.out.parent.mkdir(parents=True,exist_ok=True)
        (a.out.parent/'official_page_captured.html').write_text(html,encoding='utf8')
    else: html=a.html.read_text(encoding='utf8')
    report=audit_html(html,json.loads(a.snapshot.read_text(encoding='utf8')))
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    print(f"Official audit: parsed={report['parsed_record_count']}; issues={len(report['issues'])}; diffs={len(report['differences_needing_review'])}; saved={a.out}")
    if report['issues']:
        for issue in report['issues']:print('REVIEW:',issue)
    print('Manual approval is required; the RAG snapshot is unchanged.')

if __name__=='__main__':main()
