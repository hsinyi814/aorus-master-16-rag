"""Create a reviewable official-data snapshot without changing production evidence.

Existing evidence order is preserved so SPEC-001..SPEC-015 remain stable.
Manually review the produced diff before copying it over official_snapshot.json.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

EXPECTED_GPU = {'BZH': ('5090', '24GB', '175W'), 'BYH': ('5080', '16GB', '175W'), 'BXH': ('5070 Ti', '12GB', '140W')}


def prepare_reviewed_snapshot(snapshot: dict, candidate: dict, audit: dict) -> tuple[dict, dict]:
    if audit.get('issues'):
        raise ValueError('Audit contains unresolved issues; refusing preparation')
    if audit.get('parsed_record_count') != len(candidate.get('records', [])):
        raise ValueError('Audit count is inconsistent with candidate')
    if audit.get('candidate_records') != candidate.get('records'):
        raise ValueError('Candidate differs from audited source')
    if snapshot.get('source_url') != candidate.get('source_url'):
        raise ValueError('Source URLs are inconsistent')
    if not candidate.get('review_required'):
        raise ValueError('Candidate must explicitly remain review-required')
    old = snapshot.get('records', [])
    incoming = candidate.get('records', [])
    old_keys = [(x['variant'], x['field']) for x in old]
    new_keys = [(x['variant'], x['field']) for x in incoming]
    if len(old_keys) != len(set(old_keys)) or len(new_keys) != len(set(new_keys)):
        raise ValueError('Duplicate variant/field key')
    by_key = {(x['variant'], x['field']): x for x in incoming}
    if not set(old_keys).issubset(by_key):
        raise ValueError('The new snapshot omits an existing specification')
    if any(x['variant'] not in {'ALL', 'BZH', 'BYH', 'BXH'} for x in incoming):
        raise ValueError('Unrecognized variant')
    for sku, values in EXPECTED_GPU.items():
        gpu = by_key[(sku, 'gpu')]['value'].casefold()
        if any(v.casefold() not in gpu for v in values):
            raise ValueError(f'Unexpected {sku} GPU data')
    # Two hardware-specific consistency checks critical to earlier failures.
    if 'thunderbolt' not in by_key[('ALL', 'ports_left')]['value'].casefold() or '5' not in by_key[('ALL', 'ports_left')]['value']:
        raise ValueError('Left-side port mapping appears incorrect')
    if 'thunderbolt' not in by_key[('ALL', 'ports_right')]['value'].casefold() or '4' not in by_key[('ALL', 'ports_right')]['value']:
        raise ValueError('Right-side port mapping appears incorrect')
    # Keep curated bilingual labels for multilingual retrieval, but use values extracted from HTML.
    new_rows = [{**x, 'value': by_key[(x['variant'], x['field'])]['value']} for x in old]
    additions = [x.copy() for x in incoming if (x['variant'], x['field']) not in set(old_keys)]
    new_rows.extend(additions)
    updated = {**snapshot, 'records': new_rows,
               'note': 'Prepared from saved official Nuxt HTML and audit; manually review before activation. Original SPEC ID order preserved.',
               'review_status': 'pending_manual_approval', 'official_html_sha256': audit.get('html_sha256'),
               'captured_on': candidate.get('captured_on')}
    summary = {
        'status': 'PENDING_MANUAL_APPROVAL', 'original_record_count': len(old),
        'proposed_record_count': len(new_rows), 'changed_values': len([x for x in old if x['value'] != by_key[(x['variant'],x['field'])]['value']]),
        'added_fields': [{'variant':x['variant'],'field':x['field']} for x in additions],
        'preserved_evidence_ids': [f'SPEC-{i:03d}' for i in range(1,len(old)+1)],
        'new_evidence_ids': [f'SPEC-{i:03d}' for i in range(len(old)+1,len(new_rows)+1)],
        'official_html_sha256': audit.get('html_sha256'),
        'input_sha256': hashlib.sha256(json.dumps(incoming,ensure_ascii=False,sort_keys=True).encode()).hexdigest(),
        'manual_review_required': True, 'production_snapshot_modified': False
    }
    return updated,summary


def main():
    parser=argparse.ArgumentParser(description='Prepare proposed RAG evidence; NEVER modify production snapshot')
    parser.add_argument('--snapshot', type=Path, default=Path('data/official_snapshot.json'))
    parser.add_argument('--candidate', type=Path, default=Path('results/candidate_from_html.json'))
    parser.add_argument('--audit', type=Path, default=Path('results/official_source_audit.json'))
    parser.add_argument('--out', type=Path, default=Path('results/proposed_official_snapshot.json'))
    parser.add_argument('--report', type=Path, default=Path('results/proposed_snapshot_review.json'))
    args=parser.parse_args()
    if args.out.resolve() == args.snapshot.resolve():
        parser.error('--out must not overwrite the trusted snapshot')
    read=lambda p: json.loads(p.read_text(encoding='utf-8'))
    updated,summary=prepare_reviewed_snapshot(read(args.snapshot),read(args.candidate),read(args.audit))
    for path,obj in ((args.out,updated),(args.report,summary)):
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(f"Proposed records: {summary['proposed_record_count']}; changed values: {summary['changed_values']}; added: {summary['added_fields']}")
    print(f'Manual review required: {args.out} | {args.report}')

if __name__=='__main__': main()
