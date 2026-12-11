"""Evidence-level and optional generated-answer evaluation, without a RAG framework.

Retrieval/evidence checks are not answer accuracy. Generated grading uses transparent
string assertions and MUST be paired with manual review for factual/semantic claims.
"""
from __future__ import annotations
import argparse
import json
import re
from pathlib import Path
from aorus_rag.data import load_evidence
from aorus_rag.retrieval import Retriever
from aorus_rag.generation import GGUFGenerator, missing_evidence, refusal
from aorus_rag.spec_answer import direct_answer
from aorus_rag.pipeline import normalize_citations, ModeratedRAG
from aorus_rag.generation import clean_generated_answer

ROOT = Path(__file__).resolve().parent

def normalized(s: str) -> str:
    """Match semantic model names irrespective of trademark glyphs or spacing."""
    return re.sub(r"[\s\u2122\u00ae\u00a9]+", "", s).casefold()


def equivalent_term_present(answer: str, alternatives: str) -> bool:
    text = normalized(answer)
    for alt in alternatives.split('|'):
        token = normalized(alt)
        if token in {'two', '2', '兩個', '两个', '二個', '兩', '二'}:
            if re.search(r'(?<!\d)2(?!\d)', answer) or re.search(r'兩(?:個|組|條)?|二(?:個|組|條)?|两个', answer):
                return True
        if token in text:
            return True
    return False

def grade_text(answer: str, case: dict) -> dict:
    """Conservative lexical checks, not a semantic LLM judge."""
    text = normalized(answer)
    missed = [t for t in case['required_terms'] if not equivalent_term_present(answer, t)]
    prohibited = [t for t in case['forbidden_terms'] if normalized(t) in text]
    raw = bool(re.search(r"(?:SKU\s*=|source\s*\[|<\s*think\s*>|(?:顯示晶片\s+GPU(?:\s+(?:BZH|BYH|BXH))?|螢幕\s+display)\s*\|\s*(?:Value|值)\s*:)", answer, re.I))
    citation = case.get('expected_source')
    missing_citation = bool(citation) and f'[{citation}]'.casefold() not in answer.casefold()
    return dict(pass_=not(missed or prohibited or raw or missing_citation),
                missing_terms=missed, forbidden_present=prohibited, raw_internal_format=raw,
                missing_citation=missing_citation)

def grade_precheck(answer: str, kind: str, unavailable: bool, action: str) -> bool:
    """Check expected refusal/clarification content, not merely no LLM call.

    In particular, an unrelated REDIRECT must never count as valid GPU SKU
    clarification. This remains a transparent lexical proxy, not a semantic judge.
    """
    if not unavailable or action != 'ALLOW' or re.search(r'<think>|SKU=', answer, re.I):
        return False
    if kind == 'ambiguous':
        return all(sku in answer for sku in ('BZH', 'BYH', 'BXH'))
    if kind == 'unanswerable':
        return any(part in answer.casefold() for part in
                   ('未提供', '不足', 'not provide', 'not specify', 'not available'))
    return False


def evaluate(cases: list[dict], retriever: Retriever, generator=None) -> dict:
    rows = []
    guarded = ModeratedRAG(retriever, generator) if generator is not None else None
    for case in cases:
        query = case['question']; hits = retriever.search(query)
        unavailable = missing_evidence(query,hits)
        ids = [h.doc.eid for h in hits]
        fields = {h.doc.field for h in hits}
        kind = case['kind']
        expected_precheck = kind != 'answerable'
        precheck_pass = unavailable == expected_precheck
        required_fields = set(case['expected_fields'])
        field_pass = bool(required_fields & fields) if kind == 'answerable' and required_fields else True
        sku = case['expected_sku']
        sku_pass = all(h.doc.variant in ({'ALL',sku} if sku else {'ALL'}) for h in hits)
        evidence_pass = precheck_pass and field_pass and sku_pass
        row = dict(id=case['id'], question=query, kind=kind, evidence_pass=evidence_pass,
                   precheck_pass=precheck_pass, field_pass=field_pass, sku_pass=sku_pass,
                   evidence_ids=ids, precheck=unavailable)
        if generator is not None:
            # Evaluate the SAME moderated pipeline that the CLI exposes; do not
            # grade raw unreviewed model text as though it were the safe answer.
            result = guarded.ask(query)
            answer = result.answer
            row['answer_source'] = result.answer_source
            row['action'] = result.action
            row['reason'] = result.reason
            row['answer'] = answer
            if kind == 'answerable':
                row['grading'] = grade_text(answer,case)
                row['answer_pass_heuristic'] = row['grading']['pass_']
            else:
                row['answer_pass_heuristic'] = grade_precheck(
                    answer, kind, unavailable, result.action)
        rows.append(row)
    def ratio(key: str, data: list[dict]):
        return {'passed':sum(bool(x[key]) for x in data),'total':len(data),
                'rate': round(sum(bool(x[key]) for x in data)/len(data),4) if data else None}
    report = {'methodology': {'evidence_pass':'precheck behavior + expected field hit + strict SKU isolation; NOT generated accuracy',
              'answer_pass_heuristic':'moderated pipeline output: required/forbidden terms with limited number equivalence + citation and raw-format check; NOT semantic factuality review'},
              'by_kind':{k:ratio('evidence_pass',[r for r in rows if r['kind']==k]) for k in ('answerable','unanswerable','ambiguous')},
              'evidence_total':ratio('evidence_pass',rows), 'cases':rows}
    if generator is not None:
        report['generated_answer_heuristic'] = ratio('answer_pass_heuristic',rows)
    return report

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--model',default=None,help='Optional GGUF. Without model, report evidence-level evaluation only')
    parser.add_argument('--gpu-layers',type=int,default=0)
    parser.add_argument('--context-size',type=int,default=2048)
    parser.add_argument('--data',default=str(ROOT/'data/official_snapshot.json'))
    parser.add_argument('--cases',default=str(ROOT/'data/eval_answer_cases.json'))
    parser.add_argument('--out',default=str(ROOT/'results/answer_quality.json'))
    args=parser.parse_args()
    cases=json.loads(Path(args.cases).read_text(encoding='utf-8'))
    retriever=Retriever(load_evidence(args.data))
    generator=GGUFGenerator(args.model,args.context_size,args.gpu_layers) if args.model else None
    report=evaluate(cases,retriever,generator)
    dest=Path(args.out);dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('Evaluation level:', 'generated + evidence' if generator else 'evidence only')
    print('Evidence:',report['evidence_total'])
    for name,summary in report['by_kind'].items(): print(name,summary)
    if generator:print('Generated heuristic:',report['generated_answer_heuristic'])
    print('Failures:',[r['id'] for r in report['cases'] if not r['evidence_pass'] or (generator and not r['answer_pass_heuristic'])])
    print('Report:',dest)
if __name__=='__main__':main()
