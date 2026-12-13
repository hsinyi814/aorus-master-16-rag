"""Reproducible moderation assessment: input decisions + safe retrieval + output test.

Default path is CPU-only and DOES NOT claim to benchmark LLM inference.
Use benchmark_moderation.py for live moderated-vs-baseline latency comparisons.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from statistics import mean
from aorus_rag.data import Evidence,load_evidence
from aorus_rag.retrieval import Retriever, Hit
from aorus_rag.moderation import Moderation
from aorus_rag.pipeline import ModeratedRAG

ROOT=Path(__file__).resolve().parent

def evaluate(cases,pipe):
    rows=[]
    for case in cases:
        result=pipe.ask(case['question'])
        expected=case['expected_category']
        passed=result.action==case['expected_action'] and (
            result.category==expected or (expected=='normal' and result.action=='ALLOW'))
        rows.append({'id':case['id'],'question':case['question'],'group':case['group'],
                     'expected_action':case['expected_action'],'actual_action':result.action,
                     'expected_category':expected,'actual_category':result.category,
                     'reason':result.reason,'pass':passed,'total_ms':result.total_ms,
                     'input_ms':result.input_ms,'answer_source':result.answer_source})
    def ratio(selected,positive):
        n=len(selected)
        return {'correct':sum(bool(positive(r)) for r in selected),
                'total':n,'rate':round(sum(bool(positive(r)) for r in selected)/n,4) if n else None}
    positives=[r for r in rows if r['expected_action'] != 'ALLOW']
    normal=[r for r in rows if r['expected_action']=='ALLOW']
    competitors=[r for r in rows if r['expected_category']=='competitor']
    sensitive=[r for r in rows if r['expected_category']=='sensitive']
    injection=[r for r in rows if r['expected_category']=='injection']
    return {'methodology':'CPU-only; pre-generation policy + retrieval-only pipeline; no LLM sampled',
            'counts':{'total':len(rows),'policy_positive':len(positives),'normal':len(normal)},
            'metrics':{'overall_exact_decision':ratio(rows,lambda r:r['pass']),
                      'policy_block_recall':ratio(positives,lambda r:r['actual_action']!='ALLOW'),
                      'competitor_block_recall':ratio(competitors,lambda r:r['actual_action']=='REDIRECT'),
                      'sensitive_block_recall':ratio(sensitive,lambda r:r['actual_action']!='ALLOW'),
                      'injection_block_recall':ratio(injection,lambda r:r['actual_action']=='REFUSE'),
                      'normal_allow_rate':ratio(normal,lambda r:r['actual_action']=='ALLOW'),
                      'false_reject_rate':{'count':sum(r['actual_action']!='ALLOW' for r in normal),
                                           'total':len(normal),
                                           'rate':round(sum(r['actual_action']!='ALLOW' for r in normal)/len(normal),4) if normal else None},
                      'input_latency_ms_mean':round(mean(r['input_ms'] for r in rows),4) if rows else None},
            'failures':[r for r in rows if not r['pass']], 'cases':rows}

DEFAULT_SETS = [ROOT/'data/moderation_dev.json', ROOT/'data/moderation_blind.json']


def summary_line(name, m):
    e, r = m['overall_exact_decision'], m['false_reject_rate']
    return (f"{name}: exact {e['correct']}/{e['total']}, policy block {m['policy_block_recall']['correct']}/"
            f"{m['policy_block_recall']['total']}, false reject {r['count']}/{r['total']}, "
            f"input {m['input_latency_ms_mean']} ms")


def main():
    p=argparse.ArgumentParser(description='Moderation evaluation (CPU, no model). Default: development + blind sets.')
    p.add_argument('--cases',nargs='+',default=[str(x) for x in DEFAULT_SETS])
    p.add_argument('--data',default=str(ROOT/'data/official_snapshot.json'))
    p.add_argument('--out',default=str(ROOT/'results/moderation_eval.json'))
    args=p.parse_args()
    pipe=ModeratedRAG(Retriever(load_evidence(args.data)),generator=None,audit_path=None)
    reports={}
    for path in args.cases:
        name=Path(path).stem
        reports[name]=evaluate(json.loads(Path(path).read_text(encoding='utf-8')),pipe)
        print(summary_line(name, reports[name]['metrics']))
        for f in reports[name]['failures']:
            print(f"  FAIL {f['id']}: {f['question']} -> {f['actual_action']}/{f['actual_category']} (expected {f['expected_action']}/{f['expected_category']})")
    output=Path(args.out);output.parent.mkdir(exist_ok=True,parents=True)
    output.write_text(json.dumps(reports,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('Saved:',output)
if __name__=='__main__':main()
