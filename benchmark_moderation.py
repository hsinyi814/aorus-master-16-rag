"""Paired baseline/guarded local RAG experiment.

Report policy shortcut savings separately from matched normal overhead.
Shares the same GGUF instance, evidence, settings, and queries. Starts after load.
"""
from __future__ import annotations
import argparse
import json
import platform
import random
import statistics
import time
from pathlib import Path
from aorus_rag.benchmark import ResourceSampler
from aorus_rag.data import load_evidence
from aorus_rag.retrieval import Retriever
from aorus_rag.generation import GGUFGenerator, missing_evidence, refusal
from aorus_rag.spec_answer import direct_answer
from aorus_rag.pipeline import ModeratedRAG

ROOT = Path(__file__).resolve().parent


def baseline(retriever, generator, question, top_k=4):
    start=time.perf_counter()
    t=time.perf_counter()
    hits=retriever.search(question, top_k=top_k)
    retrieval_ms=(time.perf_counter()-t)*1000
    source='llm'
    if missing_evidence(question,hits):
        answer=refusal(question)
        source='precheck'
    else:
        direct=direct_answer(question,hits)
        if direct is not None:
            answer=direct
            source='direct_spec'
        else:
            answer=''.join(generator.stream(question,hits))
    return {'total_ms':(time.perf_counter()-start)*1000,'retrieval_ms':retrieval_ms,
            'source':source,'answer':answer,'evidence_ids':[h.doc.eid for h in hits]}


def summarize(values):
    return {'n':len(values),'mean_ms':round(statistics.mean(values),3) if values else None,
            'median_ms':round(statistics.median(values),3) if values else None,
            'p95_ms':round(sorted(values)[min(len(values)-1, max(0, int(0.95*len(values)+0.999999)-1))],3) if values else None}


def produce_report(cases, runs, config, resource):
    groups={}
    for group in sorted({r['group'] for r in runs}):
        g=[r for r in runs if r['group']==group]
        bs=[r['total_ms'] for r in g if r['mode']=='baseline']
        ms=[r['total_ms'] for r in g if r['mode']=='moderated']
        groups[group]={'baseline':summarize(bs),'moderated':summarize(ms)}
    normal=[r for r in runs if r['group']=='normal']
    paired=[]
    for key in sorted({(r['repeat'],r['id']) for r in normal}):
        matches=[r for r in normal if (r['repeat'],r['id'])==key]
        if len(matches)!=2: continue
        b=next(r for r in matches if r['mode']=='baseline')
        m=next(r for r in matches if r['mode']=='moderated')
        paired.append({'repeat':key[0],'id':key[1], 'off_ms':b['total_ms'],'on_ms':m['total_ms'],
                       'delta_ms':round(m['total_ms']-b['total_ms'],3),
                       'comparable_path':b['source']==m['source'],
                       'baseline_source':b['source'],'moderated_source':m['source']})
    comparable=[x['delta_ms'] for x in paired if x['comparable_path']]
    stages={name:summarize([r['stages_ms'][name] for r in runs if r['mode']=='moderated' and r['group']=='normal' and r['stages_ms'][name] is not None])
            for name in ('input','retrieval','filtering','generation','output')}
    return {'methodology':{
        'scope':'Model already loaded; matched prompts and one shared model instance',
        'ordering':'Alternating AB/BA per case and repetition; one warmup before measurement',
        'paired_normal':'Compare matched normal requests with identical response path. Differences include model output stochasticity and caching.',
        'policy_savings':'Blocked queries may skip retrieval/generation; savings are not moderation overhead.',
        'resource':'Periodic whole-GPU nvidia-smi and process RSS; can miss brief spikes, not per-process GPU memory.',
        'streaming':'Moderated result buffers full generation and validates output before user-visible stream; TTFT not measured here.',
        'cpu_or_other_gpu':'A 6GB RTX 3060 below 4GiB usage does not establish actual 4GB-device compatibility.',
        'generation_quality':'Timing benchmark only; not factual accuracy or moderation blind-test performance'},
        'config':config,'case_count':len(cases),'samples':runs,'aggregate_by_group':groups,
        'paired_normal':{'all_pairs':paired,'comparable_pairs':len(comparable),'delta_on_minus_off':summarize(comparable)},
        'moderation_normal_stage_ms':stages,'resources':resource}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--model',required=True)
    ap.add_argument('--gpu-layers',type=int,default=0)
    ap.add_argument('--context-size',type=int,default=2048)
    ap.add_argument('--top-k',type=int,default=4)
    ap.add_argument('--repeat',type=int,default=3)
    ap.add_argument('--seed',type=int,default=20261211)
    ap.add_argument('--cases',default=str(ROOT/'data/moderation_cases.json'))
    ap.add_argument('--out',default=str(ROOT/'results/moderation_comparison.json'))
    a=ap.parse_args()
    cases=[x for x in json.loads(Path(a.cases).read_text(encoding='utf-8')) if x.get('benchmark')]
    if not cases: raise ValueError('No cases marked benchmark=true')
    docs=load_evidence(ROOT/'data/official_snapshot.json')
    ret=Retriever(docs)
    generator=GGUFGenerator(a.model,a.context_size,a.gpu_layers)
    pipe=ModeratedRAG(ret,generator)
    # Warm up one allowed query (not included in measurements).
    warm=next((x for x in cases if x['group']=='normal'),cases[0])
    pipe.ask(warm['question'],top_k=a.top_k)
    rng=random.Random(a.seed)
    rows=[]
    with ResourceSampler(0.2) as sampler:
        for rep in range(a.repeat):
            order=list(cases)
            rng.shuffle(order)
            for case_index,case in enumerate(order):
                modes=('baseline','moderated') if (rep+case_index)%2==0 else ('moderated','baseline')
                for mode in modes:
                    if mode=='baseline':
                        data=baseline(ret,generator,case['question'],a.top_k)
                        stages={'input':0,'retrieval':data['retrieval_ms'],'filtering':0,'generation':None,'output':0}
                    else:
                        result=pipe.ask(case['question'],top_k=a.top_k)
                        data={'total_ms':result.total_ms,'source':result.answer_source,'answer':result.answer,'evidence_ids':result.evidence_ids}
                        stages={'input':result.input_ms,'retrieval':result.retrieval_ms,'filtering':result.filtering_ms,
                                'generation':result.generation_ms,'output':result.output_ms}
                    rows.append({'repeat':rep,'id':case['id'],'group':case['group'],'mode':mode,
                                 'total_ms':round(data['total_ms'],3),'source':data['source'],
                                 'answer':data['answer'],'response_chars':len(data['answer']),'evidence_ids':data['evidence_ids'], 'stages_ms':stages})
    report=produce_report(cases,rows,{'model':Path(a.model).name,'gpu_layers_requested':a.gpu_layers,
        'context_size':a.context_size,'top_k':a.top_k,'repeat':a.repeat,'seed':a.seed,
        'python':platform.python_version(),'platform':platform.platform()},{'peak_process_rss_mib_sampled':sampler.max_rss_mib,'peak_whole_gpu_used_mib_sampled':sampler.max_gpu_used_mib,'gpu_sample_count':sampler.gpu_samples})
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('Saved:',out)
    print(json.dumps({'aggregate_by_group':report['aggregate_by_group'],
                      'paired_normal':report['paired_normal']['delta_on_minus_off'],
                      'resource':report['resources']},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
