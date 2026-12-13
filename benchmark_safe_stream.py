"""First-user-visible-text benchmark: raw vs clause-guarded vs fully buffered output.

Modes:
- baseline: raw llama.cpp stream, no output moderation (UNSAFE diagnostic comparator).
- moderated: production path, ``ModeratedRAG.stream()``; each clause is reviewed before release.
- buffered: previous design, the entire answer is reviewed before the first byte.
Results measure wall-clock time to first nonempty visible text chunk.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

from aorus_rag.data import load_evidence
from aorus_rag.generation import GGUFGenerator, missing_evidence
from aorus_rag.moderation import Moderation
from aorus_rag.pipeline import ModeratedRAG
from aorus_rag.retrieval import Retriever
from aorus_rag.spec_answer import direct_answer


def measure_visible_stream(stream_factory, clock=time.perf_counter):
    """Measure to first actually yielded nonempty text, and full iterator exhaustion."""
    start = clock()
    first_ms = None
    chunks = []
    for chunk in stream_factory():
        if not chunk:
            continue
        if first_ms is None:
            first_ms = (clock() - start) * 1000
        chunks.append(chunk)
    total_ms = (clock() - start) * 1000
    return {
        'visible_first_chunk_ms': round(first_ms, 3) if first_ms is not None else None,
        'total_ms': round(total_ms, 3),
        'answer': ''.join(chunks),
    }


# Preserve the previous function name for standalone users.
first_chunk_latency = measure_visible_stream


def validate_generation_case(question, finder, moderator, top_k=4):
    """Prevent misleading sub-millisecond TTFT from a direct/prechecked answer."""
    inp = moderator.input(question)
    if not inp.allowed:
        raise ValueError('Benchmark question is blocked at input moderation')
    hits = finder.search(question, top_k=top_k)
    safe, dropped = moderator.filter_hits(question, hits)
    if not safe or missing_evidence(question, safe) or direct_answer(question, safe) is not None:
        raise ValueError('Benchmark requires an LLM-generated question, not a precheck/direct answer')
    return safe, dropped


def summarize(samples, modes=('baseline', 'moderated', 'buffered')):
    """Report successful safe-answer TTFT separately from refusal outcomes."""
    out = {}
    for mode in modes:
        mode_samples = [s for s in samples if s['mode'] == mode]
        rows = [s['visible_first_chunk_ms'] for s in mode_samples
                if s.get('success', True) and s['visible_first_chunk_ms'] is not None]
        stats = {
            'n': len(rows),
            'attempts': len(mode_samples),
            'refusals': sum(s.get('success', True) is False for s in mode_samples),
            'success_rate': round(len(rows)/len(mode_samples), 4) if mode_samples else None,
            'mean_visible_first_chunk_ms': round(statistics.mean(rows), 3) if rows else None,
            'median_visible_first_chunk_ms': round(statistics.median(rows), 3) if rows else None,
            'min_visible_first_chunk_ms': round(min(rows), 3) if rows else None,
            'max_visible_first_chunk_ms': round(max(rows), 3) if rows else None,
        }
        out[mode] = stats
    b = out['baseline']['mean_visible_first_chunk_ms']
    m = out['moderated']['mean_visible_first_chunk_ms']
    # This is a descriptive difference, not paired pure moderation overhead.
    out['visible_first_chunk_overhead_mean_ms'] = round(m - b, 3) if b is not None and m is not None else None
    out['moderated_refusal_rate'] = round(1 - out['moderated']['success_rate'], 4) if out['moderated']['success_rate'] is not None else None
    out['status'] = ('has_successful_safe_answers' if m is not None else 'no_successful_safe_answers')
    return out


MODES = ('baseline', 'moderated', 'buffered')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--data', default='data/official_snapshot.json')
    parser.add_argument('--gpu-layers', type=int, default=99)
    parser.add_argument('--context-size', type=int, default=2048)
    parser.add_argument('--top-k', type=int, default=4)
    parser.add_argument('--repeat', type=int, default=3)
    parser.add_argument('--warmup', type=int, default=1)
    parser.add_argument('--question', default='AM6H 的螢幕有哪些特色？')
    parser.add_argument('--out', default='results/visible_stream_benchmark.json')
    args = parser.parse_args()
    if args.repeat < 1 or args.warmup < 0:
        parser.error('--repeat must be >=1 and --warmup must be >=0')
    finder = Retriever(load_evidence(args.data))
    moderator = Moderation()
    hits, dropped = validate_generation_case(args.question, finder, moderator, args.top_k)
    llm = GGUFGenerator(args.model, args.context_size, args.gpu_layers)
    guarded = ModeratedRAG(finder, llm, moderator, audit_path=None)
    # Compare unsafe raw generation against the *same* guarded answer path as CLI.
    # Side-channel outcome metadata prevents refusal fallbacks being reported as
    # successful answer TTFT. No plain-text answer is saved in the JSON.
    def run_mode(mode):
        meta = {}
        if mode == 'baseline':
            factory = lambda: llm.stream(args.question, hits)
        else:
            stream = guarded.stream if mode == 'moderated' else guarded.stream_buffered
            def guarded_stream():
                yield from stream(args.question, top_k=args.top_k)
                result = guarded.last_result
                meta.update(action=result.action, reason=result.reason,
                            answer_source=result.answer_source,
                            citation_repair_status=result.citation_repair_status)
                if result.numeric_diagnostics is not None:
                    meta['numeric_diagnostics'] = result.numeric_diagnostics
            factory = guarded_stream
        run = measure_visible_stream(factory)
        if not run['answer']:
            raise RuntimeError(f'Empty output: {mode}')
        meta['success'] = not (mode != 'baseline' and
            (meta.get('action') != 'ALLOW' or meta.get('answer_source') in ('output_fallback', 'llm_stream_truncated')))
        # A fallback is visible text, but NEVER a successful safe-answer TTFT.
        # Store its refusal reason and latency under a different field.
        if not meta['success']:
            meta['refusal_visible_first_chunk_ms'] = run['visible_first_chunk_ms']
        
        return run, meta

    # Warmups excluded; alternate order to reduce drift bias.
    for i in range(args.warmup):
        for mode in MODES[i % 3:] + MODES[:i % 3]:
            run_mode(mode)

    samples = []
    for i in range(args.repeat):
        for mode in MODES[i % 3:] + MODES[:i % 3]:   # rotate order to reduce drift bias
            run, meta = run_mode(mode)
            samples.append({
                'repeat': i,
                'mode': mode,
                'visible_first_chunk_ms': run['visible_first_chunk_ms'] if meta['success'] else None,
                'total_ms': run['total_ms'],
                'visible_chars': len(run['answer']),
                'answer_sha256_prefix': hashlib.sha256(run['answer'].encode('utf-8')).hexdigest()[:16],
                **meta,
            })
    report = {
        'methodology': {
            'visible_ttft': 'Monotonic wall-clock from starting iterator consumption to first nonempty user-visible text chunk.',
            'baseline': 'Raw, unmoderated llama.cpp streaming on same retrieved hits; unsafe diagnostic comparator only.',
            'moderated': 'Clause-level guarded streaming: each clause passes Output Moderation before release. Refusals/truncations are recorded separately and excluded from successful safe-answer TTFT.',
            'buffered': 'Previous design: the entire answer is reviewed before the first yield.',
            'comparison_limitations': 'Different output lengths and generation paths; success-only averages may reflect unequal sample populations when moderated refusals occur. Report refusal rate. Baseline bypasses moderation and is unsafe; this is not engine-reported TTFT.',
            'warmup_runs_excluded': args.warmup,
            'privacy': 'Question is in config; answers are not stored, only character count and truncated SHA256. Avoid putting private prompts in --question.',
        },
        'environment': {
            'model_filename': Path(args.model).name,
            'data_filename': Path(args.data).name,
            'requested_gpu_layers': args.gpu_layers,
            'context_size': args.context_size,
            'top_k': args.top_k,
            'repeat': args.repeat,
            'warmup': args.warmup,
            'question': args.question,
            'evidence_ids': [h.doc.eid for h in hits],
            'source_filter_dropped_ids': dropped,
        },
        'aggregate': summarize(samples),
        'samples': samples,
    }
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report['aggregate'], ensure_ascii=False, indent=2))
    print('Saved:', path)


if __name__ == '__main__':
    main()
