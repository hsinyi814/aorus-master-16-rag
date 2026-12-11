"""CLI for real (never fabricated) local inference metrics."""
import argparse
import json
from pathlib import Path
from aorus_rag.benchmark import run_benchmark, write_markdown


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--data", default="data/official_snapshot.json")
    p.add_argument("--questions", default="data/benchmark_questions.json")
    p.add_argument("--gpu-layers", type=int, default=0)
    p.add_argument("--context-size", type=int, default=2048)
    p.add_argument("--top-k", type=int, default=4)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--out", default="results/inference_benchmark.json")
    p.add_argument("--markdown", default="results/inference_benchmark.md")
    args = p.parse_args()
    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    if not isinstance(questions, list) or not questions or not all(isinstance(q, str) for q in questions):
        p.error("--questions must point to a nonempty JSON list of question strings")
    if args.repeat < 1 or args.warmup < 0:
        p.error("--repeat must be >= 1 and --warmup >= 0")
    result = run_benchmark(args.model, args.data, questions, args.gpu_layers,
                           args.context_size, args.warmup, args.repeat, args.top_k)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown(result, Path(args.markdown))
    print(f"Wrote {out} and {args.markdown}")
    for sample in result["samples"]:
        print(f"{sample['question']} | TTFT={sample['ttft_ms']} ms | visible TPS≈{sample['visible_tps_estimate']}")

if __name__ == "__main__":
    main()
