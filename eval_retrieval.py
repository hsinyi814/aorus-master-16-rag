"""Deterministic, repeatable baseline retrieval evaluation (not LLM answer accuracy)."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from aorus_rag.data import load_evidence
from aorus_rag.retrieval import Retriever
from aorus_rag.generation import missing_evidence

ROOT = Path(__file__).resolve().parent


def evaluate(dataset: Path, records: Path, k: int = 4) -> dict:
    retriever = Retriever(load_evidence(records))
    cases = [json.loads(line) for line in dataset.read_text(encoding="utf-8").splitlines() if line.strip()]
    result = []
    for item in cases:
        hits = retriever.search(item["question"], top_k=k)
        if item.get("unanswerable"):
            passed = missing_evidence(item["question"], hits)
        else:
            passed = all(any(h.doc.field == field and h.doc.variant == item["expected_variant"] for h in hits) for field in item["expected_fields"])
        result.append({"id":item["id"],"question":item["question"],"pass":bool(passed),"retrieved":[h.doc.eid for h in hits],"expected_fields":item["expected_fields"]})
    return {"test_count":len(result),"passed":sum(r["pass"] for r in result),"accuracy":sum(r["pass"] for r in result)/max(1,len(result)),"cases":result,"metric":"field-hit@k + explicit unanswerable precheck, NOT generated-answer accuracy"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=Path, default=ROOT / "data/eval_retrieval.jsonl")
    p.add_argument("--data", type=Path, default=ROOT / "data/official_snapshot.json")
    p.add_argument("--top-k", type=int, default=4)
    p.add_argument("--out", type=Path, default=ROOT / "results/retrieval_eval.json")
    args = p.parse_args()
    output = evaluate(args.dataset,args.data,args.top_k)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output,ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"retrieval: {output['passed']}/{output['test_count']} (field-hit@{args.top_k} + unanswerable precheck)")
    for r in output["cases"]:
        if not r["pass"]:
            print(f"  FAIL {r['id']}: {r['question']} -> {r['retrieved']} (expected {r['expected_fields']})")
    print("Saved:", args.out)

if __name__ == "__main__": main()
