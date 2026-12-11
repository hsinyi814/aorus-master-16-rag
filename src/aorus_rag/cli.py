"""CLI with independently testable retrieval-only and llama.cpp streaming modes."""
from __future__ import annotations
import argparse
from pathlib import Path
from .data import load_evidence
from .retrieval import Retriever
from .generation import GGUFGenerator, missing_evidence, refusal, render_context
from .spec_answer import direct_answer
from .pipeline import ModeratedRAG

DEFAULT_DATA = Path(__file__).resolve().parents[2] / "data" / "official_snapshot.json"


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=str(DEFAULT_DATA))
    p.add_argument("--model", help="Path to local GGUF model (required for generative mode)")
    p.add_argument("--gpu-layers", type=int, default=0, help="0=CPU only; tune with real VRAM tests")
    p.add_argument("--context-size", type=int, default=2048)
    p.add_argument("--top-k", type=int, default=4)
    p.add_argument("--retrieve-only", action="store_true", help="Print evidence without a model")
    p.add_argument("--question", help="Single question; otherwise interactive shell")
    p.add_argument("--moderation", choices=["on","off"], default="on", help="Compare new policy pipeline against old RAG baseline")
    p.add_argument("--audit-path", default="results/audit.jsonl")
    args = p.parse_args(argv)
    if not args.retrieve_only and not args.model:
        p.error("--model is mandatory in generation mode; --retrieve-only is for debugging")
    retriever = Retriever(load_evidence(args.data))
    generator = None if args.retrieve_only else GGUFGenerator(args.model, args.context_size, args.gpu_layers)
    pipeline = ModeratedRAG(retriever, generator, audit_path=args.audit_path) if args.moderation == "on" and not args.retrieve_only else None

    def answer(query: str):
        hits = retriever.search(query, top_k=args.top_k)
        if args.retrieve_only:
            print(render_context(hits) if hits else "NO_EVIDENCE")
        elif pipeline is not None:
            for text in pipeline.stream(query, top_k=args.top_k):
                print(text,end="",flush=True)
            print()
        elif missing_evidence(query, hits):
            print(refusal(query))
        elif (direct := direct_answer(query, hits)) is not None:
            print(direct)
        else:
            for token in generator.stream(query, hits):
                print(token, end="", flush=True)
            print()

    if args.question:
        answer(args.question)
        return
    print("Local AORUS assistant. Enter 'exit' to quit.")
    while True:
        try:
            q = input("You > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in {"exit", "quit"}:
            break
        if q:
            answer(q)

if __name__ == "__main__":
    main()
