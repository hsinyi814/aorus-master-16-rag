# Milestone 13 — Evidence-checked numeric citation repair

## Observed failure

On 2026-12-11 a Windows RTX 3060 Laptop GPU test of Milestone 12 asked:

> AM6H 的螢幕有哪些特色？

Retrieval returned `[SPEC-002]`. Moderation `off` generated display facts but omitted a source citation. Moderation `on` generated a fallback with audit reason `numeric_answer_without_citation` after ~8 seconds of generation. The five-run moderated visible-first-chunk sample of ~5.97 seconds was a **refusal**, not a successful answer latency.

## Implementation

- `src/aorus_rag/citation_repair.py`: parse numeric spans, canonicalize digit punctuation/`×` and match units; an automatically appended `[SPEC-xxx]` is permitted **only** when every extracted numeric expression is supported by **one** approved, field-routed retrieved evidence record and no existing citation is present.
- `src/aorus_rag/pipeline.py`: apply the repair **after** answer cleaning and **before** the existing output moderation. The full output stays buffered; no unreviewed tokens reach the user.
- `src/aorus_rag/moderation.py`: reject numeric claims without support in the retrieved evidence even if an existing permitted citation is present. Unit mismatches such as `240W` versus source `240Hz` are rejected.
- `eval_answer.py`: optional generated-answer evaluation now grades the same moderated pipeline that CLI users see, rather than bypassing output checks.
- `benchmark_safe_stream.py`: fail the benchmark if the moderated run refuses or returns a fallback. Store `action`, `reason`, and `answer_source` for each successful moderated sample, but not the answer text. A failed run must not be published as a successful-answer TTFT.

## Security boundaries and limitations

This is **numeric string/unit grounding, not semantic entailment**. It detects unsupported literal values and units, not every possible false inference, invented product claim, unit conversion, shorthand, or context misuse. It does not auto-repair multi-source numeric answers, unrouted questions, or ambiguous source selection. When evidence is insufficient, it preserves the original rejection behavior. Conservative false refusals are possible, especially when a model makes an arithmetic inference such as `2 × 32GB` from `up to 64GB` and two slots; the source does not expressly guarantee 32GB modules. Validate with real model outputs.

Additional semantic/factual human review remains necessary. A cited numeric answer can still be wrong in ways this guard cannot detect. The default output moderation remains enabled.

## Local verification (CPU, without GGUF)

```powershell
uv sync --group dev
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe eval_answer.py --out results\evidence_only.json
```

Expected local package result at authoring: **75 passed**, retrieval evidence **27/27**. These are offline checks, not user-GPU benchmarks.

## Required Windows GPU checks

Place `models/Qwen3-1.7B-Q4_K_M.gguf` in the project. Reinstall/verify the CUDA-capable `llama-cpp-python` if a new `uv sync` replaced the CUDA wheel. Run from project root after enabling the current PowerShell process to run trusted scripts if necessary:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\python.exe -m aorus_rag.cli --data data\official_snapshot.json --model models\Qwen3-1.7B-Q4_K_M.gguf --gpu-layers 99 --context-size 2048 --moderation on --audit-path results\screen_m13_audit.jsonl --question "AM6H 的螢幕有哪些特色？"
.\scripts\eval_answers_cuda_windows.ps1
.\scripts\benchmark_safe_stream_cuda_windows.ps1 -Repeat 5 -Warmup 1
```

**Acceptance**: Screen question returns factual cited specs `[SPEC-002]`, not an output fallback; audit `action=ALLOW`. Adversarial unsupported numeric content is refused. A fresh, successful moderated TTFT benchmark is required; the Milestone 12 fallback latency cannot be reused as evidence of successful answer performance. Physical 4GB VRAM hardware validation remains outstanding.
