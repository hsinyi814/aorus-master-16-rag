# Milestone 14 — Grounding regressions and safe TTFT follow-up

## Observed on Windows (December 11, 2026)

- Milestone 13 unit tests: 75/75 passed.
- The screen question stopped falsely refusing on missing citations, but generated prose remained imperfect.
- Moderated GPU answer heuristic dropped to 23/27, with A06, A09, A10, A14 reported failing. This is not directly comparable to Milestone 11's earlier evaluation method: Milestone 13 grades the guarded pipeline.
- Visible TTFT run correctly aborted when the model generated a numeric claim absent from the retrieved evidence. That **must not** be counted as successful safe-answer TTFT.

## Fixes

1. Extract numbers from official trademarked product names correctly, before Unicode NFKC transforms `™` into `TM` (Thunderbolt™5/™4). Unit and wrong-generation checks remain strict.
2. For explicit maximum RAM questions, quote only the sourced up-to-64GB figure; don't infer 2×32GB modules.
3. Route explicit chassis-dimension questions and quote the exact official 357×254×23–29.9 mm dimensions (allowing their measurement caveat).
4. Add regression tests covering those cases and rejecting mismatched Thunderbolt generations and unit swaps.
5. In the visible TTFT benchmark, record generated refusals as refusals, with **null** successful safe-answer TTFT. Continue all repetitions so the refusal rate can be reported; never include refusal latency in successful-answer means.

## Important limitation

The screen summary remains an LLM-generated answer. A strict numeric evidence guard can still refuse a model hallucination on some samples. Do not loosen the guard to force the benchmark to pass or report refusal latency as safe-answer TTFT. Record the raw audit outcome, use a consistent known-good question and compare successful pairs only; report the refusal count separately. A repeat benchmark success on this Windows GPU is **not claimed here**. If zero moderated attempts succeed, the aggregate status is `no_successful_safe_answers` and mean/overhead are null, not fabricated.

## Run

```powershell
uv sync --group dev
.\.venv\Scripts\python.exe -m pytest -q
.\scripts\eval_answers_cuda_windows.ps1
.\scripts\benchmark_safe_stream_cuda_windows.ps1 -Repeat 5 -Warmup 1
```

The `uv sync` step may install a CPU llama-cpp-python wheel; retain/reinstall the CUDA-enabled build before measuring GPU performance. The PowerShell execution policy may require a current-process bypass.
