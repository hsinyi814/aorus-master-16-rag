# AORUS MASTER 16 AM6H — Local RAG & Moderation Assistant

**Independent take-home demonstration; not an official GIGABYTE product.** Evidence-first local Python assistant using a reviewed official-spec snapshot, Qwen3-1.7B Q4_K_M (GGUF + llama.cpp), SKU-aware retrieval, citations and staged input/retrieval/output moderation. No LangChain/LlamaIndex, cloud model API, or bundled model weights.

## Final CUDA run (user-measured, December 11, 2026)

| Measurement | Result | Interpretation |
| --- | --- | --- |
| Moderated GPU development-answer lexical heuristic | **27/27** | Not blind, not human semantic review |
| Evidence/precheck cases | **27/27** | Not generated accuracy |
| Moderated screen-question successes | **10/10** | Only this prompt, not general reliability |
| Unsafe raw-stream first visible text | **40.72 ms mean** | Diagnostic comparator, not safe release |
| Buffered moderated first visible text | **1,531.99 ms mean** | Entire output checked before first release |
| Same-path direct-spec moderation overhead | **+1.135 ms mean** (6 pairs) | Excludes LLM generation |
| Whole-GPU memory max observed | **1,820 MiB** | Sampled on 6GB RTX3060; not 4GB hardware proof |

See [the final CUDA report](docs/final_cuda_report.md) for methodology, restrictions and reproduction. The program **does not implement real-time safe token streaming**: it buffers before output review. Numeric claims unsupported by official evidence are rejected, not silently cited.

## Setup and demonstration

On Windows, install `uv`, Python 3.12, a compatible NVIDIA driver and CUDA 12.4 runtime. From project root, with `models/Qwen3-1.7B-Q4_K_M.gguf` obtained separately:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\scripts\setup_cuda_windows.ps1
.\.venv\Scripts\python.exe -m pytest -q
.\scripts\run_cuda_windows.ps1 -Question "AM6H 的螢幕有哪些特色？"
.\scripts\eval_answers_cuda_windows.ps1
.\scripts\benchmark_safe_stream_cuda_windows.ps1 -Repeat 10 -Warmup 1
.\scripts\benchmark_moderation_cuda_windows.ps1 -Repeat 3
```

Confirm `llama_supports_gpu_offload()` prints **True** and check the llama.cpp model-load logs for the **actual offloaded layers**. The driver-supported CUDA version reported by `nvidia-smi` is not the Toolkit runtime version. `uv sync` may reinstall a CPU-only wheel: rerun GPU capability checks after environment changes. See [reproduction instructions](docs/reproduction.md).

## Data provenance and scope

The curated, human-reviewed 16-record snapshot is stored at `data/official_snapshot.json`, sourced from the [official AM6H specification page](https://www.gigabyte.com/tw/Laptop/AORUS-MASTER-16-AM6H/sp). It is **not** a complete live synced site; model and region variants may change. The official Nuxt ingestion flow requires review before promotion. Citations use `SPEC-001` to `SPEC-016`; SKU GPU claims are isolated to BZH, BYH and BXH.

## Release hygiene

Model weights, `.venv`, results, audit traces, browser HTML, secrets and private questions are excluded by `.gitignore` and should **not** be committed. Run `python scripts/check_submission.py`, then verify `git status --short` and `git ls-files` after staging. This scanner is heuristic; manually inspect every file, including development history and fixtures. Full release checklist: [docs/submission_checklist.md](docs/submission_checklist.md).

## Key source files

- `src/aorus_rag/`: routing, retrieval, generation, moderation, citation verification.
- `data/`: reviewed snapshot and synthetic evaluation data.
- `tests/`, `eval_answer.py`, `eval_moderation.py`: regression and evaluation scripts.
- `benchmark_safe_stream.py`, `benchmark_moderation.py`: user-visible delay and policy timing.
- `docs/final_cuda_report.md`: current measurements and explicit limitations.
- `docs/milestone*.md`: versioned engineering history, **not** current measurement claims.

