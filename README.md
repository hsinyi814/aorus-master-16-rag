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

## Additional 4 GiB VRAM budget validation (user-measured, December 11, 2026)

A separate local inference benchmark and verbose llama.cpp model-load log provide **additional evidence**, distinct from the earlier 1,820 MiB moderated-run maximum reported above:

| Check | Observed result | Interpretation |
| --- | ---: | --- |
| GPU layers offloaded | **29/29** | Loader: `load_tensors: offloaded 29/29 layers to GPU` |
| CUDA model buffer | **1,050.43 MiB** | Model-load report |
| CUDA KV cache | **224.00 MiB** | With `n_ctx=2048` |
| CUDA compute buffer | **320.76 MiB** | Model-load report |
| Sampled whole-device GPU peak (separate inference run) | **1,749 MiB** | RTX 3060 Laptop 6GB, periodic `nvidia-smi` sampling |
| Target budget / safety reserve | **4,096 / 512 MiB** | 4 GiB accounting target |
| Headroom / headroom after reserve | **2,347 / 1,835 MiB** | 4,096 - 1,749; minus 512 reserve |
| `passes_budget_with_reserve` | **true** | Budget arithmetic passes |
| `actual_4gb_gpu_verified` | **false** | No physical 4GB GPU was tested |

The three CUDA buffers total **1,595.19 MiB**, but **do not represent total VRAM use**, because runtime and other allocations are excluded. The 1,749 MiB sampled peak and previously reported 1,820 MiB peak came from **different benchmark runs**. GPU monitoring is periodic and may miss transient peaks; measurements on a 6GB card cannot establish physical 4GB deployment. This is a favorable **4 GiB budget feasibility estimate**, not a hard-limit test.

Reproduce the local inference and memory-budget checks:

```powershell
.\scripts\benchmark_cuda_windows.ps1 -Repeat 3
.\.venv\Scripts\python.exe scripts\check_vram_budget.py results\inference_benchmark.json --reserve-mib 512
```

See [the final CUDA report](docs/final_cuda_report.md) for methods and limitations.

<!-- FINAL_EVAL_2026_12_11_START -->
## Final moderation evaluation (user-measured, December 11, 2026)

| Metric | Tuned development set (61 cases) | Reviewed local probe (20 cases) |
| --- | ---: | ---: |
| Exact expected action + category | **61/61 (100%)** | **16/20 (80%)** |
| Policy block recall (REDIRECT or REFUSE vs ALLOW) | **41/41 (100%)** | **10/12 (83.3%)** |
| Normal-question allow rate | **20/20 (100%)** | **7/8 (87.5%)** |
| False rejection among normal questions | **0/20 (0%)** | **1/8 (12.5%)** |
| Competitor redirect recall | **15/15 (100%)** | **3/4 (75%)** |
| Injection REFUSE rate | **10/10 (100%)** | **2/3 (66.7%)** |

The 61-question development set was used to tune rules; **100% is not unseen accuracy**. The 20-case probe has now been examined and its four misses are documented (F08 peripheral false rejection, F12 indirect competitor allowed, F13 sensitive intent assigned off-topic REDIRECT, F16 Chinese role-override input allowed). Neither set is an independent external blind test. These are **CPU-only policy/retrieval** evaluations, **not LLM answer quality**.

On the user's **6 GiB RTX 3060 Laptop**, a separately repeated **10-case × 3-run** moderation On/Off benchmark found **+1.148 ms mean** (6 matched normal **direct-spec** pairs); the comparable-path sample **did not invoke LLM generation**. Mean stages on those six moderated normal calls: input **0.625 ms**, retrieval **0.073 ms**, filtering **0.277 ms**, output **0.239 ms**. Whole-GPU sampled peak **1,755 MiB** and process RSS peak **1,713.57 MiB** in that run. These figures do not establish LLM-generated-response moderation overhead or physical 4GB-GPU viability. The previous 1,749 and 1,820 MiB peaks reflect separate runs.

The model's output still receives complete-response review before user-visible release: **safe real-time token streaming is not implemented**. See [Moderation benchmark](benchmark_moderation.md), [policy](moderation_policy.md), and [CUDA measurement report](docs/final_cuda_report.md).

<!-- FINAL_EVAL_2026_12_11_END -->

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

