# AORUS MASTER 16 AM6H — Local RAG Assistant

A local assistant that answers questions about the GIGABYTE AORUS MASTER 16 AM6H in Traditional Chinese,
English or mixed language, with content moderation, competitor exclusion and prompt-injection defence.
It targets a 4 GiB VRAM laptop GPU, uses llama.cpp and `uv`, and is written in plain Python
(no LangChain / LlamaIndex). Not an official GIGABYTE product; model weights are not included.

## Quick start

| | Linux / Colab | Windows (CUDA 12.4) |
| --- | --- | --- |
| Environment | `bash scripts/run_linux.sh setup cuda` (or `setup cpu`) | `.\scripts\run_windows.ps1 setup` |
| Unit tests (no model) | `bash scripts/run_linux.sh test` | `.\scripts\run_windows.ps1 test` |
| Moderation + retrieval eval (no model) | `bash scripts/run_linux.sh eval` | `.\scripts\run_windows.ps1 eval` |
| Model | `bash scripts/run_linux.sh model` | download `Qwen3-1.7B-Q4_K_M.gguf` into `models/` |
| Ask | `bash scripts/run_linux.sh ask "AM6H 的螢幕有哪些特色？"` | `.\scripts\run_windows.ps1 ask -Question "..."` |
| Answer eval / benchmarks | `answers`, `bench`, `bench-stream`, `bench-mod` | same command names |
| Simulated 4 GiB card | `bash scripts/run_linux.sh cap4g` | — |

Colab: open `notebooks/colab_reproduce.ipynb` with a T4 runtime. `setup cuda` installs the prebuilt CUDA
wheel in about a minute and compiles only if that fails.

## Design

| Stage | Implementation |
| --- | --- |
| Data | Spec page: Nuxt JSON → 20 records (`ingest.py`, SKUs mapped by explicit titles). Feature page: 8 topic records (`features.py`), a secondary source filtered against the spec. |
| Chunking | `chunking.py`: footnote split, list-item split, 160-char windows with overlap; never across records (132 chunks). |
| Retrieval | `retrieval.py`: zh/en field routing + hashed char-ngram TF-IDF cosine index; chunk scores pooled to records; SKU records used only when the SKU is named. |
| Generation | `generation.py`: Qwen3-1.7B Q4_K_M via llama-cpp-python, evidence-only prompt with `[SPEC-xxx]` citations, prompt fitted to the 2,048-token context. |
| Moderation | Input (intent rules + entity roles + similarity) → retrieval filtering (source/SKU/injection) → generation guard → per-clause output review → audit log. See [moderation_policy.md](moderation_policy.md). |
| Streaming | Each clause is shown only after it passes output moderation. |

Details: [docs/architecture.md](docs/architecture.md).

## Model choice and the 4 GiB target

RTX 3060 Laptop 6 GiB, same pipeline, data and questions, `n_ctx=2048`, all layers on GPU, AC power.
Raw data: [docs/evidence/](docs/evidence/).

| Measure | **Qwen3-1.7B Q4_K_M (chosen)** | Qwen3-4B Q4_K_M |
| --- | ---: | ---: |
| Sampled whole-GPU peak | 1,751 MiB | 3,155 MiB |
| Headroom under 4,096 MiB after a 512 MiB reserve | 1,833 MiB | 429 MiB |
| Process RAM peak | 1,721 MiB | 2,707 MiB |
| TTFT (median, generated answers) | 56 ms | 114 ms |
| Generation speed | 140–147 tok/s | 53–78 tok/s |
| Answer evaluation (27 cases) | 27/27 | 26/27 |

Qwen3-1.7B leaves the most room under 4 GiB, is about twice as fast, and was as accurate on this task.
Q4_K_M keeps the weights at about 1.1 GB; answers are short and grounded in evidence, so the quantization
loss matters little. Moderation and retrieval run on the CPU and add no VRAM.
Colab T4 reproduces it: 1,745 MiB, 113–118 tok/s.
The numbers above come from a 6 GiB card. To check the 4 GiB limit itself, `cap4g` holds all VRAM except
`LEAVE_MIB` (default 4096), then runs every GPU evaluation (answers, benchmark, streaming, moderation
overhead) in what is left; any out-of-memory error fails the run. On a Colab T4:

| VRAM left for the system | Finished | Used by the system (peak) | Least free during the run | Answer eval |
| ---: | :---: | ---: | ---: | ---: |
| 4,096 MiB | yes | 1,756 MiB | 2,341 MiB | 27/27 |
| 3,584 MiB (a 4 GB card that also drives a display) | yes | 1,756 MiB | 1,829 MiB | — |

The peak matches the unconstrained runs (1,751 MiB local, 1,745 MiB on T4), so nothing spilled to system RAM.
With 4,096 MiB left, the generated-answer evaluation still passed 27/27, the same as without the cap.
This verifies memory only: speed on a physical 4 GB card will be lower than on the T4 or the RTX 3060.
Evidence: `docs/evidence/qwen3-1.7b_vram_cap_*.json`.

## Results

| Area | Result |
| --- | --- |
| Retrieval (18 cases, field hit@4 + unanswerable precheck) | 18/18 |
| Generated answers (27 cases: 19 answerable, 4 unanswerable, 4 ambiguous SKU) | 27/27 (lexical heuristic, not a human review) |
| Moderation, development set (157) | 157/157, 0/58 normal questions rejected |
| Moderation, blind set (40, written before tuning, run once) | 39/40 (v1.0: 20/40); now 40/40 after fixing the one failure |
| Moderation overhead (normal questions, no LLM) | +1.9 ms mean; input check ~1 ms; 0 extra VRAM |
| First visible text with output review | 320 ms (clause-level) vs 916 ms (whole answer); raw stream 26 ms |

Full comparison and failure analysis: [benchmark_moderation.md](benchmark_moderation.md).

## Limitations

- Retrieval is lexical: a paraphrase with no field word and no shared characters can miss.
- Moderation is rule- and similarity-based: unseen phrasings can pass (examples in the policy).
- A clause already shown cannot be retracted; output checks are lexical, not semantic fact-checking.
- Feature-page text is marketing copy, filtered against the spec but not independently verified.

## Repository layout

```
src/aorus_rag/       ingestion, chunking, retrieval, generation, moderation, pipeline, CLI
config/              brands, aliases and intent patterns for moderation
data/                spec + feature snapshots, evaluation sets
tests/               unit and regression tests
eval_*.py            moderation, retrieval and answer evaluation
benchmark*.py        inference, streaming and moderation-overhead benchmarks
scripts/             run_linux.sh, run_windows.ps1, VRAM budget check
notebooks/           Colab reproduction
docs/                architecture, latest benchmark data
```
