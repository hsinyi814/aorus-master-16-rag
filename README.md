# AORUS MASTER 16 AM6H — Local RAG & Moderation Assistant

A local question-answering assistant for the GIGABYTE AORUS MASTER 16 AM6H. It targets a 4 GiB VRAM
laptop GPU and is written in pure Python (no LangChain / LlamaIndex):
ingestion → chunking → vector index → retrieval → llama.cpp generation, with input, retrieval, output
and audit moderation stages. Supports Traditional Chinese, English and mixed questions.
Not an official GIGABYTE product; model weights are not bundled.

## Quick start

Linux / Colab / WSL (Colab: open `notebooks/colab_reproduce.ipynb`, select a T4 runtime):

```bash
bash scripts/run_linux.sh setup cuda     # or: setup cpu
bash scripts/run_linux.sh test           # 162 unit tests, no model needed
bash scripts/run_linux.sh eval           # moderation evaluation on all case sets, no model needed
bash scripts/run_linux.sh model          # downloads Qwen3-1.7B-Q4_K_M.gguf and prints its SHA256
bash scripts/run_linux.sh ask "AM6H 的螢幕有哪些特色？"
bash scripts/run_linux.sh bench          # TTFT, TPS, VRAM/RAM, 4 GiB budget check
bash scripts/run_linux.sh bench-stream   # first visible text: raw vs clause-guarded vs buffered
bash scripts/run_linux.sh bench-mod      # moderation on/off overhead
```

Windows (CUDA 12.4): `scripts/setup_cuda_windows.ps1`, then the matching `*_windows.ps1` scripts.
Details: [docs/reproduction.md](docs/reproduction.md).

Without a model you can still inspect retrieval with
`uv run python -m aorus_rag --retrieve-only --question "Thunderbolt 5 有幾個？"`.

## Design

See [docs/architecture.md](docs/architecture.md) for the full pipeline diagram.

| Stage | Implementation |
| --- | --- |
| Ingestion | `ingest.py`: parses the official page's Nuxt JSON and maps BZH/BYH/BXH by explicit titles, never by column order. Unknown labels are reported. The reviewed snapshot has 20 records. |
| Chunking | `chunking.py`: footnote split, list-item split and an overlapping window fallback, all within one record. Each chunk carries a label header (74 chunks). |
| Index & retrieval | `retrieval.py`: hashed char-ngram TF-IDF cosine index plus zh/en field routing. Chunk scores are max-pooled to parent records, so the LLM sees whole records. SKU-specific records are used only when that SKU is named. |
| Generation | `generation.py`: Qwen3-1.7B Q4_K_M via llama-cpp-python, non-thinking mode, evidence-only prompt with `[SPEC-xxx]` citations. |
| Moderation | `moderation.py` + `config/moderation_aliases.json`: regex intent patterns, entity roles (brand as subject vs peripheral), detection of unlisted products in comparisons, and trigram prototypes. The hardware vocabulary is shared with retrieval. |
| Streaming | `ModeratedRAG.stream()`: each clause (comma-separated part of a sentence) passes Output Moderation before it is shown. A later failure stops generation and appends a notice. |
| Audit | `results/audit.jsonl`: query hash (not text), category, decision, reason, evidence IDs and stage latencies. |

Policy: [moderation_policy.md](moderation_policy.md).

## Model choice and the 4 GiB target

| Option | Why / why not |
| --- | --- |
| **Qwen3-1.7B Q4_K_M (chosen)** | About 1.1 GB of weights. Good zh-TW/en instruction following, and a non-thinking mode that keeps answers short. All 29 layers fit on the GPU with a large margin. |
| Qwen3-4B Q4_K_M | Better reasoning, roughly twice the weights and KV cache. It would fit a 4 GiB budget with less headroom. Not yet benchmarked here: worth comparing if answer quality matters more than headroom. |
| Q8_0 / F16 of 1.7B | Higher fidelity but a larger footprint and lower TPS. The answers are short and grounded in evidence, so Q4_K_M's quality loss matters less here. |
| Separate classifier or embedding model | Rejected: it adds VRAM and latency. Moderation and retrieval run on the CPU with near-zero memory. |

Measured on an RTX 3060 Laptop **6 GiB** (2026-12-11, `n_ctx=2048`, 29/29 layers offloaded):

| Measure | Result |
| --- | ---: |
| CUDA model / KV cache / compute buffers | 1,050 / 224 / 321 MiB |
| Sampled whole-GPU peak (inference run) | 1,749 MiB |
| Headroom vs 4,096 MiB after a 512 MiB reserve | 1,835 MiB |
| TTFT, generated answers (median of 12) | ~45 ms |
| Visible TPS estimate (range of 12) | 151–159 tok/s |

`nvidia-smi` sampling can miss short spikes. These numbers come from a 6 GiB card, so they support a
4 GiB **budget estimate**, not a test on physical 4 GB hardware. Raw data:
[docs/evidence/](docs/evidence/) (files dated `20261213` are the latest runs) and [docs/final_cuda_report.md](docs/final_cuda_report.md).

## Evaluation

### Moderation (CPU, no LLM): `bash scripts/run_linux.sh eval`

| Case set | Role | Exact action+category | Normal false reject |
| --- | --- | ---: | ---: |
| `moderation_cases` (61) | development, tuned | 61/61 | 0/20 |
| `moderation_regression_20261213` (37) | review findings, tuned | 37/37 | 0/18 |
| `moderation_blind_20261213` (40) | written before the 12-13 rule changes, run once | **39/40** (before changes: 20/40) | 1/18 |
| `moderation_unseen_probe` (20) | earlier probe, now seen | 20/20 (was 16/20) | 0/8 |

Blind-set breakdown after the change: competitor 10/10, injection 6/6, sensitive 4/4, normal allowed 17/18.
The single blind failure was B06 "does it have a fingerprint reader?", which was redirected as off-topic.
It is now fixed (`指紋/fingerprint` was added to the security hints), so the blind set is no longer unseen.
Input moderation costs a mean of about 0.6 ms (p95 about 1.0 ms) on a 2-core cloud CPU.
Details and failure analysis: [benchmark_moderation.md](benchmark_moderation.md).

### Answers, inference and streaming (GPU)

RTX 3060 Laptop 6 GiB, Windows 11, Qwen3-1.7B Q4_K_M, 29/29 layers on GPU, `n_ctx=2048`.

| Measure | 2026-12-11 | 2026-12-13 (chunking, new fields, moderation v1.1, AC power) |
| --- | ---: | ---: |
| Answer heuristic / evidence precheck (27 cases) | 27/27 / 27/27 | 27/27 / 27/27 |
| Sampled whole-GPU peak | 1,749 MiB | 1,751 MiB |
| Process RSS peak | 1,724 MiB | 1,721 MiB |
| Moderation overhead, same-path normal pairs (no LLM) | +1.15 ms | +2.57 ms (6 pairs, max 3.24) |
| TTFT, generated benchmark questions (median) | ~45 ms | ~56 ms |
| Visible TPS estimate | 151–159 tok/s | 140–147 tok/s |

An earlier 12-13 run on battery power gave about 100 tok/s and a 1.6 s model load. The AC-power re-run
above is the one to quote.

**First visible text with output moderation** for 「AM6H 的螢幕有哪些特色？」 (10 runs per mode, AC power):

| Mode | Mean first visible text | Mean total |
| --- | ---: | ---: |
| Raw llama.cpp stream, no output check (unsafe comparator) | 26 ms | ~880 ms |
| **Clause-guarded stream (`stream()`, default)** | **320 ms** (316–323) | ~930 ms |
| Fully buffered review (previous design) | 916 ms | ~916 ms |
| Sentence-guarded stream (intermediate attempt, battery run) | 1,731 ms | — |

All 30 moderated runs passed with no refusal. Clause-level release cuts the time to first safe text by
about 65% without adding total time. The model answers in one sentence and lists features with `、`, so
sentence-level release could not help. The remaining ~300 ms is the time to generate the first full item
plus its checks. Total time varies with answer length (197–301 characters).

## Limitations

- The vector index is lexical. A paraphrase that has no field word and no shared characters can still miss.
- Moderation is rules plus light similarity, with no semantic classifier. New phrasings, including brands
  missing from the alias list in non-comparative Chinese questions, can still get through.
- A clause that is already shown cannot be retracted. The output check is lexical, so passing it does
  not prove the sentence is semantically correct.
- Data comes from one reviewed snapshot of the Taiwan spec page. The marketing feature page is not ingested.

## Repository layout

- `src/aorus_rag/`: ingestion, chunking, retrieval, generation, moderation, pipeline, CLI.
- `config/moderation_aliases.json`: maintainable brands, aliases and intent patterns.
- `data/`: reviewed snapshot and evaluation case sets.
- `tests/`: unit and regression tests.
- `eval_*.py`, `benchmark*.py`: evaluation and benchmarks.
- `scripts/`: Linux and Windows runners, budget and submission checks.
- `notebooks/colab_reproduce.ipynb`: Colab reproduction.
- `docs/`: architecture, reproduction, measurement reports, development log.

Before publishing, run `python scripts/check_submission.py`. Model weights, `.venv` and `results/` are git-ignored.
