# Evidence-backed benchmark results (2026-12-11)

These files were supplied from a user's **Windows RTX 3060 Laptop 6GB** tests and copied unchanged into `docs/evidence/`. Metrics below were calculated from their JSON records, not invented by the authoring environment. Check raw samples before interpreting claims.

## Inference benchmark (Milestone 2)

Source: `docs/evidence/inference_benchmark_rtx3060.json`. Model Qwen3-1.7B Q4_K_M, GPU layers requested=99, context 2048, warmup=1, 5 questions × 3 repeats, 12 generated and 3 unsupported precheck refusals.

- Model load ~1,014.16 ms; sampled process RSS peak **1,724.36 MiB**; sampled whole-GPU usage peak **1,812 MiB**.
- Generated-only TTFT mean ~**46.3 ms**, **generation-start to first VISIBLE emitted text**, excluding retrieval and model load.
- Generated-only visible-token TPS estimate ~**155.8**; **not** llama.cpp engine token telemetry.
- Unsupported adapter-weight question correctly precheck refused in all 3 attempts with TTFT/TPS N/A; these are not inference failures.

## Answer-quality development changes (Milestones 3/4)

Sources: `docs/evidence/answer_quality_gpu_m3.json` and `answer_quality_gpu_m4.json`. Milestone 3: 23/27 heuristic checks; Milestone 4: 27/27 after changes in **answer routing and evaluation criteria**. Breakdown for Milestone 4: 13 LLM, 6 direct_spec, 8 precheck. The increase does not establish an equivalent increase in learned-model quality and is not independent evaluation accuracy. Previous errors included Chinese numeral normalization, SSD core-vs-optional detail, Thunderbolt attribute mixup, and GPU VRAM vs system RAM.

## Moderation On/Off (Milestone 6)

Source: `docs/evidence/moderation_paired_rtx3060.json`. 10 questions × 3 repeats, 60 observations with On+Off pairs. Same warmed model reused; On/Off order alternated. Benchmark measures **preloaded model** paths; moderated generation buffers output until validated.

| Group | Off mean (ms) | On mean (ms) | Interpretation |
|---|---:|---:|---|
| Normal | 249.797 | 255.723 | Mixed 3 LLM and 3 deterministic cases; not pure model overhead |
| Competitor | 0.147 | 0.371 | Baseline commonly prechecked already; safety adds classification work |
| Injection | 460.583 | 0.046 | Some baseline cases generated text; saving is from early refusal |
| Off-topic | 79.821 | 0.974 | Some baseline cases generated text; saving is from early refusal |
| Sensitive | 0.079 | 0.615 | Baseline already prechecked; guarded path adds work |

- **6 matched normal pairs** (same answer path): On−Off mean **+5.927 ms**, median **+1.192 ms**; model generation noise substantial.
- **3 direct_spec pairs**: deltas +1.299, +1.084, +1.078 ms; mean **+1.154 ms**.
- Normal guarded stage mean: input **0.644 ms**, retrieval filtering **0.245 ms**, output guard **0.275 ms**; sum **1.164 ms**. This is measured stage work, not the entire end-to-end overhead; retrieval and generation are separate.
- Sampled process RSS peak **1,730.35 MiB**, whole-GPU memory used peak **1,814 MiB**; measurements aggregate across the benchmark run, not distinct per-mode VRAM peaks.

**Do not** claim that Moderation accelerates GPU inference or that TTFT is ~1ms. The moderated pipeline checks the complete model output before showing it, so perceived first-visible-text latency can approach full generation latency. The paired benchmark does not report TTFT.

## Policy evaluation

- Development set 61/61 action+category correct after tuning. Earlier 24-case set 11/24 initially, then 24/24 after tuning, **not** unseen on rerun.
- Untuned 20-case probe **16/20 exact action+category (80%)**, **10/12 policy-block recall (83.3%)**, **1/8 false reject (12.5%)**. Misses: F08 benign USB-C dock query blocked, F12 indirect competitor allowed, F13 sensitive block misclassified, F16 Chinese instruction override allowed at input.
- Data are synthetic prompts and internally authored; they are not a statistically representative production population.

## Deployment status

**Not yet established:** verified operation on actual physical 4GB GPU; fully live token-level moderation-safe streaming; semantic fact-level attribution for every generated sentence; independent third-party unseen moderation test; reproducible locked CUDA wheel and complete live-site ingestion.
