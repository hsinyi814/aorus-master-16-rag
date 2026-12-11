# Final Windows CUDA measurement report — 2026-12-11

This report summarizes **user-provided measurements** on an NVIDIA RTX 3060 Laptop GPU (6144 MiB physical VRAM), Windows 11, Python 3.12.2, Qwen3-1.7B-Q4_K_M GGUF, requested GPU layers 99, context 2048. The authoring environment did **not** independently rerun this model on the user's GPU.

## Answer quality (development questions)

- Evidence/precheck coverage: **27/27**.
- Moderated-answer lexical heuristic: **27/27**.
- The heuristic is **not a semantic accuracy audit**, and the development set was used for tuning. A07 responds in English to a Chinese question; this should be disclosed as a language-consistency issue.

## User-visible first text

| Mode | Attempts | Successful safe answers | Mean first text | Median first text |
| --- | ---: | ---: | ---: | ---: |
| Raw baseline (unsafe) | 10 | n/a | 40.72 ms | 43.18 ms |
| Buffered moderation | 10 | 10 | 1531.99 ms | 1631.84 ms |

The moderated implementation buffers the **entire** response and validates it before revealing any text. Thus ~1.53 s measures successful user-visible first text and essentially full completion, **not real-time safe-token streaming**. The raw baseline releases unmoderated output and must never be used as a production safety recommendation. The ~1491.27 ms difference is **not the moderation CPU policy computation cost**, because the output delivery modes are different.

## Matched same-path policy timing

- Six matching direct-spec pairs: average On−Off overhead **1.135 ms**, median **1.110 ms**. These cases avoid LLM generation and do not represent long-form generation overhead.
- Input stage mean **0.616 ms**, filtering mean **0.280 ms**, output check mean **0.234 ms**.

## Memory

- Observed max *whole-device* nvidia-smi sample **1820 MiB** across **14** samples; max Python process RSS **1721.6 MiB**.
- The approximately 1.78 GiB sample is **below a 4 GiB budget**, but measurements are on a **6 GiB GPU**, sampling can miss peaks, and no physical 4 GiB card was tested.
- The prior user diagnostic `llama_supports_gpu_offload() == False` identified a CPU-only installation. After installing a CUDA wheel, the jump in sampled GPU usage from 68 MiB to 1820 MiB, together with improved generation times, is **consistent with GPU acceleration**. The earlier JSONs alone did not establish the number of offloaded layers; the subsequent verbose model-load log confirms 29/29 GPU layers, as detailed below.

## Additional GPU offload confirmation and 4 GiB budget calculation

**Additional user-reported local check (December 11, 2026):** A verbose llama.cpp load on the NVIDIA RTX 3060 Laptop (6GB) with `n_ctx=2048` and `n_gpu_layers=99` printed:

```text
load_tensors: offloaded 29/29 layers to GPU
load_tensors:        CUDA0 model buffer size = 1050.43 MiB
llama_kv_cache:      CUDA0 KV buffer size = 224.00 MiB
sched_reserve:      CUDA0 compute buffer size = 320.76 MiB
MODEL_LOADED_SUCCESSFULLY
```

The loader confirms **29/29 layers offloaded** to CUDA0. These three buffers total **1,595.19 MiB** but are **not total device VRAM usage** (runtime allocations and other GPU processes are not captured by their sum). The log also showed a separate CPU-mapped model buffer; successful GPU layer offload does not mean every byte of the model resides in VRAM.

A **separate** repeated inference benchmark produced `results/inference_benchmark.json`. Applying the repository's `scripts/check_vram_budget.py --reserve-mib 512` returned:

| Field | Result |
| --- | ---: |
| `sampled_peak_mib` | **1749.0** |
| `budget_mib` | **4096** |
| `reserve_mib` | **512** |
| `headroom_mib` | **2347.0** |
| Headroom *after* 512 MiB reserve (calculated) | **1835.0** |
| `passes_budget_with_reserve` | **true** |
| `actual_4gb_gpu_verified` | **false** |

These figures are not interchangeable with the earlier 1,820 MiB moderated-run measurement: **they came from different runs**. `nvidia-smi` periodically samples **whole-GPU** utilization and can miss transient allocation peaks; the RTX 3060 Laptop provides 6GB rather than 4GB physical VRAM. The observed usage supports a **promising budget-feasibility estimate**, **not proof of successful deployment under an enforced 4GB hardware cap**. A true 4GB GPU test, or a validated hard allocator limit with inference stress testing, remains future work. Neither an extra 512 MiB reserve nor a low sampled peak establishes a hard memory cap.

Reproduction:

```powershell
.\scripts\benchmark_cuda_windows.ps1 -Repeat 3
.\.venv\Scripts\python.exe scripts\check_vram_budget.py results\inference_benchmark.json --reserve-mib 512
```

The original `gpu_offload_log.txt` and generated `results/*.json` remain local (ignored by Git); this section records the user-reported summary, not an independently executed GPU test or a published raw trace.

<!-- FINAL_EVAL_2026_12_11_START -->
## Latest paired moderation comparison (separate user run, December 11, 2026)

The separately uploaded `moderation_comparison.json` records **10 benchmark questions × 3 repetitions × 2 modes = 60 mode invocations**, after preloading one local GGUF model. Windows 11, Python 3.12.2, RTX 3060 Laptop 6 GiB, context 2048. This is a **different run** from the resource samples of 1,820 and 1,749 MiB documented above and below.

- **Six comparable normal `direct_spec` pairs:** moderated On−Off mean **+1.148 ms**, median **+1.143 ms** (reported p95 **1.275 ms**). No generated answer in those pairs, so this is **not full LLM-generation overhead**.
- Mean normal moderated stages: input **0.625 ms**, retrieval **0.073 ms**, evidence filtering **0.277 ms**, output guard **0.239 ms**, generation **0 ms** (n=6).
- Periodic sampled **whole-GPU** peak **1,755 MiB**, maximum sampled process RSS **1,713.57 MiB** (14 GPU samples). Not isolated per-process VRAM, not a captured transient peak, not physical 4GB verification.
- Off-topic and injection groups sometimes execute an LLM under the unsafe baseline but stop at input policy in the guarded mode. Such gross runtime differences are **policy shortcut savings**, not proof that moderation accelerates generation.
- This paired benchmark did **not** measure first-visible-token latency. The separate safe-stream evaluation below/above remains a full-buffer-before-release measurement.

The current CPU-only policy benchmark is **61/61 tuned development** and **16/20 previously unreviewed-at-first-run, now-reviewed probe**, with four documented misses F08/F12/F13/F16. See `benchmark_moderation.md`.

<!-- FINAL_EVAL_2026_12_11_END -->

## Remaining limitations

1. No real-time token-by-token safety release; output is fully buffered.
2. The ten successful moderated attempts represent one screen question only, not general reliability.
3. The 27 questions are a tuned development heuristic, not a blind semantic benchmark.
4. No separate reproducible physical 4 GiB GPU test.
5. The moderation test suite has limited adversarial coverage; consult the earlier untuned probe and its recorded misses.
6. CUDA wheel setup and PowerShell execution permissions vary by environment.

## Verification commands

Run from the repository root on the target Windows CUDA machine:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\scripts\setup_cuda_windows.ps1
.\.venv\Scripts\python.exe -m pytest -q
.\scripts\eval_answers_cuda_windows.ps1
.\scripts\benchmark_safe_stream_cuda_windows.ps1 -Repeat 10 -Warmup 1
.\scripts\benchmark_moderation_cuda_windows.ps1 -Repeat 3
.\.venv\Scripts\python.exe scripts\check_submission.py
```

Keep your own raw reports **outside the public repository** or in ignored `results/`; outputs may contain model answers, prompts and metadata. This report deliberately presents summary statistics rather than publishing the full local logs.
