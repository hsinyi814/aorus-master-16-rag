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
- The prior user diagnostic `llama_supports_gpu_offload() == False` identified a CPU-only installation. After installing a CUDA wheel, the jump in sampled GPU usage from 68 MiB to 1820 MiB, together with improved generation times, is **consistent with GPU acceleration**. The supplied JSONs do not establish the exact number of layers offloaded. Confirm the loader logs on the deployment machine before claiming complete GPU offload.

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
