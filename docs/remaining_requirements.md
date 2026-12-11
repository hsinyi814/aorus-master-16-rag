# Submission gap closure — Milestone 7 (2026-12-11)

## What is verified locally

- `PYTHONPATH=src:. pytest -q`: 39 passing tests in the build container (no CUDA GPU).
- `scripts/check_vram_budget.py docs/evidence/moderation_paired_rtx3060.json`: previously measured GPU sampling peak 1814 MiB, 2282 MiB nominal headroom under a **4 GiB = 4096 MiB** budget, with 512 MiB extra reserved in the report. This does not enforce a hard memory cap or test a physical 4GB GPU.
- Structured importer tests: accept an explicit table with BZH/BYH/BXH headers; reject unlabeled prose; require review before changing production snapshot.
- Previously supplied RTX 3060 measurements are included under `docs/evidence/`. The new streaming and live official-page audit commands have NOT been run on the user's machine.

## Official webpage source validation

Run `powershell -ExecutionPolicy Bypass -File .\scripts\audit_official_windows.ps1` from the repository root after CUDA/Python environment setup (the source audit itself does not require GPU). It requests `https://www.gigabyte.com/tw/Laptop/AORUS-MASTER-16-AM6H/sp`, saves `results/official_page_captured.html` and `results/official_source_audit.json`, checks the product heading, and tries to extract explicitly labeled model columns.

The live Gigabyte page uses a dynamic comparison interface. If the parser does not find explicit SKU-qualified structures, the audit **fails closed** and reports a manual review item instead of guessing variant order. This is not proof of successfully parsing the live layout; the resulting audit must be inspected. The curated `data/official_snapshot.json` remains the active source until audited evidence is approved. This avoids accidentally treating page scripts, navigation, or injected text as specifications.

## Streaming and user-visible TTFT

`benchmark_safe_stream.py` measures first **user-visible chunk**, not engine-internal TTFT. Moderation buffers complete LLM generation and reviews it before exposing the answer; hence TTFT for moderated LLM answers will usually include most or all generation latency. The script compares `GGUFGenerator.stream` to `ModeratedRAG.stream` using the same model and question, alternating order across repetitions. The baseline is unmoderated and should only be used for testing safe questions.

Command: `powershell -ExecutionPolicy Bypass -File .\scripts\benchmark_safe_stream_cuda_windows.ps1 -Repeat 3`
Output: `results/visible_stream_benchmark.json`.

## 4GB proof gap

The peak whole-GPU 1814 MiB on an RTX 3060 6GB is encouraging, but neither a physical 4GB GPU test nor a hard CUDA allocator cap has been performed. An estimator with 512 MiB reserve is provided, *not* a substitute for the actual deployment test. Also inspect CUDA kernels, prefill/context size, concurrent graphics usage, and nvidia-smi sampling granularity. Recommendation: if an actual 4GB GPU cannot be accessed before submission, label the result **4GB budget feasibility estimate (not physical verification)** and show a reproducible plan rather than claiming completion.

## Other remaining gaps

- Need an independent factual-answer test set; 27-case regression set was used in model development and is not a blind test.
- Need true safe real-time streaming if interpreted as instantaneous token emission; current policy conservatively buffers.
- Need `uv.lock` generated on a network-connected environment: `uv lock`. The build container had no package index access and `uv lock --offline` could not find `llama-cpp-python==0.3.37` in cache; a lockfile was NOT fabricated. Note `uv sync` after installing a CUDA wheel may replace it with the default wheel, so rerun `scripts/setup_cuda_windows.ps1` when re-syncing.
- Final clean GitHub repo creation, secret scan and remote clean-install checks are user-side tasks.
