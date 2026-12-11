# Reproduction & test interpretation

## Windows CUDA machine

Observed user's environment: Windows 11, Python 3.12.2, NVIDIA RTX 3060 Laptop (6GB), CUDA Toolkit 12.4, `Qwen3-1.7B-Q4_K_M.gguf`, `llama-cpp-python==0.3.37` CUDA 12.4 wheel, `--gpu-layers 99`, context 2048. `setup_cuda_windows.ps1` uses a prebuilt wheel URL (provenance visible in script) and loads CUDA runtime DLLs. It requires connectivity and space and may be impacted by compatibility changes. The repository **tracks `uv.lock`**; use it for reproducible dependency resolution with `uv sync --group dev`. The Windows CUDA installer then replaces the locked `llama-cpp-python` wheel with a separate CUDA 12.4 build, so the lockfile does **not** pin that binary wheel. Inspect `scripts/setup_cuda_windows.ps1`, verify actual GPU offload, and avoid an accidental later resync that replaces the CUDA wheel.

From root: (1) verify `models/Qwen3-1.7B-Q4_K_M.gguf` exists; (2) `scripts/setup_cuda_windows.ps1` on a fresh venv; (3) use the provided scripts or `.venv\Scripts\python.exe` rather than an implicit `uv run` resync.

## Commands

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe eval_retrieval.py --out results/retrieval.json
.\.venv\Scripts\python.exe eval_answer.py --out results/answer_quality.json
.\.venv\Scripts\python.exe eval_moderation.py --out results/moderation_eval.json
.\.venv\Scripts\python.exe eval_moderation.py --cases data/moderation_unseen_probe.json --out results/moderation_unseen_probe.json
.\scripts\eval_answers_cuda_windows.ps1
.\scripts\benchmark_cuda_windows.ps1 -Repeat 3
.\scripts\benchmark_moderation_cuda_windows.ps1 -Repeat 3
```

On a Linux/CPU authoring environment without editable installation, run `PYTHONPATH=src python eval_answer.py` instead of bare Python; tests use `pytest.ini_options.pythonpath=["src"]`. This does not change production setup.

## Methodology boundaries

- Retrieval test: field-hit@k + unsupported/ambiguous prechecks, not generated correctness.
- Answer quality: heuristic term matching and citation checks; semantic factuality must be manually reviewed.
- Moderation exact decision: both action and category must match; block recall and normal false reject are separate.
- Later 20-case probe was checked once and **not used to tune policy**. It is a local independent probe, not a formal third-party blind benchmark.
- Paired timings: model preloaded; alternate On/Off ordering. Same-path comparisons are more meaningful than all-case means. Generation lengths still differ between modes.
- Memory figures: sampled whole-GPU usage with 200ms interval, **not** GPU process allocation peaks; Python RSS is sampled process resident memory.
- Streaming: safe buffering until output checked; user-visible TTFT is not measured by paired benchmark.
- 4GB: sampled low memory on 6GB device is promising but cannot establish compatibility with physical 4GB device.

## Final CUDA user-uploaded measurements (2026-12-11)

See `docs/final_cuda_report.md`. The same laptop previously had a CPU-only `llama-cpp-python` environment (`llama_supports_gpu_offload() == False`); the CUDA wheel must be explicitly checked before comparing runtimes. The final artifacts exclude the raw audit logs and generated answers.
