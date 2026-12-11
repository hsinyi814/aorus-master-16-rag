# Milestone 12: User-visible TTFT benchmark

## What this actually measures

`benchmark_safe_stream.py` measures elapsed wall-clock time from beginning consumption of a Python iterator to the **first nonempty chunk that user-facing code could display**, plus total stream-consumption time. The baseline is **unmoderated** llama.cpp incremental generation, shown **for diagnostic comparison only**. The moderated path uses `ModeratedRAG.stream`, which calls `ask()` to generate the entire response, check it for safety, and only then yields text in chunks. It **is not real-time safe token-by-token streaming**.

The benchmark deliberately defaults to an **LLM-only question** (`AM6H 的螢幕有哪些特色？`). Earlier use of `BZH 的 GPU 是什麼？` was invalid as a generation TTFT test after Milestone 11: direct-spec answers now bypass generation. The benchmark rejects prechecked and direct-spec questions before loading the GGUF.

## Windows usage

From the extracted project root (after restoring the `.venv`, CUDA wheel, and GGUF):

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\scripts\benchmark_safe_stream_cuda_windows.ps1 -Repeat 5 -Warmup 1
```

If execution policy blocks your local script, set `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` only for the current PowerShell session. Results: `results/visible_stream_benchmark.json`.

## Interpretation and limitations

- Values include retrieval and moderation on the guarded path but only inference on the baseline path; **do not attribute all delta to moderation rules alone**. For a closer isolated moderation overhead measure, see the paired moderation benchmark.
- The unguarded baseline is **not safe for serving**; it could stream an unsafe token before any output check.
- The moderated stream's first chunk can be delayed nearly until total generation completes; this is a security/latency trade-off rather than engine TTFT.
- The benchmark does not verify CUDA is active merely because `--gpu-layers 99` was requested. Check llama.cpp CUDA logs / nvidia-smi separately.
- All results on a 6GB GPU are **not proof of execution on an actual 4GB GPU**.
- Run with identical environment, warmup and number of repeats; keep both the raw JSON and a short summary in the submitted documentation.
- The runner stores no full answer text, only answer length and short hash; public sample question is included.
