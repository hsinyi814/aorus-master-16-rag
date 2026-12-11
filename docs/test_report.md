# Local offline test log — 2026-12-11

Runtime: sandbox CPU, Python 3; libraries available for NumPy, BeautifulSoup, pytest. CLI local GGUF generation **not executed** because no GGUF model or llama-cpp-python binding is installed in this environment.

Commands that actually ran:

```text
PYTHONPATH=src pytest -q
7 passed
python eval_retrieval.py --out results/retrieval.json
13/13 pass (field-hit@4 + prespecified unsupported-case checks)
```

The 13 questions are a development sanity-check, not a held-out benchmark. No evidence of 4GB GPU deployability, TTFT, TPS, answer correctness or content safety is claimed.

To reproduce with uv in an internet-enabled development machine, run `uv sync --group dev`, then `uv run pytest -q`, `uv run python eval_retrieval.py`. This project does not include `uv.lock` because dependency resolution was not possible in the offline authoring container. Generate and commit `uv.lock` after syncing on the target machine.

## Milestone 2 offline verification

- Tests run in the artifact environment: `PYTHONPATH=src pytest -q` -> **12 passed**.
- New checks: split `<think>` tags, empty think block, truncated think block, normal answer stream, Markdown benchmark output.
- User's previous CUDA console output and 1810 MiB sampled VRAM observation are not independently re-run in this environment.
- Actual Qwen3 non-thinking behavior, Windows scripts, timed inference benchmark, and 4GB deployment remain unverified here. Run `scripts/benchmark_cuda_windows.ps1` on the target Windows machine and inspect the resulting JSON.
