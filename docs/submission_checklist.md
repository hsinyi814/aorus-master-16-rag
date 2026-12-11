# GitHub submission checklist

## Files / privacy

- [ ] Run `python scripts/check_submission.py` from repo root and manually inspect warnings.
- [ ] Confirm `models/` contains only `.gitkeep` in the Git index. Never commit GGUF weights or binaries.
- [ ] Confirm `.venv/`, caches, `results/`, audit logs, credentials and `.env` files are not in the Git index.
- [ ] Review **all** source, docs, fixtures and `docs/evidence/` for user names, email, access tokens, private paths and copyrighted/non-redistributable material. Published evidence contains synthetic test prompts and hardware descriptions.
- [ ] Run `git status --short` and `git ls-files` *after* `git add` and before push. Check large-file outliers.

## Functionality

- [ ] Fresh environment `uv sync --group dev`, CUDA wheel replacement as documented, successful GPU-offload verification.
- [ ] Offline tests `pytest -q`, retrieval, answer evidence, moderation development+probe.
- [ ] Actual CUDA single-question run and moderation refusal run.
- [ ] Actual GPU answer evaluation and paired moderation benchmark.
- [ ] Read generated outputs for correct SKUs, citation support, no `<think>` block and no raw internal evidence copying.

## Methodology / documentation

- [ ] Explain explicitly: only a curated official snapshot, not full live-page scraping.
- [ ] Explain direct_spec vs model-generated vs precheck paths.
- [ ] Label development set vs untuned probe, and heuristic evaluation vs factual accuracy.
- [ ] Do not call 6GB GPU observation proof of 4GB GPU deployment.
- [ ] Explain moderated streaming buffers full model output; **not** safe live token streaming.
- [ ] Confirm `uv.lock` is tracked and current; document that the separately installed CUDA 12.4 `llama-cpp-python` wheel is not pinned by the lockfile.
- [ ] Read the interview instructions once more and verify all required artifact names and command entrypoints.

## Minimal Git sequence (after review)

```powershell
git init
git add .
python scripts/check_submission.py
git status --short
git ls-files
git commit -m "Add local AORUS RAG assistant with moderation and evaluation"
```

Only `git push` after manually inspecting staged contents. The check script is not a replacement for manual review.

## Final release extra checks

- [ ] `scripts/setup_cuda_windows.ps1` completes with GPU offload True; capture actual offloaded-layer log locally.
- [ ] `docs/final_cuda_report.md` accurately matches the 2026-12-11 measured JSONs; do not claim actual physical 4GB test.
- [ ] `python scripts/check_submission.py` reports no flagged paths.
- [ ] Review staged `git ls-files` entries manually; no model, credentials, personal logs or local results.
- [ ] Inspect official webpage content, generated answers, test fixtures, and third-party licenses before public upload.
- [ ] Explicitly describe complete-answer moderation buffering rather than live safe token streaming.
