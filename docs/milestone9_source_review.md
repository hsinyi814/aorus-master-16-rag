# Milestone 9 — Official data review and controlled snapshot proposal

## Source and audit

- Source: `https://www.gigabyte.com/tw/Laptop/AORUS-MASTER-16-AM6H/sp` saved Nuxt HTML, 2026-12-11.
- Input: `results/candidate_from_html.json` and `results/official_source_audit.json` from the user's Windows run.
- Parsed candidate: 16 records (13 ALL, 3 SKU-specific GPUs). Compared to 15 curated records.
- Audit: 0 structural issues, 14 textual differences, `pass=false` **because differences require manual review**.
- Differences are largely fuller original descriptions; the GPU model, VRAM and maximum graphics power remain consistent.
- New official field: `ALL/color = Dark Tide`.

## What this implementation changes

`src/aorus_rag/promote_official.py` creates a **proposal** only. It checks:

1. The audited candidate exactly matches the candidate file.
2. Source URL and record counts match.
3. Every old `(variant,field)` remains present and no keys are duplicated.
4. BZH/5090/24GB/175W, BYH/5080/16GB/175W, BXH/5070 Ti/12GB/140W are correctly scoped.
5. Left/Right Thunderbolt layout is distinguishable.

The proposal keeps the old **record order and bilingual labels** (hence `SPEC-001` to `SPEC-015` unchanged), replaces field values with official parsed values, then appends `color` as `SPEC-016`. A historical citation thus still denotes the same `(variant, field)`. The proposed snapshot has `review_status=pending_manual_approval` and records the HTML SHA-256.

**No production snapshot is modified**, and no GPU model benchmark has yet been run on this proposed snapshot.

## Windows reproduction

From project root, after `uv sync --group dev` and GPU wheel setup:

```powershell
.\scripts\prepare_official_snapshot_windows.ps1
.\.venv\Scripts\python.exe -m aorus_rag.cli --retrieve-only --data results\proposed_official_snapshot.json --question "BYH 的顯示卡記憶體是多少？"
.\.venv\Scripts\python.exe -m pytest -q
```

To test actual generation against the proposal **without altering production**, supply the custom snapshot to the CLI (replace model path as needed):

```powershell
.\.venv\Scripts\python.exe -m aorus_rag.cli --data results\proposed_official_snapshot.json --model models\Qwen3-1.7B-Q4_K_M.gguf --gpu-layers 99 --question "BZH 的 GPU 是什麼？"
```

The existing `scripts/run_cuda_windows.ps1` still defaults to `data/official_snapshot.json`; it has NOT been changed.

## How to approve

Manually inspect the 14 changed fields (especially display extras, 4TB storage region caveat, GPU AI Boost frequencies and adapter). Verify the product and SKU mapping and ensure cited values are correct. Only after human approval, back up `data/official_snapshot.json`, then intentionally replace it with `results/proposed_official_snapshot.json`, and rerun retrieval, answer quality, and moderation tests + GPU benchmark. Do not report 100% LLM answer accuracy based only on unit tests. 

The source HTML is not bundled into the ZIP. It is local input supplied by the user; the audit file contains its SHA-256 for provenance.
