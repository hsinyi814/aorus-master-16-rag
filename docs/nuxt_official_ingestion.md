# Official product page: captured Nuxt SSR specification ingestion

## Verified source and method

The official GIGABYTE AORUS MASTER 16 AM6H specification page was saved by a user in Chrome. The file contains a `<script id="__NUXT_DATA__" type="application/json">` element with an **index-referenced Nuxt SSR payload**. The visible page does **not** use a normal HTML `<table>` for the comparison.

`src/aorus_rag/ingest.py` resolves only the known `baseInfo.info.modelName`, `tabSpec`, `title`, `specItem`, `itemTitle`, and `itemContent` paths; it does **not** depend on fixed payload indices. This parser requires the exact model name and the three explicit product titles BZH, BYH and BXH, and rejects duplicate or missing SKU groups. The GPU values stay SKU-specific. Identical cross-SKU fields are consolidated as `ALL`. Left and right ports are split using their explicit English section labels.

### Reproduce on Windows

Place the browser-saved official HTML in `data/official_am6h.html` (the raw HTML is excluded from the distribution / Git). With the usual project `.venv` active:

```powershell
.\scripts\audit_official_windows.ps1
.\.venv\Scripts\python.exe -m aorus_rag.ingest --html data\official_am6h.html --out results\candidate_from_html.json
```

Outputs:

- `results/official_source_audit.json`: source SHA-256, recognized fields, textual differences, and status.
- `results/candidate_from_html.json`: review-only candidate records.

### Results using the browser-saved HTML supplied for this patch

- **16 records**: **13 common** fields and **3 SKU-specific GPU** values.
- BZH: RTX 5090 Laptop GPU / 24GB GDDR7 / 175W max graphics power.
- BYH: RTX 5080 Laptop GPU / 16GB GDDR7 / 175W max graphics power.
- BXH: RTX 5070 Ti Laptop GPU / 12GB GDDR7 / 140W max graphics power.
- Left/right ports were separately extracted.
- Snapshot audit: **0 parser issues, 14 textual differences needing review.** Differences largely reflect formatting, extra official details and curated paraphrases; they were **not** automatically deemed factual contradictions.

The RAG production snapshot is **not overwritten**. The audit returns `pass: false` when candidate values differ textually; this is a deliberately conservative approval gate, not a parser failure. A reviewer must compare each candidate field and decide whether/how to update curated evidence, preserving the source, provenance and regression tests. Do not automatically publish full raw webpage HTML, copyrighted material or accidental browser-personal data in Git.

### Limitations

This verifies **HTML parsing of a browser-captured official page**, not that Python `requests` can fetch the official URL directly. Direct fetch returned HTTP 403 for the user; browser capture is a documented acquisition fallback. The Nuxt schema may change and should fail closed. An official source update is not promoted to trusted retrieval without human approval. The chunking/index build from this candidate remains a separate review-controlled step.
