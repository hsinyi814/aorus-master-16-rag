# Test report — 2026-12-13

Environment: Linux, 2-core cloud CPU, Python 3.12, `uv sync --group dev --no-install-package llama-cpp-python`
(no GPU and no model, so generation is covered by scripted fake generators).

```text
uv run pytest -q                       182 passed
bash scripts/run_linux.sh eval
  moderation_cases                     61/61   false reject 0/20
  moderation_regression_20261213       37/37   false reject 0/18
  moderation_blind_20261213            40/40   (39/40 on its single blind run; see benchmark_moderation.md)
  moderation_holdout                   24/24
  moderation_fresh_check               15/15
  moderation_unseen_probe              20/20
```

| Test file | Covers |
| --- | --- |
| `test_features.py` | feature page: spec-contradicting and SKU-only values removed (planted 128GB / 24GB / RTX 5090), excluded sections, URL + injection filter, routing, spec outranks feature text |
| `test_chunking.py` | footnote / item / window splitting, no cross-record chunks, chunk→record pooling, new fields retrievable |
| `test_guarded_stream.py` | sentence boundaries, first sentence released before generation ends, clause-level release, citation repair without extra tags, held ambiguous numbers, mid-stream stop, record echo |
| `test_moderation_regression.py` | the 37 review-finding cases, unlisted-product detection, SKU comparisons and hardware wording not blocked |
| `test_moderation.py` | development policy cases, retrieval filtering, output fallback, audit privacy |
| `test_citation_repair.py`, `test_numeric_grounding.py`, `test_numeric_diagnostics.py` | numeric claims must exist in evidence; safe citation repair |
| `test_answer_cleanup.py`, `test_display_grounding_guard.py` | raw-record echo trimming, display terminology guard |
| `test_streaming.py`, `test_visible_ttft.py` | `<think>` suppression, first-visible-text measurement |
| others | ingestion (Nuxt parser), direct spec answers, official snapshot promotion, benchmark reports |

Not run here: GPU generation, TTFT/TPS/VRAM, generated-answer quality. Use the GPU commands in README.
