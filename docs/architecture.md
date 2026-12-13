# Architecture

```
question
  │
  ├─ Input Moderation ── injection → REFUSE │ competitor → REDIRECT │ sensitive → REFUSE │ off-topic → REDIRECT
  │      (moderation.py: regex intent patterns + entity roles + unlisted-product detection + trigram prototypes)
  ▼
Retrieval  (retrieval.py)
  │  field routing (FIELD_HINTS, zh/en)  +  hashed char-ngram TF-IDF cosine index over chunks
  │  chunks max-pooled back to parent records (small-to-big); SKU records only when the SKU is named
  ▼
Retrieval Filtering  (Moderation.filter_hits)
  │  source URL / SKU / field allow-list (spec page, or feature page for feature_* ALL records);
  │  records containing instructions are dropped
  ▼
Precheck & direct answers  (generation.missing_evidence, spec_answer.direct_answer)
  │  missing fact or unspecified SKU → refusal; a few exact fields answered without the LLM
  ▼
Generation Guard  (generation.py)
  │  Qwen3-1.7B Q4_K_M via llama.cpp; evidence-only system prompt; citations [SPEC-xxx]
  ▼
Output Moderation, per clause  (pipeline.ModeratedRAG.stream)
  │  each clause: internal-data leak, injection text, competitor names, citations ⊆ retrieved,
  │  numbers ⊆ evidence numbers, standard names not truncated → release; else stop + safe notice
  ▼
Audit  (results/audit.jsonl: query hash, category, decision, reason, evidence IDs, stage latencies)
```

## Data and chunking

`ingest.py` parses the official page's Nuxt payload (`__NUXT_DATA__`), maps SKU groups by their
explicit titles (never by column order), and merges fields that are identical across SKUs into
`variant: ALL`. Labels not in `LABEL_MAP` are reported as `unmapped_labels` instead of being dropped.
The reviewed snapshot (`data/official_snapshot.json`) has 20 records. `features.py` adds 8 feature-page records
(`data/official_features_snapshot.json`, `SPEC-101`–`108`, variant ALL) after removing DOM text nodes whose
quantities contradict the spec or belong to a single SKU; together they give 132 chunks.

`chunking.py` splits each record, never across records:

| Layer | Example |
| --- | --- |
| Footnote split | storage → body + "The storage capacity may differ…" (kind=footnote, weight 0.5) |
| Item split | left ports → "1 x HDMI 2.1", "1 x Type-C with Thunderbolt™5 …" |
| Window fallback | items > 160 chars → 160-char windows, 40-char overlap |

Each chunk is prefixed with `AORUS MASTER 16 AM6H | SKU | label` so short items keep context.
Specification records are sent to the generator whole, so citations stay at record level. Feature-page
records can be ~1,200 characters, so only their most relevant chunks (≤480 characters, in page order) are
sent. `GGUFGenerator.fit_context` also counts the prompt with the model's tokenizer and drops the
lowest-ranked records if prompt + answer would exceed `n_ctx` (2,048). This fixed a real overflow found on
Colab (2,215 tokens) when unmoderated fallback retrieval returned several full feature records.

## Why lexical vectors instead of an embedding model

The corpus is 20 short, highly technical records (model numbers, units, standards). Exact tokens
like `Thunderbolt 5`, `240Hz`, `BZH` dominate relevance, and an extra embedding model would add
VRAM/RAM and latency on the 4 GiB target. Cross-lingual gaps (「重量」 vs "weight") are bridged by
`FIELD_HINTS`, which moderation shares so routable questions are never rejected as off-topic.
Limitation: free paraphrases with no field word and no shared characters can still miss.

## Streaming

`stream()` releases text clause by clause (`granularity='clause'`, default; `'sentence'` also available)
after each clause passes Output Moderation. Boundaries are `。！？；\n`, `.`+space, and for clauses `，`, `：`,
`、`, `, `; decimal points and thousands separators are not boundaries; segments under 12 characters are
merged, and a trailing separator is removed before checking so the truncated-ending guard is not tripped. A clause whose numbers all come from one routed record is judged as if cited (same conservative
repair rule as `ask()`) but shown without an extra tag; if the model never cites, one citation is appended
at the end. Numbers spanning several records are held until a citation arrives. A shown clause cannot be
retracted, so a later failure stops llama.cpp generation and appends a short notice.
`ask()` keeps the fully buffered path for evaluation scripts.

Why clauses: on the RTX 3060, Qwen3-1.7B answered 「螢幕有哪些特色」 in one ~200-character sentence listing
features with `、`. Sentence-level release was no faster than buffering. Clause-level release showed the
first checked text after **320 ms** vs **916 ms** fully buffered (10 runs each, AC power); raw unchecked
streaming is 26 ms.
