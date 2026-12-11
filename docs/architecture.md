# Milestone 1 architecture record

## In scope

Official product evidence (small verified snapshot) -> product/SKU-aware field retrieval -> hashed character n-gram vector fallback -> evidence-bearing prompt -> local llama.cpp GGUF streaming -> CLI.

## Key original decisions

1. One field per SKU is the indivisible evidence unit; the field identifier is more important than an arbitrary chunk size for structured specification tables.
2. No default GPU unless the specific SKU is present. This sacrifices some coverage to prevent mixing 5090, 5080, and 5070 Ti.
3. A small hashed char n-gram vector index offers multilingual lexical coverage without a separate model during initial testing. It is **not a semantic embedding model**; next experiments must compare retrieval against an actual multilingual text embedding model.
4. Deterministic abstention for unsupported FPS and adapter-mass questions is a baseline, not comprehensive answer grounding. Generation still requires independent model output tests and stronger grounding checks.
5. The html parser rejects unrecognized dynamically rendered tables rather than exporting a misleading SKU mapping.

## Milestone 1 limits and next actions

- No verified live HTML parse in sandbox due network restrictions; source snapshot manually cross-checked from public specification page.
- No local GGUF weights or llama-cpp-python binding in sandbox; streaming source implemented, but not runtime tested.
- No 4GB VRAM claim; actual model selection, Q4 quantization and offload plan require constrained-device measurements.
- No full moderation; input/retrieval/generation/output guards are the next milestone.
- No comprehensive paraphrase robustness: tiny fixture (13 cases) should be expanded to unseen questions and generated-answer factuality.
