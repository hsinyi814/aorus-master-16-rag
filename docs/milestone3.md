# Milestone 3: quality evaluation baseline

## What changed

- Prompt asks for direct response, matching user's language, and no internal key/value record prefix.
- Evidence context is rendered as readable, sourced factual records; no `SKU=...` internal-field prefix.
- No-answer and ambiguous-SKU refusals match the question language.
- `eval_answer.py` separates *evidence/precheck checks* from *generated output heuristic checks*.

## Offline test evidence (2026-12-11, author's isolated container)

- Unit tests: 16 passed.
- 27 development QA cases: 19 answerable, 4 unsupported, 4 ambiguous; all **27 evidence/precheck checks passed**.
- Model-in-the-loop tests: **not run** (GGUF and suitable GPU not provided in this environment).
- Model answer correctness: **unknown**, must be evaluated on user's device.
- 4 GB GPU deployment validation: **not run** on physical target hardware.

## Known limitations

- This is a manually curated official specification snapshot (15 entries), **not a complete validated scrape**.
- The retrieval baseline uses hashed character n-gram vectors plus field routing, not a trained multilingual semantic embedding.
- Current unsupported-claim prechecks are intentionally narrow and rule-based. They do not cover every unsupported question.
- Generated-answer correctness is checked with literal matching only, which may reject correct paraphrases or accept semantically wrong answers.
- Text style is prompted but not enforced during streaming. A model could still reproduce raw evidence or answer in an unintended language; this must be observed on hardware.
- Added questions belong to a development set, not a held-out generalization test. A future untouched set is required.
