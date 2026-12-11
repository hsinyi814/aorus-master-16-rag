# Milestone 4: attribute-linked answers and QA grading

## Changes and rationale

- Keep the original n-gram vector retrieval and llama.cpp model; do not copy another project's architecture or tune parameters based on it.
- Add a **narrow structured answer path** for explicit variant GPU VRAM, left/right Thunderbolt generation, and the official adapter wattage label. Values are extracted from *retrieved evidence for the exact field and SKU*, never invented.
- Fall back to llama.cpp streaming for other answerable questions; structured answers are immediate and must not be counted as model-generated TPS or TTFT.
- Keep unsupported adapter weight and absent FPS as refusals; do not confuse adapter with laptop weight.
- Fix numeric `two` / `2` / `兩個` grading equivalence.
- For additional SSD, grade the ability to add an SSD as essential; treat Gen4/Gen5 as optional supporting detail, rather than falsely marking a valid concise answer wrong.
- For the 330W adapter, report the vendor's **330W AC Adapter designation** only, not unverified electrical output details.

## Previous model evaluation baseline (user device, 2026-12-11)

- Evidence/precheck: 27/27.
- Literal generated-answer heuristic: 23/27; not semantic correctness.
- A07: valid Chinese numeric answer failed English `two` check.
- A08: valid additional SSD answer omitted optional Gen4/Gen5.
- A10: failed to answer Thunderbolt generation; returned DisplayPort and PD version.
- A18: falsely substituted system RAM for graphics VRAM.
- A12: claimed adapter output power missing despite official 330W adapter label (rating versus detailed output must be distinguished).

## Verification status

- Offline tests run locally without GGUF. Do not claim a new generated-answer score or GPU performance until evaluation is run on the user's Windows RTX 3060.
- Baseline and updated evaluation cases overlap: an improved score on the **same development set is regression evidence**, not held-out generalization.
- Structured direct answers bypass generation. For performance comparisons record counts and time of `direct_spec` separately; avoid comparing raw generated TPS to direct responses.

The performance sampler now tracks `direct_spec` samples separately, avoiding false token speed reporting for answers that do not invoke the LLM.

## Reproducible baseline artifact

`results/answer_quality_gpu_m3_baseline.json` preserves the Milestone 3 user-run GPU answers for comparison. The new rule paths and grading conditions differ, so score movement is **not** a controlled comparison of the generation model in isolation.
