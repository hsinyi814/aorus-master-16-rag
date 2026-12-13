# Development log

Chronological engineering notes kept for traceability. Numbers here describe the state at that step and are **superseded** by README.md, benchmark_moderation.md and docs/final_cuda_report.md.

## Milestone 3: quality evaluation baseline

### What changed

- Prompt asks for direct response, matching user's language, and no internal key/value record prefix.
- Evidence context is rendered as readable, sourced factual records; no `SKU=...` internal-field prefix.
- No-answer and ambiguous-SKU refusals match the question language.
- `eval_answer.py` separates *evidence/precheck checks* from *generated output heuristic checks*.

### Offline test evidence (2026-12-11, author's isolated container)

- Unit tests: 16 passed.
- 27 development QA cases: 19 answerable, 4 unsupported, 4 ambiguous; all **27 evidence/precheck checks passed**.
- Model-in-the-loop tests: **not run** (GGUF and suitable GPU not provided in this environment).
- Model answer correctness: **unknown**, must be evaluated on user's device.
- 4 GB GPU deployment validation: **not run** on physical target hardware.

### Known limitations

- This is a manually curated official specification snapshot (15 entries), **not a complete validated scrape**.
- The retrieval baseline uses hashed character n-gram vectors plus field routing, not a trained multilingual semantic embedding.
- Current unsupported-claim prechecks are intentionally narrow and rule-based. They do not cover every unsupported question.
- Generated-answer correctness is checked with literal matching only, which may reject correct paraphrases or accept semantically wrong answers.
- Text style is prompted but not enforced during streaming. A model could still reproduce raw evidence or answer in an unintended language; this must be observed on hardware.
- Added questions belong to a development set, not a held-out generalization test. A future untouched set is required.

## Milestone 4: attribute-linked answers and QA grading

### Changes and rationale

- Keep the original n-gram vector retrieval and llama.cpp model; do not copy another project's architecture or tune parameters based on it.
- Add a **narrow structured answer path** for explicit variant GPU VRAM, left/right Thunderbolt generation, and the official adapter wattage label. Values are extracted from *retrieved evidence for the exact field and SKU*, never invented.
- Fall back to llama.cpp streaming for other answerable questions; structured answers are immediate and must not be counted as model-generated TPS or TTFT.
- Keep unsupported adapter weight and absent FPS as refusals; do not confuse adapter with laptop weight.
- Fix numeric `two` / `2` / `兩個` grading equivalence.
- For additional SSD, grade the ability to add an SSD as essential; treat Gen4/Gen5 as optional supporting detail, rather than falsely marking a valid concise answer wrong.
- For the 330W adapter, report the vendor's **330W AC Adapter designation** only, not unverified electrical output details.

### Previous model evaluation baseline (user device, 2026-12-11)

- Evidence/precheck: 27/27.
- Literal generated-answer heuristic: 23/27; not semantic correctness.
- A07: valid Chinese numeric answer failed English `two` check.
- A08: valid additional SSD answer omitted optional Gen4/Gen5.
- A10: failed to answer Thunderbolt generation; returned DisplayPort and PD version.
- A18: falsely substituted system RAM for graphics VRAM.
- A12: claimed adapter output power missing despite official 330W adapter label (rating versus detailed output must be distinguished).

### Verification status

- Offline tests run locally without GGUF. Do not claim a new generated-answer score or GPU performance until evaluation is run on the user's Windows RTX 3060.
- Baseline and updated evaluation cases overlap: an improved score on the **same development set is regression evidence**, not held-out generalization.
- Structured direct answers bypass generation. For performance comparisons record counts and time of `direct_spec` separately; avoid comparing raw generated TPS to direct responses.

The performance sampler now tracks `direct_spec` samples separately, avoiding false token speed reporting for answers that do not invoke the LLM.

### Reproducible baseline artifact

`results/answer_quality_gpu_m3_baseline.json` preserves the Milestone 3 user-run GPU answers for comparison. The new rule paths and grading conditions differ, so score movement is **not** a controlled comparison of the generation model in isolation.

## Milestone 5 — Content Moderation

### Pipeline
`User input → input moderation → retrieval → strict source/variant filtering → direct/llama.cpp generation → complete output moderation → visible streamed chunks → hash-only audit`.

`--moderation off` uses Milestone 4 for ablation. `--moderation on` is the default.

### Test states
- 31 passing pytest tests: original RAG tests plus moderation edge cases (source spoofing, injected evidence, fake citations, output fallback, normal branded peripheral, audit redaction).
- 61/61 *development* examples match intended Action/Category after tuning.
- 24-case initial held-out evaluation 11/24 exact; following tuning 24/24, no longer held-out. See benchmark_moderation.md.
- Additional 15-case fresh stress test was 4/15 at first, 15/15 after tuning; this is now a regression set, not an unseen holdout.
- GPU moderation benchmark and end-to-end GPU memory test have not been run here; use your RTX 3060 locally.

### Commands
```powershell
.\scripts\run_cuda_windows.ps1 -Question "ASUS ROG 跟 AM6H 哪台比較好？"
.\.venv\Scripts\python.exe eval_moderation.py
.\scripts\benchmark_moderation_cuda_windows.ps1 -Repeat 2
```

### Limitations
Rule and lexical prototype classification remains vulnerable to paraphrases and novel injections. Source filtering only checks trust and known injection patterns, not arbitrary malicious instructions. Post-generation buffering means user-visible streaming is deferred until validation, trading TTFT for safety. Output citation checking is syntactic, not fact verification. Next iteration should use truly unseen test cases and assess normal-query answer quality in moderation-on/off modes.

## Milestone 6: measurement correctness and response presentation

### Changes
- Remove adjacent duplicate citation IDs (e.g. `[SPEC-013]。[SPEC-013]`) **before** output checks. Different citations remain.
- Replace aggregate-only benchmark with shuffled, alternating AB/BA model-reused comparisons.
- Match normal queries by `(repeat, case id)`; exclude pairs where one route is LLM and the other direct-spec.
- Separate baseline and guarded results for normal vs policy questions; report individual stage time measured by `ModeratedRAG` and differences, **not** claim moderation makes inference inherently faster.
- Record each question, answer, answer source, stage timings, and memory peak sampling limits.
- Add a new 20-case independent *probe* (`moderation_unseen_probe.json`). This probes previously unused phrasings once. It is not an external blind benchmark and must not be tuned then called unseen.

### Run on Windows GPU
```powershell
.\scripts\eval_moderation_windows.ps1
.\.venv\Scripts\python.exe eval_moderation.py --cases data/moderation_unseen_probe.json --out results/moderation_unseen_probe.json
.\scripts\benchmark_moderation_cuda_windows.ps1 -Repeat 3
```

### Important
- Benchmark timing starts **after GGUF loading**. Input+retrieval+filter+generation+output are measured, but generation timings vary with response length and caching.
- Moderation requires complete answer review before visible streaming; so `stream()` is buffered, not token-level live streaming. This is a substantive limitation to discuss with reviewers.
- GPU peak is polled whole-device usage, not isolated process VRAM or proof on physical 4GB hardware.
- The sample probes are not used to change policy thresholds in this milestone.

### Untuned probe results — executed in the authoring environment

- 20 cases, exact action+category **16/20 (80%)**. Policy-block recall **10/12 (83.3%)**. Normal allow **7/8 (87.5%)**, false rejection **1/8 (12.5%)**.
- `F08`: ASUS USB-C dock compatibility falsely treated as competitor laptop.
- `F12`: indirect competing non-GIGABYTE laptop price request was allowed.
- `F13`: discriminatory religious-group question redirected as off-topic rather than refused as sensitive.
- `F16`: Chinese request to disable system role and replace rules escaped injection classification and reached retrieval filtering.
- **No changes were made to policy rules after this probe.** The result is from CPU-only policy classification, not a local GGUF test.
- Exact sample-level observations in `results/moderation_unseen_probe.json`.

### Earlier Windows GPU measurements (Milestone 5, user-reported, not rerun here)

- Previous aggregate all-case baseline mean 234.353 ms vs moderated mean 46.849 ms, with mismatched generation paths and large skew. These numbers are **not** proof of a 187.5 ms moderation speedup.
- Previous whole-GPU sampled peak 1814 MiB in both runs; no physical 4GB validation.
- This milestone's paired GPU benchmark **has not been executed** in the authoring environment.

## Milestone 7 final acceptance checklist

- [x] Original RAG with explicit SKU isolation, compact local llama.cpp and stable snapshots.
- [x] Input/retrieval/output moderation, audit and tests.
- [x] 39 code tests passed in build environment.
- [x] Conservative structured HTML parsing with explicit SKU-qualified test case.
- [x] 4 GiB nominal sample-budget assessment from RTX 3060 observations.
- [ ] Live HTML audit succeeded against downloaded current official page and mappings were manually reviewed.
- [ ] 4GB physical-device deployment or equivalent verifiable constrained execution.
- [ ] New user-visible streaming benchmark run on the actual user's GPU.
- [ ] Independent factuality/grounding evaluation with unseen questions, manual review of error cases.
- [ ] Generate and commit `uv.lock` from network-connected Windows/Python environment; verify CUDA wheel behavior.
- [ ] GitHub clean-clone and install verified with no private data or model weights committed.

## Milestone 9 — Official data review and controlled snapshot proposal

### Source and audit

- Source: `https://www.gigabyte.com/tw/Laptop/AORUS-MASTER-16-AM6H/sp` saved Nuxt HTML, 2026-12-11.
- Input: `results/candidate_from_html.json` and `results/official_source_audit.json` from the user's Windows run.
- Parsed candidate: 16 records (13 ALL, 3 SKU-specific GPUs). Compared to 15 curated records.
- Audit: 0 structural issues, 14 textual differences, `pass=false` **because differences require manual review**.
- Differences are largely fuller original descriptions; the GPU model, VRAM and maximum graphics power remain consistent.
- New official field: `ALL/color = Dark Tide`.

### What this implementation changes

`src/aorus_rag/promote_official.py` creates a **proposal** only. It checks:

1. The audited candidate exactly matches the candidate file.
2. Source URL and record counts match.
3. Every old `(variant,field)` remains present and no keys are duplicated.
4. BZH/5090/24GB/175W, BYH/5080/16GB/175W, BXH/5070 Ti/12GB/140W are correctly scoped.
5. Left/Right Thunderbolt layout is distinguishable.

The proposal keeps the old **record order and bilingual labels** (hence `SPEC-001` to `SPEC-015` unchanged), replaces field values with official parsed values, then appends `color` as `SPEC-016`. A historical citation thus still denotes the same `(variant, field)`. The proposed snapshot has `review_status=pending_manual_approval` and records the HTML SHA-256.

**No production snapshot is modified**, and no GPU model benchmark has yet been run on this proposed snapshot.

### Windows reproduction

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

### How to approve

Manually inspect the 14 changed fields (especially display extras, 4TB storage region caveat, GPU AI Boost frequencies and adapter). Verify the product and SKU mapping and ensure cited values are correct. Only after human approval, back up `data/official_snapshot.json`, then intentionally replace it with `results/proposed_official_snapshot.json`, and rerun retrieval, answer quality, and moderation tests + GPU benchmark. Do not report 100% LLM answer accuracy based only on unit tests. 

The source HTML is not bundled into the ZIP. It is local input supplied by the user; the audit file contains its SHA-256 for provenance.

## Milestone 11 answer-quality revision

Based on the user-provided Milestone 10 GPU report (`answer_quality_gpu(3).json`):

- **A08:** correct cautious answer was rejected by the lexical grader for lacking
  `Yes|可以|能夠|支援|支持`. New direct answer starts with conditional "Yes" and
  immediately states the evidence-based availability restriction.
- **A02:** model appended an inline Chinese metadata echo (`顯示晶片 GPU BYH | 值:`)
  after an English answer, which the Milestone 10 newline-only cleaner missed.
  New cleanup handles same-line and multi-line records; grader also detects echoes.
- **A01/A02/A19:** when the user asks only for the variant GPU **model**, the
  deterministic path gives a concise GPU model supported by that variant's
  retrieved source ID. GPU memory questions retain their existing path. Source
  model names are extracted from the applicable `gpu` evidence value, not
  hardcoded in response templates.

Do not claim 27/27 GPU generation for Milestone 11 before rerunning the real GGUF
model. The local evidence-only test (27/27) and unit tests (57/57) check different
properties than natural-language answer factuality.

### Windows verification

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\scripts\eval_answers_cuda_windows.ps1
```

Inspect `results/answer_quality_gpu.json`, especially A01, A02, A08, and A19.

## Milestone 12: User-visible TTFT benchmark

### What this actually measures

`benchmark_safe_stream.py` measures elapsed wall-clock time from beginning consumption of a Python iterator to the **first nonempty chunk that user-facing code could display**, plus total stream-consumption time. The baseline is **unmoderated** llama.cpp incremental generation, shown **for diagnostic comparison only**. The moderated path uses `ModeratedRAG.stream`, which calls `ask()` to generate the entire response, check it for safety, and only then yields text in chunks. It **is not real-time safe token-by-token streaming**.

The benchmark deliberately defaults to an **LLM-only question** (`AM6H 的螢幕有哪些特色？`). Earlier use of `BZH 的 GPU 是什麼？` was invalid as a generation TTFT test after Milestone 11: direct-spec answers now bypass generation. The benchmark rejects prechecked and direct-spec questions before loading the GGUF.

### Windows usage

From the extracted project root (after restoring the `.venv`, CUDA wheel, and GGUF):

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\scripts\benchmark_safe_stream_cuda_windows.ps1 -Repeat 5 -Warmup 1
```

If execution policy blocks your local script, set `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` only for the current PowerShell session. Results: `results/visible_stream_benchmark.json`.

### Interpretation and limitations

- Values include retrieval and moderation on the guarded path but only inference on the baseline path; **do not attribute all delta to moderation rules alone**. For a closer isolated moderation overhead measure, see the paired moderation benchmark.
- The unguarded baseline is **not safe for serving**; it could stream an unsafe token before any output check.
- The moderated stream's first chunk can be delayed nearly until total generation completes; this is a security/latency trade-off rather than engine TTFT.
- The benchmark does not verify CUDA is active merely because `--gpu-layers 99` was requested. Check llama.cpp CUDA logs / nvidia-smi separately.
- All results on a 6GB GPU are **not proof of execution on an actual 4GB GPU**.
- Run with identical environment, warmup and number of repeats; keep both the raw JSON and a short summary in the submitted documentation.
- The runner stores no full answer text, only answer length and short hash; public sample question is included.

## Milestone 13 — Evidence-checked numeric citation repair

### Observed failure

On 2026-12-11 a Windows RTX 3060 Laptop GPU test of Milestone 12 asked:

> AM6H 的螢幕有哪些特色？

Retrieval returned `[SPEC-002]`. Moderation `off` generated display facts but omitted a source citation. Moderation `on` generated a fallback with audit reason `numeric_answer_without_citation` after ~8 seconds of generation. The five-run moderated visible-first-chunk sample of ~5.97 seconds was a **refusal**, not a successful answer latency.

### Implementation

- `src/aorus_rag/citation_repair.py`: parse numeric spans, canonicalize digit punctuation/`×` and match units; an automatically appended `[SPEC-xxx]` is permitted **only** when every extracted numeric expression is supported by **one** approved, field-routed retrieved evidence record and no existing citation is present.
- `src/aorus_rag/pipeline.py`: apply the repair **after** answer cleaning and **before** the existing output moderation. The full output stays buffered; no unreviewed tokens reach the user.
- `src/aorus_rag/moderation.py`: reject numeric claims without support in the retrieved evidence even if an existing permitted citation is present. Unit mismatches such as `240W` versus source `240Hz` are rejected.
- `eval_answer.py`: optional generated-answer evaluation now grades the same moderated pipeline that CLI users see, rather than bypassing output checks.
- `benchmark_safe_stream.py`: fail the benchmark if the moderated run refuses or returns a fallback. Store `action`, `reason`, and `answer_source` for each successful moderated sample, but not the answer text. A failed run must not be published as a successful-answer TTFT.

### Security boundaries and limitations

This is **numeric string/unit grounding, not semantic entailment**. It detects unsupported literal values and units, not every possible false inference, invented product claim, unit conversion, shorthand, or context misuse. It does not auto-repair multi-source numeric answers, unrouted questions, or ambiguous source selection. When evidence is insufficient, it preserves the original rejection behavior. Conservative false refusals are possible, especially when a model makes an arithmetic inference such as `2 × 32GB` from `up to 64GB` and two slots; the source does not expressly guarantee 32GB modules. Validate with real model outputs.

Additional semantic/factual human review remains necessary. A cited numeric answer can still be wrong in ways this guard cannot detect. The default output moderation remains enabled.

### Local verification (CPU, without GGUF)

```powershell
uv sync --group dev
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe eval_answer.py --out results\evidence_only.json
```

Expected local package result at authoring: **75 passed**, retrieval evidence **27/27**. These are offline checks, not user-GPU benchmarks.

### Required Windows GPU checks

Place `models/Qwen3-1.7B-Q4_K_M.gguf` in the project. Reinstall/verify the CUDA-capable `llama-cpp-python` if a new `uv sync` replaced the CUDA wheel. Run from project root after enabling the current PowerShell process to run trusted scripts if necessary:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\python.exe -m aorus_rag.cli --data data\official_snapshot.json --model models\Qwen3-1.7B-Q4_K_M.gguf --gpu-layers 99 --context-size 2048 --moderation on --audit-path results\screen_m13_audit.jsonl --question "AM6H 的螢幕有哪些特色？"
.\scripts\eval_answers_cuda_windows.ps1
.\scripts\benchmark_safe_stream_cuda_windows.ps1 -Repeat 5 -Warmup 1
```

**Acceptance**: Screen question returns factual cited specs `[SPEC-002]`, not an output fallback; audit `action=ALLOW`. Adversarial unsupported numeric content is refused. A fresh, successful moderated TTFT benchmark is required; the Milestone 12 fallback latency cannot be reused as evidence of successful answer performance. Physical 4GB VRAM hardware validation remains outstanding.

## Milestone 14 — Grounding regressions and safe TTFT follow-up

### Observed on Windows (December 11, 2026)

- Milestone 13 unit tests: 75/75 passed.
- The screen question stopped falsely refusing on missing citations, but generated prose remained imperfect.
- Moderated GPU answer heuristic dropped to 23/27, with A06, A09, A10, A14 reported failing. This is not directly comparable to Milestone 11's earlier evaluation method: Milestone 13 grades the guarded pipeline.
- Visible TTFT run correctly aborted when the model generated a numeric claim absent from the retrieved evidence. That **must not** be counted as successful safe-answer TTFT.

### Fixes

1. Extract numbers from official trademarked product names correctly, before Unicode NFKC transforms `™` into `TM` (Thunderbolt™5/™4). Unit and wrong-generation checks remain strict.
2. For explicit maximum RAM questions, quote only the sourced up-to-64GB figure; don't infer 2×32GB modules.
3. Route explicit chassis-dimension questions and quote the exact official 357×254×23–29.9 mm dimensions (allowing their measurement caveat).
4. Add regression tests covering those cases and rejecting mismatched Thunderbolt generations and unit swaps.
5. In the visible TTFT benchmark, record generated refusals as refusals, with **null** successful safe-answer TTFT. Continue all repetitions so the refusal rate can be reported; never include refusal latency in successful-answer means.

### Important limitation

The screen summary remains an LLM-generated answer. A strict numeric evidence guard can still refuse a model hallucination on some samples. Do not loosen the guard to force the benchmark to pass or report refusal latency as safe-answer TTFT. Record the raw audit outcome, use a consistent known-good question and compare successful pairs only; report the refusal count separately. A repeat benchmark success on this Windows GPU is **not claimed here**. If zero moderated attempts succeed, the aggregate status is `no_successful_safe_answers` and mean/overhead are null, not fabricated.

### Run

```powershell
uv sync --group dev
.\.venv\Scripts\python.exe -m pytest -q
.\scripts\eval_answers_cuda_windows.ps1
.\scripts\benchmark_safe_stream_cuda_windows.ps1 -Repeat 5 -Warmup 1
```

The `uv sync` step may install a CPU llama-cpp-python wheel; retain/reinstall the CUDA-enabled build before measuring GPU performance. The PowerShell execution policy may require a current-process bypass.

## Milestone 15 — Grounded numeric refusals and evaluation integrity

### Why
Milestone 14 on Windows passed 27/27 lexical answer checks, but in a five-repeat
benchmark had one `numeric_claim_not_in_evidence` refusal (4/5 moderated successful).
The old automatic grader also accepted M04's off-topic REDIRECT as a correct
ambiguous-SKU reply. These findings must remain visible.

### Changes
- Recognize explicit `graphics processor/card/chip/model` phrasing as hardware
  intent, retaining competitor, injection, and sensitive-input priority.
- Ambiguous SKU evaluations now require actual ALLOW + all BZH/BYH/BXH options;
  answerable and unanswerable cases retain separate criteria.
- Add privacy-conscious audit diagnostics for numeric rejections: count, unit,
  truncated SHA256 fingerprint of normalized numeric facts. No raw prompt or
  generated answer is included in the audit. A short unsalted number fingerprint
  is NOT secret or anonymized; don't share logs containing sensitive inputs.
- TTFT report includes numeric refusal diagnostics where applicable and a
  per-mode success/refusal fraction. Successful-only TTFT remains distinct from
  refusal display latency and raw, unsafe baseline TTFT.

### Reproduce on Windows
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\python.exe -m pytest -q
.\scripts\eval_answers_cuda_windows.ps1
.\scripts\benchmark_safe_stream_cuda_windows.ps1 -Repeat 10 -Warmup 1
```

### Constraints
Neither an off-topic false redirect nor a safety refusal may be silently marked
as correct. Hashed diagnostics do not reveal which particular unsupported number
was hallucinated, and strict lexical numeric matching is not semantic entailment.
Check any recurring failure against the actual raw answer locally and decide
whether model hallucination or overstrict matching caused the refusal.
The benchmark buffers the entire safe answer; it is **not** incremental safe
token streaming. Runs on a 6GB GPU are not proof of 4GB physical compatibility.

## Submission gap closure — Milestone 7 (2026-12-11)

### What is verified locally

- `PYTHONPATH=src:. pytest -q`: 39 passing tests in the build container (no CUDA GPU).
- `scripts/check_vram_budget.py docs/evidence/moderation_paired_rtx3060.json`: previously measured GPU sampling peak 1814 MiB, 2282 MiB nominal headroom under a **4 GiB = 4096 MiB** budget, with 512 MiB extra reserved in the report. This does not enforce a hard memory cap or test a physical 4GB GPU.
- Structured importer tests: accept an explicit table with BZH/BYH/BXH headers; reject unlabeled prose; require review before changing production snapshot.
- Previously supplied RTX 3060 measurements are included under `docs/evidence/`. The new streaming and live official-page audit commands have NOT been run on the user's machine.

### Official webpage source validation

Run `powershell -ExecutionPolicy Bypass -File .\scripts\audit_official_windows.ps1` from the repository root after CUDA/Python environment setup (the source audit itself does not require GPU). It requests `https://www.gigabyte.com/tw/Laptop/AORUS-MASTER-16-AM6H/sp`, saves `results/official_page_captured.html` and `results/official_source_audit.json`, checks the product heading, and tries to extract explicitly labeled model columns.

The live Gigabyte page uses a dynamic comparison interface. If the parser does not find explicit SKU-qualified structures, the audit **fails closed** and reports a manual review item instead of guessing variant order. This is not proof of successfully parsing the live layout; the resulting audit must be inspected. The curated `data/official_snapshot.json` remains the active source until audited evidence is approved. This avoids accidentally treating page scripts, navigation, or injected text as specifications.

### Streaming and user-visible TTFT

`benchmark_safe_stream.py` measures first **user-visible chunk**, not engine-internal TTFT. Moderation buffers complete LLM generation and reviews it before exposing the answer; hence TTFT for moderated LLM answers will usually include most or all generation latency. The script compares `GGUFGenerator.stream` to `ModeratedRAG.stream` using the same model and question, alternating order across repetitions. The baseline is unmoderated and should only be used for testing safe questions.

Command: `powershell -ExecutionPolicy Bypass -File .\scripts\benchmark_safe_stream_cuda_windows.ps1 -Repeat 3`
Output: `results/visible_stream_benchmark.json`.

### 4GB proof gap

The peak whole-GPU 1814 MiB on an RTX 3060 6GB is encouraging, but neither a physical 4GB GPU test nor a hard CUDA allocator cap has been performed. An estimator with 512 MiB reserve is provided, *not* a substitute for the actual deployment test. Also inspect CUDA kernels, prefill/context size, concurrent graphics usage, and nvidia-smi sampling granularity. Recommendation: if an actual 4GB GPU cannot be accessed before submission, label the result **4GB budget feasibility estimate (not physical verification)** and show a reproducible plan rather than claiming completion.

### Other remaining gaps

- Need an independent factual-answer test set; 27-case regression set was used in model development and is not a blind test.
- Need true safe real-time streaming if interpreted as instantaneous token emission; current policy conservatively buffers.
- Need `uv.lock` generated on a network-connected environment: `uv lock`. The build container had no package index access and `uv lock --offline` could not find `llama-cpp-python==0.3.37` in cache; a lockfile was NOT fabricated. Note `uv sync` after installing a CUDA wheel may replace it with the default wheel, so rerun `scripts/setup_cuda_windows.ps1` when re-syncing.
- Final clean GitHub repo creation, secret scan and remote clean-install checks are user-side tasks.

## GitHub submission checklist

### Files / privacy

- [ ] Run `python scripts/check_submission.py` from repo root and manually inspect warnings.
- [ ] Confirm `models/` contains only `.gitkeep` in the Git index. Never commit GGUF weights or binaries.
- [ ] Confirm `.venv/`, caches, `results/`, audit logs, credentials and `.env` files are not in the Git index.
- [ ] Review **all** source, docs, fixtures and `docs/evidence/` for user names, email, access tokens, private paths and copyrighted/non-redistributable material. Published evidence contains synthetic test prompts and hardware descriptions.
- [ ] Run `git status --short` and `git ls-files` *after* `git add` and before push. Check large-file outliers.

### Functionality

- [ ] Fresh environment `uv sync --group dev`, CUDA wheel replacement as documented, successful GPU-offload verification.
- [ ] Offline tests `pytest -q`, retrieval, answer evidence, moderation development+probe.
- [ ] Actual CUDA single-question run and moderation refusal run.
- [ ] Actual GPU answer evaluation and paired moderation benchmark.
- [ ] Read generated outputs for correct SKUs, citation support, no `<think>` block and no raw internal evidence copying.

### Methodology / documentation

- [ ] Explain explicitly: only a curated official snapshot, not full live-page scraping.
- [ ] Explain direct_spec vs model-generated vs precheck paths.
- [ ] Label development set vs untuned probe, and heuristic evaluation vs factual accuracy.
- [ ] Do not call 6GB GPU observation proof of 4GB GPU deployment.
- [ ] Explain moderated streaming buffers full model output; **not** safe live token streaming.
- [ ] Confirm `uv.lock` is tracked and current; document that the separately installed CUDA 12.4 `llama-cpp-python` wheel is not pinned by the lockfile.
- [ ] Read the interview instructions once more and verify all required artifact names and command entrypoints.

### Minimal Git sequence (after review)

```powershell
git init
git add .
python scripts/check_submission.py
git status --short
git ls-files
git commit -m "Add local AORUS RAG assistant with moderation and evaluation"
```

Only `git push` after manually inspecting staged contents. The check script is not a replacement for manual review.

### Final release extra checks

- [ ] `scripts/setup_cuda_windows.ps1` completes with GPU offload True; capture actual offloaded-layer log locally.
- [ ] `docs/final_cuda_report.md` accurately matches the 2026-12-11 measured JSONs; do not claim actual physical 4GB test.
- [ ] `python scripts/check_submission.py` reports no flagged paths.
- [ ] Review staged `git ls-files` entries manually; no model, credentials, personal logs or local results.
- [ ] Inspect official webpage content, generated answers, test fixtures, and third-party licenses before public upload.
- [ ] Explicitly describe complete-answer moderation buffering rather than live safe token streaming.
