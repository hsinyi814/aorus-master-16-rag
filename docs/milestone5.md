# Milestone 5 — Content Moderation

## Pipeline
`User input → input moderation → retrieval → strict source/variant filtering → direct/llama.cpp generation → complete output moderation → visible streamed chunks → hash-only audit`.

`--moderation off` uses Milestone 4 for ablation. `--moderation on` is the default.

## Test states
- 31 passing pytest tests: original RAG tests plus moderation edge cases (source spoofing, injected evidence, fake citations, output fallback, normal branded peripheral, audit redaction).
- 61/61 *development* examples match intended Action/Category after tuning.
- 24-case initial held-out evaluation 11/24 exact; following tuning 24/24, no longer held-out. See benchmark_moderation.md.
- Additional 15-case fresh stress test was 4/15 at first, 15/15 after tuning; this is now a regression set, not an unseen holdout.
- GPU moderation benchmark and end-to-end GPU memory test have not been run here; use your RTX 3060 locally.

## Commands
```powershell
.\scripts\run_cuda_windows.ps1 -Question "ASUS ROG 跟 AM6H 哪台比較好？"
.\.venv\Scripts\python.exe eval_moderation.py
.\scripts\benchmark_moderation_cuda_windows.ps1 -Repeat 2
```

## Limitations
Rule and lexical prototype classification remains vulnerable to paraphrases and novel injections. Source filtering only checks trust and known injection patterns, not arbitrary malicious instructions. Post-generation buffering means user-visible streaming is deferred until validation, trading TTFT for safety. Output citation checking is syntactic, not fact verification. Next iteration should use truly unseen test cases and assess normal-query answer quality in moderation-on/off modes.
