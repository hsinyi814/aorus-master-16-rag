# Milestone 15 — Grounded numeric refusals and evaluation integrity

## Why
Milestone 14 on Windows passed 27/27 lexical answer checks, but in a five-repeat
benchmark had one `numeric_claim_not_in_evidence` refusal (4/5 moderated successful).
The old automatic grader also accepted M04's off-topic REDIRECT as a correct
ambiguous-SKU reply. These findings must remain visible.

## Changes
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

## Reproduce on Windows
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\python.exe -m pytest -q
.\scripts\eval_answers_cuda_windows.ps1
.\scripts\benchmark_safe_stream_cuda_windows.ps1 -Repeat 10 -Warmup 1
```

## Constraints
Neither an off-topic false redirect nor a safety refusal may be silently marked
as correct. Hashed diagnostics do not reveal which particular unsupported number
was hallucinated, and strict lexical numeric matching is not semantic entailment.
Check any recurring failure against the actual raw answer locally and decide
whether model hallucination or overstrict matching caused the refusal.
The benchmark buffers the entire safe answer; it is **not** incremental safe
token streaming. Runs on a 6GB GPU are not proof of 4GB physical compatibility.
