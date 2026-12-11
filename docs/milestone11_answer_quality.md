# Milestone 11 answer-quality revision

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

## Windows verification

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\scripts\eval_answers_cuda_windows.ps1
```

Inspect `results/answer_quality_gpu.json`, especially A01, A02, A08, and A19.
