$ErrorActionPreference = "Stop"
.\.venv\Scripts\python.exe eval_moderation.py --cases data/moderation_cases.json --out results/moderation_eval.json
if ($LASTEXITCODE -ne 0) { throw "Moderation evaluation failed" }
.\.venv\Scripts\python.exe eval_moderation.py --cases data/moderation_holdout.json --out results/moderation_holdout_after_tuning.json
if ($LASTEXITCODE -ne 0) { throw "Moderation regression failed" }
