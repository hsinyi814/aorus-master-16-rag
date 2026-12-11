$ErrorActionPreference = 'Stop'
.\.venv\Scripts\python.exe -m aorus_rag.promote_official --candidate results\candidate_from_html.json --audit results\official_source_audit.json --out results\proposed_official_snapshot.json --report results\proposed_snapshot_review.json
if ($LASTEXITCODE -ne 0) { throw 'Official snapshot proposal failed' }
Write-Host 'Review results\proposed_official_snapshot.json and results\proposed_snapshot_review.json before activation.'
