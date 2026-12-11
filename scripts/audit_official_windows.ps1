param([string]$Html = "data\official_am6h.html")
$ErrorActionPreference = 'Stop'
if (Test-Path $Html) {
    .\.venv\Scripts\python.exe -m aorus_rag.source_audit --html $Html
} else {
    Write-Host "No saved HTML at $Html. Attempting official fetch (may return HTTP 403)."
    .\.venv\Scripts\python.exe -m aorus_rag.source_audit --fetch
}
if ($LASTEXITCODE -ne 0) { throw 'Official page audit could not complete' }
