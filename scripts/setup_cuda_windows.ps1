# Uses the official cuda12.4 wheel for Windows; PowerShell 5.1/7.
$ErrorActionPreference = "Stop"
$cudaBin = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin"
if (-not (Test-Path "$cudaBin\cublas64_12.dll")) {
    throw "CUDA 12.4 cuBLAS DLL not found at $cudaBin. Install CUDA Toolkit 12.4 or update the path."
}
uv sync --group dev
if ($LASTEXITCODE -ne 0) { throw "uv sync failed" }
uv pip install --python .venv\Scripts\python.exe --reinstall-package llama-cpp-python `
  "https://github.com/abetlen/llama-cpp-python/releases/download/v0.3.37-cu124/llama_cpp_python-0.3.37-py3-none-win_amd64.whl"
if ($LASTEXITCODE -ne 0) { throw "CUDA wheel install failed" }
$env:PATH = "$cudaBin;$env:PATH"
.\.venv\Scripts\python.exe -c "from llama_cpp import llama_cpp; ok=bool(llama_cpp.llama_supports_gpu_offload()); print('GPU offload:', ok); raise SystemExit(0 if ok else 2)"
if ($LASTEXITCODE -ne 0) { throw "GPU offload unavailable (False) or runtime DLL failure; CUDA benchmark must not proceed." }
Write-Host "CUDA path configured in THIS PowerShell only. Use scripts/run_cuda_windows.ps1 next." -ForegroundColor Green
