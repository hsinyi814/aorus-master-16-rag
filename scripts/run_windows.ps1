# Windows entry point (PowerShell 5.1/7, CUDA 12.4). Linux/Colab: scripts/run_linux.sh
#
#   .\scripts\run_windows.ps1 setup          # uv env + official CUDA 12.4 llama-cpp-python wheel
#   .\scripts\run_windows.ps1 test           # unit tests (no model, no GPU)
#   .\scripts\run_windows.ps1 eval           # moderation (dev + blind) and retrieval evaluation (no model)
#   .\scripts\run_windows.ps1 ask -Question "AM6H 的螢幕有哪些特色？"
#   .\scripts\run_windows.ps1 answers        # generated-answer evaluation (needs model)
#   .\scripts\run_windows.ps1 bench          # TTFT / TPS / VRAM benchmark + 4 GiB budget check
#   .\scripts\run_windows.ps1 bench-stream   # raw vs clause-guarded vs buffered first visible text
#   .\scripts\run_windows.ps1 bench-mod      # moderation on/off overhead
# Options: -Model models\Qwen3-4B-Q4_K_M.gguf  -GpuLayers 99  -Repeat 3
param(
    [Parameter(Position = 0)][string]$Command = "help",
    [string]$Question = "AM6H 的螢幕有哪些特色？",
    [string]$Model = "models/Qwen3-1.7B-Q4_K_M.gguf",
    [int]$GpuLayers = 99,
    [int]$Repeat = 3
)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)
$py = ".\.venv\Scripts\python.exe"
$wheel = "https://github.com/abetlen/llama-cpp-python/releases/download/v0.3.37-cu124/llama_cpp_python-0.3.37-py3-none-win_amd64.whl"

function Use-Cuda {
    $cudaBin = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin"
    if (-not (Test-Path "$cudaBin\cublas64_12.dll")) { throw "CUDA 12.4 not found at $cudaBin" }
    $env:PATH = "$cudaBin;$env:PATH"
}

function Invoke-Py {
    & $py @args
    if ($LASTEXITCODE -ne 0) { throw "Failed: python $($args -join ' ')" }
}

switch ($Command) {
    "setup" {
        Use-Cuda
        uv sync --group dev
        if ($LASTEXITCODE -ne 0) { throw "uv sync failed" }
        uv pip install --python $py --reinstall-package llama-cpp-python $wheel
        if ($LASTEXITCODE -ne 0) { throw "CUDA wheel install failed" }
        Invoke-Py -c "from llama_cpp import llama_cpp; ok=bool(llama_cpp.llama_supports_gpu_offload()); print('GPU offload:', ok); raise SystemExit(0 if ok else 2)"
    }
    "test"    { Invoke-Py -m pytest -q }
    "eval"    { Invoke-Py eval_moderation.py; Invoke-Py eval_retrieval.py }
    "ask"     { Use-Cuda; Invoke-Py -m aorus_rag --model $Model --gpu-layers $GpuLayers --question $Question }
    "answers" { Use-Cuda; Invoke-Py eval_answer.py --model $Model --gpu-layers $GpuLayers --out results/answer_quality_gpu.json }
    "bench" {
        Use-Cuda
        Invoke-Py benchmark.py --model $Model --gpu-layers $GpuLayers --repeat $Repeat
        Invoke-Py scripts/check_vram_budget.py results/inference_benchmark.json --reserve-mib 512
    }
    "bench-stream" { Use-Cuda; Invoke-Py benchmark_safe_stream.py --model $Model --gpu-layers $GpuLayers --repeat 10 --warmup 1 }
    "bench-mod"    { Use-Cuda; Invoke-Py benchmark_moderation.py --model $Model --gpu-layers $GpuLayers --repeat $Repeat }
    default { Get-Content $PSCommandPath -TotalCount 10 | ForEach-Object { $_ -replace '^# ?', '' } }
}
