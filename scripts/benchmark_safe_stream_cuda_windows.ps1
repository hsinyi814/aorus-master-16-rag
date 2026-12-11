param(
    [string]$Model = "models/Qwen3-1.7B-Q4_K_M.gguf",
    [int]$GpuLayers = 99,
    [int]$Repeat = 3,
    [int]$Warmup = 1,
    [string]$Question = "AM6H 的螢幕有哪些特色？"
)
$ErrorActionPreference = "Stop"
$cudaBin = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin"
if (-not (Test-Path "$cudaBin\cublas64_12.dll")) { throw "CUDA 12.4 not found: $cudaBin" }
$env:PATH = "$cudaBin;$env:PATH"
.\.venv\Scripts\python.exe benchmark_safe_stream.py --model $Model --gpu-layers $GpuLayers --repeat $Repeat --warmup $Warmup --question $Question
if ($LASTEXITCODE -ne 0) { throw "Visible TTFT benchmark failed" }
