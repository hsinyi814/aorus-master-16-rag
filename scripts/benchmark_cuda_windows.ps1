param(
    [string]$Model = "models/Qwen3-1.7B-Q4_K_M.gguf",
    [int]$GpuLayers = 99,
    [int]$Repeat = 3
)
$ErrorActionPreference = "Stop"
$cudaBin = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin"
if (-not (Test-Path "$cudaBin\cublas64_12.dll")) { throw "CUDA 12.4 not found at $cudaBin" }
$env:PATH = "$cudaBin;$env:PATH"
.\.venv\Scripts\python.exe benchmark.py --model $Model --gpu-layers $GpuLayers --repeat $Repeat
if ($LASTEXITCODE -ne 0) { throw "Benchmark failed" }
