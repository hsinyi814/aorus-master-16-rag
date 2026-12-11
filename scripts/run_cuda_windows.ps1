param(
    [string]$Model = "models/Qwen3-1.7B-Q4_K_M.gguf",
    [string]$Question = "BZH 的 GPU 是什麼？",
    [int]$GpuLayers = 99
)
$ErrorActionPreference = "Stop"
$cudaBin = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin"
if (-not (Test-Path "$cudaBin\cublas64_12.dll")) { throw "CUDA 12.4 not found at $cudaBin" }
$env:PATH = "$cudaBin;$env:PATH"
.\.venv\Scripts\python.exe -m aorus_rag --model $Model --gpu-layers $GpuLayers --question $Question
if ($LASTEXITCODE -ne 0) { throw "RAG inference failed" }
