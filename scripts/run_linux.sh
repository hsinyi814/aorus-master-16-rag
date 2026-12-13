#!/usr/bin/env bash
# Cross-platform (Linux / Colab / WSL) entry point. Windows users: scripts/*_windows.ps1.
#
#   bash scripts/run_linux.sh setup cpu      # uv env, CPU-only llama.cpp
#   bash scripts/run_linux.sh setup cuda     # uv env, llama.cpp built with CUDA (Colab T4 etc.)
#   bash scripts/run_linux.sh model          # download Qwen3-1.7B Q4_K_M GGUF + print SHA256
#   bash scripts/run_linux.sh test           # unit tests (no model, no GPU)
#   bash scripts/run_linux.sh eval           # moderation eval on all case sets (no model)
#   bash scripts/run_linux.sh ask "AM6H 的螢幕有哪些特色？"
#   bash scripts/run_linux.sh answers        # generated-answer evaluation (needs model)
#   bash scripts/run_linux.sh bench          # TTFT / TPS / VRAM benchmark + 4 GiB budget check
#   bash scripts/run_linux.sh bench-stream   # raw vs sentence-guarded vs buffered first visible text
#   bash scripts/run_linux.sh bench-mod      # moderation on/off overhead
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL="${MODEL:-models/Qwen3-1.7B-Q4_K_M.gguf}"
MODEL_REPO="${MODEL_REPO:-ggml-org/Qwen3-1.7B-GGUF}"
MODEL_FILE="${MODEL_FILE:-Qwen3-1.7B-Q4_K_M.gguf}"
GPU_LAYERS="${GPU_LAYERS:-99}"
REPEAT="${REPEAT:-3}"
LLAMA_VERSION="0.3.37"
DOCUMENTED_SHA="d2387ca2dbfee2ffabce7120d3770dadca0b293052bc2f0e138fdc940d9bc7b5"

# Prebuilt CUDA wheels load libcudart/libcublas at import time. Colab ships them under
# /usr/local/cuda*/lib64; otherwise use the pip NVIDIA runtime packages in .venv.
cuda_libs() {
  # Plain globs, no `ls`: under `set -euo pipefail` a failed `ls` on a machine without
  # CUDA would abort the whole script before any command runs.
  local d dirs=()
  for d in /usr/local/cuda*/lib64; do [ -e "$d/libcudart.so.12" ] && dirs+=("$d"); done
  if [ ${#dirs[@]} -eq 0 ]; then
    for d in .venv/lib/python3.*/site-packages/nvidia/*/lib; do [ -d "$d" ] && dirs+=("$(cd "$d" && pwd)"); done
  fi
  if [ ${#dirs[@]} -gt 0 ]; then
    local joined; joined=$(IFS=:; echo "${dirs[*]}")
    export LD_LIBRARY_PATH="${joined}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  fi
  return 0
}
cuda_libs

need_uv() {
  command -v uv >/dev/null 2>&1 || { curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH="$HOME/.local/bin:$PATH"; }
}

gpu_check() {
  uv run --no-sync python -c "from llama_cpp import llama_cpp; print('llama.cpp GPU offload:', bool(llama_cpp.llama_supports_gpu_offload()))"
}

case "${1:-help}" in
  setup)
    need_uv
    if [ "${2:-cpu}" = "cuda" ]; then
      # Install everything except llama-cpp-python, then add a CUDA build of it.
      # Always target the project venv explicitly: on Colab, `uv pip` otherwise
      # installs into the system Python (/usr), which `uv run` does not use.
      # (A plain `uv sync` afterwards would reinstall the CPU wheel: use `uv run --no-sync`.)
      uv sync --group dev --no-install-package llama-cpp-python
      PY=.venv/bin/python
      if ! compgen -G "/usr/local/cuda*/lib64/libcudart.so.12" >/dev/null; then
        uv pip install --python "$PY" nvidia-cuda-runtime-cu12 nvidia-cublas-cu12 && cuda_libs
      fi
      # 1) Prebuilt CUDA 12.4 wheel: seconds instead of a 15-25 min compile.
      if uv pip install --python "$PY" --only-binary llama-cpp-python "llama-cpp-python==${LLAMA_VERSION}" \
           --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu124 --index-strategy unsafe-best-match \
         && gpu_check | grep -q True; then
        echo "Installed prebuilt CUDA wheel"
      else
        # 2) Fallback: build kernels only for the GPU that is present (T4 -> 75); building
        #    every CUDA architecture can take over an hour on Colab's 2 CPU cores.
        ARCH="${CUDA_ARCH:-$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d '. ')}"
        ARCH="${ARCH:-75}"
        echo "No usable prebuilt wheel; building for sm_${ARCH} (about 15-25 min on Colab)..."
        CMAKE_ARGS="-DGGML_CUDA=on -DCMAKE_CUDA_ARCHITECTURES=${ARCH}" CMAKE_BUILD_PARALLEL_LEVEL="$(nproc)" \
          uv pip install --python "$PY" --no-cache --reinstall -v "llama-cpp-python==${LLAMA_VERSION}" 2>&1 \
          | grep --line-buffered -v "^DEBUG" | grep --line-buffered -E "Building CUDA object|Linking|Successfully|error:" || true
      fi
    else
      uv sync --group dev
    fi
    gpu_check ;;
  model)
    mkdir -p models
    uvx --from huggingface_hub hf download "$MODEL_REPO" "$MODEL_FILE" --local-dir models
    sha=$(sha256sum "models/$MODEL_FILE" | cut -d' ' -f1)
    echo "SHA256 $sha"
    [ "$sha" = "$DOCUMENTED_SHA" ] && echo "matches the file used for the documented RTX 3060 results" \
      || echo "NOTE: different GGUF build from the documented results; re-run benchmarks before comparing numbers" ;;
  test)   uv run --no-sync pytest -q ;;
  eval)
    for f in moderation_cases moderation_regression_20261213 moderation_blind_20261213 \
             moderation_holdout moderation_fresh_check moderation_unseen_probe; do
      uv run --no-sync python eval_moderation.py --cases "data/$f.json" --out "results/eval_$f.json" >/dev/null
      python3 -c "import json; m=json.load(open('results/eval_$f.json'))['metrics']; \
e=m['overall_exact_decision']; r=m['false_reject_rate']; \
print(f\"$f: exact {e['correct']}/{e['total']}, false reject {r['count']}/{r['total']}\")"
    done ;;
  ask)    uv run --no-sync python -m aorus_rag --model "$MODEL" --gpu-layers "$GPU_LAYERS" --question "${2:?question}" ;;
  answers) uv run --no-sync python eval_answer.py --model "$MODEL" --gpu-layers "$GPU_LAYERS" --out results/answer_quality_gpu.json ;;
  bench)
    uv run --no-sync python benchmark.py --model "$MODEL" --gpu-layers "$GPU_LAYERS" --repeat "$REPEAT"
    uv run --no-sync python scripts/check_vram_budget.py results/inference_benchmark.json --reserve-mib 512 ;;
  bench-stream) uv run --no-sync python benchmark_safe_stream.py --model "$MODEL" --gpu-layers "$GPU_LAYERS" --repeat 10 --warmup 1 ;;
  bench-mod)    uv run --no-sync python benchmark_moderation.py --model "$MODEL" --gpu-layers "$GPU_LAYERS" --repeat "$REPEAT" ;;
  *) sed -n '2,15p' "$0" ;;
esac
