#!/usr/bin/env bash
# Serve Llama-3.1-8B-Instruct with vLLM on a RunPod pod (week 2 onward).
#
# Run it inside tmux so the server survives a closed browser tab:
#   tmux new -s vllm
#   bash /workspace/time-to-first-token/lab/serve/vllm-llama8b.sh
#
# Expects on the pod: the network volume at /workspace, HF_TOKEN from the
# RunPod secret, and HF_HOME=/workspace/hf (so the weights stay on the volume).
# Settings can be overridden, e.g.  MAX_MODEL_LEN=16384 bash vllm-llama8b.sh
set -euo pipefail

MODEL="${MODEL:-meta-llama/Llama-3.1-8B-Instruct}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.90}"
VENV="$HOME/vllm-env"
KEY_FILE=/workspace/.vllm_api_key
LOG_DIR=/workspace/logs

# 1. Install vLLM on the pod's own disk. A new pod starts empty, so this runs
#    once per pod (1-2 minutes). Installing on the network volume would make
#    every start slower.
if [ ! -x "$VENV/bin/vllm" ]; then
  pip install -q uv
  uv venv --python 3.12 "$VENV"
  uv pip install --python "$VENV/bin/python" vllm --torch-backend=auto
fi
source "$VENV/bin/activate"

# 2. API key. RunPod's port-8000 URL is public, so the server must require one.
#    The key is kept on the volume and reused, so clients keep working.
if [ ! -s "$KEY_FILE" ]; then
  openssl rand -hex 16 > "$KEY_FILE"
  chmod 600 "$KEY_FILE"
fi
export VLLM_API_KEY="$(cat "$KEY_FILE")"

# 3. Record versions in the log, then launch.
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/vllm-$(date +%F-%H%M).log"
{
  echo "vllm $(vllm --version)"
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
} | tee "$LOG"

vllm serve "$MODEL" \
  --host 0.0.0.0 --port 8000 \
  --dtype bfloat16 \
  --max-model-len "$MAX_MODEL_LEN" \
  --gpu-memory-utilization "$GPU_MEM_UTIL" \
  --api-key "$VLLM_API_KEY" \
  2>&1 | tee -a "$LOG"
