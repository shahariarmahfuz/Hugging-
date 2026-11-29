#!/usr/bin/env bash
set -euo pipefail

mkdir -p /app/logs /app/model_assets /content/hisab_model
mkdir -p /tmp/nginx_client_temp /tmp/nginx_proxy_temp /tmp/nginx_fastcgi_temp /tmp/nginx_uwsgi_temp /tmp/nginx_scgi_temp

# 1. Configure Next Egg Backend environment from HF Space Secrets
BACKEND_DIR="/app/next_egg/backend"
FRONTEND_DIR="/app/next_egg/frontend"
ENV_FILE="${BACKEND_DIR}/.env"
export NEXT_EGG_MCP_KEY_FILE="/app/next_egg_mcp_key.txt"

if [ -z "${NEON_DATABASE_URL:-}" ]; then
  echo "ERROR: NEON_DATABASE_URL Space Secret is missing!" >&2
  exit 1
fi

python3 - <<'PY'
import os
env_path = "/app/next_egg/backend/.env"
db_url = os.environ["NEON_DATABASE_URL"].strip()
secret_key = os.environ.get("APP_SECRET_KEY", "").strip()
if not secret_key:
    import secrets
    secret_key = secrets.token_hex(32)
lines = [
    "APP_NAME=Next Egg Backend",
    "APP_ENV=development",
    "DEBUG=false",
    f"SECRET_KEY={secret_key}",
    f"DATABASE_URL={db_url}",
]
with open(env_path, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
os.chmod(env_path, 0o600)
PY

# 2. Bootstrap DB compatibility columns, initial seed data, and scoped MCP key (with Neon wake-up retries)
(
  cd "${BACKEND_DIR}"
  for attempt in 1 2 3 4 5; do
    if python3 /app/bootstrap_next_egg.py; then
      break
    fi
    if [ "${attempt}" -eq 5 ]; then
      echo "ERROR: bootstrap_next_egg.py failed after 5 attempts." >&2
      exit 1
    fi
    echo "Waiting 4s before retrying DB bootstrap (attempt ${attempt}/5)..."
    sleep 4
  done
)

# 3. Start FastAPI backend on 127.0.0.1:8000 (patching Decimal sum on empty cash_outs if present)
python3 - <<'PY'
from pathlib import Path
tp = Path("/app/next_egg/backend/app/mcp/tools.py")
if tp.is_file():
    txt = tp.read_text(encoding="utf-8")
    old = "co_total = sum(Decimal(str(co.amount or 0.0)) for co in day_cos)"
    new = "co_total = sum((Decimal(str(co.amount or 0.0)) for co in day_cos), Decimal('0.00'))"
    if old in txt:
        tp.write_text(txt.replace(old, new, 1), encoding="utf-8")
        print("[PATCH] Fixed empty day_cos Decimal sum in tools.py")
PY
(
  cd "${BACKEND_DIR}"
  exec uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1 \
    >/app/logs/backend.log 2>&1
) &

# Wait briefly for FastAPI backend health before starting Next.js & nginx
for i in $(seq 1 40); do
  if curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1; then
    echo "FastAPI backend healthy on 127.0.0.1:8000"
    break
  fi
  sleep 1
done

# 4. Start Next.js standalone frontend on 127.0.0.1:3000
(
  cd "${FRONTEND_DIR}"
  export PORT=3000
  export HOSTNAME="127.0.0.1"
  export SERVER_API_URL="http://127.0.0.1:8000/api/v1"
  exec node .next/standalone/server.js >/app/logs/frontend.log 2>&1
) &

# 5. Download GGUF + tokenizer assets & start AI server in background
#    so nginx :7860 becomes ready for HF Spaces healthcheck within seconds.
start_ai_stack() {
  set +e
  mkdir -p /tmp/hf_cache /tmp/xdg_cache
  export GGUF_REPO_ID="${GGUF_REPO_ID:-Shahariar6566/next-egg-qwen35-4b-gguf}"
  export GGUF_FILENAME="${GGUF_FILENAME:-next-egg-qwen35-4b-q4_k_m.gguf}"
  export CONFIG_REPO_ID="${CONFIG_REPO_ID:-Shahariar6566/next-egg-qwen35-4b-text-bn-base}"
  export TOKENIZER_PREFIX="${TOKENIZER_PREFIX:-}"
  export MODEL_LABEL="${MODEL_LABEL:-Next Egg Qwen3.5-4B AI}"
  export MODEL_ASSETS_DIR="/app/model_assets"
  export NEXT_EGG_MCP_URL="${NEXT_EGG_MCP_URL:-http://127.0.0.1:8000/api/v1/mcp?profile=slm}"
  export LLAMA_CTX_SIZE="${LLAMA_CTX_SIZE:-8192}"
  echo "[AI] Starting Next Egg Qwen3.5-4B asset download (${GGUF_FILENAME})..."
  while true; do
    if python3 /app/download_model_assets.py 2>&1 | tee -a /app/logs/ai_download.log; then
      echo "[AI] Asset download completed cleanly."
      break
    fi
    echo "[AI] Asset download failed; retrying in 10s..."
    sleep 10
  done

  export MODEL_DIR="/app/model_assets"
  export LORA_DIR="/app/model_assets"
  export GGUF_PATH="/app/model_assets/${GGUF_FILENAME}"
  export CPU_THREADS="${CPU_THREADS:-2}"
  export OMP_NUM_THREADS="${CPU_THREADS}"
  export OPENBLAS_NUM_THREADS="1"
  export MKL_NUM_THREADS="1"
  export LD_LIBRARY_PATH="/opt/llama.cpp:${LD_LIBRARY_PATH:-}"
  export LLAMA_SERVER_BIN="/opt/llama.cpp/llama-server"
  export LLAMA_SERVER_PORT="8081"
  export LLAMA_SERVER_LOG="/app/logs/llama_server.log"
  export NEXT_EGG_MCP_KEY_FILE="/app/next_egg_mcp_key.txt"
  export NEXT_EGG_MCP_URL="http://127.0.0.1:8000/api/v1/mcp?profile=slm"
  export DEFAULT_TARGET_APP_URL="https://${SPACE_HOST:-shahariar6566-qwen-chat.hf.space}"
  export CHAT_SERVER_HOST="127.0.0.1"
  export CHAT_SERVER_PORT="7861"

  while true; do
    echo "[AI] Launching chat_server.py on 127.0.0.1:7861 ..."
    python3 /app/chat_server.py 2>&1 | tee -a /app/logs/chat_server.log
    echo "[AI] chat_server.py exited; recent llama_server.log:"
    tail -n 30 /app/logs/llama_server.log 2>/dev/null || true
    sleep 5
  done
}
start_ai_stack &

# 6. Run nginx on public HF port 7860 in foreground
echo "Starting nginx on port 7860..."
exec nginx -c /app/nginx.conf -g "daemon off;"
