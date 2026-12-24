#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
ROOT_DIR="$(pwd)"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"

if ! command -v python3 >/dev/null 2>&1; then
  echo "未找到 python3。请先安装 Python 3.11 或更高版本。" >&2
  exit 1
fi

if [ ! -x ".venv/bin/python" ]; then
  echo "正在创建 Python 虚拟环境 .venv …"
  python3 -m venv .venv
fi

echo "正在检查并安装依赖 …"
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r backend/requirements.txt

echo "正在检查本地 Embedding 模型 …"
.venv/bin/python scripts/download_model.py --output "$ROOT_DIR/models/bge-small-zh-v1.5"

mkdir -p data
export RAG_DATA_DIR="${RAG_DATA_DIR:-$ROOT_DIR/data}"
export RAG_MODEL_DIR="${RAG_MODEL_DIR:-$ROOT_DIR/models/bge-small-zh-v1.5}"
export RAG_COOKIE_PATH="${RAG_COOKIE_PATH:-/}"
export PYTHONPATH="$ROOT_DIR/backend${PYTHONPATH:+:$PYTHONPATH}"

echo
echo "知序本地版启动中：http://localhost:${PORT}"
echo "首次使用请注册本地账号，再到设置页填写自己的 API Key。"
echo "按 Ctrl+C 停止。"
echo
exec .venv/bin/python -m uvicorn app.main:app --app-dir backend --host "$HOST" --port "$PORT"
