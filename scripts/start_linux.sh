#!/usr/bin/env bash
# =============================================================
#  启动 ComfyUI (Linux / macOS)
#  用法: chmod +x start_linux.sh && ./start_linux.sh
#  提示: 若显存不足可加 --lowvram 参数
# =============================================================
set -e
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT/ComfyUI"

echo "[启动] ComfyUI 服务，请稍候..."
echo "[访问] 浏览器打开 http://127.0.0.1:8188"
echo ""

exec python3 main.py "$@"
