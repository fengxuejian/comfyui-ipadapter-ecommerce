#!/usr/bin/env bash
# =============================================================
#  ComfyUI + IP-Adapter 一键安装脚本 (Linux / macOS)
#  用法: chmod +x setup_linux.sh && ./setup_linux.sh
# =============================================================
set -e

# 项目根目录 = 本脚本的上一级
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
echo "==> 项目目录: $PROJECT_ROOT"

# ---------- 1. 检查依赖 ----------
echo ""
echo "[1/5] 检查依赖..."
command -v git >/dev/null 2>&1 || { echo "[错误] 未安装 Git"; exit 1; }
command -v python3 >/dev/null 2>&1 || { echo "[错误] 未安装 Python3"; exit 1; }
echo "[OK] Git / Python3 已就绪"

# ---------- 2. 克隆 ComfyUI ----------
echo ""
echo "[2/5] 克隆 ComfyUI..."
if [ -d "$PROJECT_ROOT/ComfyUI" ]; then
    echo "[跳过] ComfyUI 目录已存在"
else
    git clone --depth 1 https://github.com/comfyanonymous/ComfyUI.git "$PROJECT_ROOT/ComfyUI"
    echo "[OK] ComfyUI 克隆完成"
fi

# ---------- 3. 安装 Python 依赖 ----------
echo ""
echo "[3/5] 安装 ComfyUI Python 依赖（首次较慢）..."
python3 -m pip install --upgrade pip
python3 -m pip install -r "$PROJECT_ROOT/ComfyUI/requirements.txt"
echo "[OK] 依赖安装完成"

# ---------- 4. 安装 IP-Adapter 自定义节点 ----------
echo ""
echo "[4/5] 安装 IP-Adapter 自定义节点..."
NODES_DIR="$PROJECT_ROOT/ComfyUI/custom_nodes"
mkdir -p "$NODES_DIR"
if [ -d "$NODES_DIR/ComfyUI_IPAdapter_plus" ]; then
    echo "[跳过] ComfyUI_IPAdapter_plus 已存在"
else
    git clone --depth 1 https://github.com/cubiq/ComfyUI_IPAdapter_plus.git "$NODES_DIR/ComfyUI_IPAdapter_plus"
    echo "[OK] IP-Adapter 节点安装完成"
fi

# ---------- 5. 下载模型 ----------
echo ""
echo "[5/5] 下载模型（SD1.5 + IP-Adapter Plus，约 7GB）..."
python3 "$PROJECT_ROOT/scripts/download_models.py" --comfyui-dir "$PROJECT_ROOT/ComfyUI" --type sd15

# ---------- 完成 ----------
echo ""
echo "=============================================="
echo "  安装完成！"
echo "  启动方式: 运行 scripts/start_linux.sh"
echo "  或: python3 ComfyUI/main.py"
echo "  浏览器访问: http://127.0.0.1:8188"
echo "=============================================="
