# -*- coding: utf-8 -*-
"""
ComfyUI + IP-Adapter 模型下载脚本（仅用 Python 标准库，无第三方依赖）

用法:
    python download_models.py --comfyui-dir <ComfyUI根目录> --type sd15|sdxl|all

示例:
    python download_models.py --type sd15   # 下载 SD1.5 + IP-Adapter Plus (SD1.5)
    python download_models.py --type sdxl   # 下载 SDXL + IP-Adapter Plus (SDXL)
    python download_models.py --type all    # 全部下载（体积很大）

下载源: HuggingFace 官方仓库 h94/IP-Adapter
"""

import argparse
import os
import sys
import urllib.request
import urllib.error

# (相对路径, 保存文件名, 下载URL, 说明)
MODELS_SD15 = [
    ("checkpoints", "v1-5-pruned-emaonly.safetensors",
     "https://huggingface.co/runwayml/stable-diffusion-v1-5/resolve/main/v1-5-pruned-emaonly.safetensors",
     "SD1.5 基础模型 (~4GB)"),
    ("ipadapter", "ip-adapter-plus_sd15.safetensors",
     "https://huggingface.co/h94/IP-Adapter/resolve/main/models/ip-adapter-plus_sd15.safetensors",
     "IP-Adapter Plus SD1.5 (~700MB)"),
]

MODELS_SDXL = [
    ("checkpoints", "sd_xl_base_1.0.safetensors",
     "https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/resolve/main/sd_xl_base_1.0.safetensors",
     "SDXL 基础模型 (~6.9GB)"),
    ("ipadapter", "ip-adapter-plus_sdxl_vit-h.safetensors",
     "https://huggingface.co/h94/IP-Adapter/resolve/main/sdxl_models/ip-adapter-plus_sdxl_vit-h.safetensors",
     "IP-Adapter Plus SDXL (~700MB)"),
]

# CLIP 视觉编码器为必需依赖（IP-Adapter 用它编码参考图）
CLIP_VIT_H = (
    "clip_vision", "CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors",
    "https://huggingface.co/h94/IP-Adapter/resolve/main/models/image_encoder/model.safetensors",
    "CLIP ViT-H 视觉编码器 (~2.5GB，IP-Adapter 必需)",
)


def _download(url: str, dest: str, desc: str) -> None:
    """带进度条下载"""
    if os.path.exists(dest):
        size = os.path.getsize(dest) / (1024 ** 3)
        print(f"[跳过] {os.path.basename(dest)} 已存在 ({size:.2f} GB)")
        return

    print(f"[下载] {desc} -> {dest}")
    os.makedirs(os.path.dirname(dest), exist_ok=True)

    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req) as resp, open(dest, "wb") as f:
            total = int(resp.headers.get("Content-Length", 0))
            done = 0
            while True:
                chunk = resp.read(1024 * 1024)  # 1MB
                if not chunk:
                    break
                f.write(chunk)
                done += len(chunk)
                if total:
                    pct = done / total * 100
                    print(f"\r   {pct:5.1f}% ({done / 1024 ** 3:.2f} / {total / 1024 ** 3:.2f} GB)",
                          end="", flush=True)
        print("\n[完成] " + os.path.basename(dest))
    except urllib.error.URLError as e:
        print(f"[失败] {url}: {e}", file=sys.stderr)
        if os.path.exists(dest):
            os.remove(dest)  # 删除不完整文件
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description="下载 ComfyUI + IP-Adapter 所需模型")
    parser.add_argument("--comfyui-dir", default=None,
                        help="ComfyUI 根目录（默认自动寻找项目下的 ComfyUI 目录）")
    parser.add_argument("--type", choices=["sd15", "sdxl", "all"], default="sd15",
                        help="下载类型: sd15 (默认) / sdxl / all")
    args = parser.parse_args()

    # 确定 ComfyUI 根目录
    comfy_dir = args.comfyui_dir
    if not comfy_dir:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        comfy_dir = os.path.abspath(os.path.join(script_dir, "..", "ComfyUI"))
    if not os.path.isdir(comfy_dir):
        print(f"[错误] 未找到 ComfyUI 目录: {comfy_dir}\n"
              f"       请先运行 setup_windows.ps1 / setup_linux.sh 安装 ComfyUI，"
              f"或用 --comfyui-dir 指定目录。", file=sys.stderr)
        raise SystemExit(1)

    tasks = []
    if args.type in ("sd15", "all"):
        tasks += MODELS_SD15
    if args.type in ("sdxl", "all"):
        tasks += MODELS_SDXL

    # 将模型列表与公共依赖(CLIP)合并，CLIP 仅下载一次
    seen = set()
    for rel_dir, name, url, desc in tasks + [CLIP_VIT_H]:
        dest = os.path.join(comfy_dir, "models", rel_dir, name)
        if name in seen:
            continue
        seen.add(name)
        _download(url, dest, desc)

    print("\n全部模型下载完成！")
    print("提示: 下载的模型保存在 " + os.path.join(comfy_dir, "models"))


if __name__ == "__main__":
    main()
