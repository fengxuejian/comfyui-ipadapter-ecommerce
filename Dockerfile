# ComfyUI + IP-Adapter Docker 镜像
# 适用于 Linux + NVIDIA GPU（需安装 nvidia-container-toolkit）
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
        git \
        libgl1 \
        libglib2.0-0 \
        curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 克隆 ComfyUI 与 IP-Adapter 节点
RUN git clone --depth 1 https://github.com/comfyanonymous/ComfyUI.git /app/ComfyUI \
    && git clone --depth 1 https://github.com/cubiq/ComfyUI_IPAdapter_plus.git \
       /app/ComfyUI/custom_nodes/ComfyUI_IPAdapter_plus

# 安装依赖
WORKDIR /app/ComfyUI
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# 模型目录（通过 volume 挂载宿主机模型，避免镜像过大）
RUN mkdir -p /app/ComfyUI/models/checkpoints \
             /app/ComfyUI/models/ipadapter \
             /app/ComfyUI/models/clip_vision

EXPOSE 8188

# 使用宿主机的模型目录: -v /path/to/models:/app/ComfyUI/models
# 下载脚本用法(宿主内): python3 scripts/download_models.py --comfyui-dir <models父目录>
CMD ["python", "main.py", "--listen", "0.0.0.0"]
