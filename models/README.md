# 模型目录说明

运行 `setup_windows.ps1` / `setup_linux.sh` 后，模型会自动下载到 **`ComfyUI/models/`** 下（不在本仓库内）。

```
ComfyUI/models/
├── checkpoints/      # 基础模型（SD1.5 / SDXL）
├── ipadapter/        # IP-Adapter 适配器模型
├── clip_vision/      # CLIP 视觉编码器（IP-Adapter 必需）
└── loras/            # （可选）LoRA 微调模型
```

| 目录 | 文件 | 说明 |
| --- | --- | --- |
| checkpoints | `v1-5-pruned-emaonly.safetensors` | SD1.5 基础模型 |
| checkpoints | `sd_xl_base_1.0.safetensors` | SDXL 基础模型（可选，需手动 `--type sdxl`） |
| ipadapter | `ip-adapter-plus_sd15.safetensors` | IP-Adapter Plus（SD1.5） |
| ipadapter | `ip-adapter-plus_sdxl_vit-h.safetensors` | IP-Adapter Plus（SDXL，可选） |
| clip_vision | `CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors` | CLIP ViT-H 编码器 |

## 手动下载

脚本使用 Python 标准库实现，也可手动用浏览器下载：

```bash
# SD1.5 checkpoint (~4GB)
https://huggingface.co/runwayml/stable-diffusion-v1-5/resolve/main/v1-5-pruned-emaonly.safetensors

# IP-Adapter Plus SD1.5 (~700MB)
https://huggingface.co/h94/IP-Adapter/resolve/main/models/ip-adapter-plus_sd15.safetensors

# CLIP ViT-H 编码器 (~2.5GB)，下载后重命名为 CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors
https://huggingface.co/h94/IP-Adapter/resolve/main/models/image_encoder/model.safetensors
```

## 使用其他模型

- **其他基础模型**（如 JuggernautXL、Realistic Vision 等）：放入 `checkpoints/` 即可
- **SDXL 用 IP-Adapter**：`--type sdxl` 下载，放入对应目录
- **更多 IP-Adapter 变体**：见 [h94/IP-Adapter](https://huggingface.co/h94/IP-Adapter)（faceid、light、composition 等）
