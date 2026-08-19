# ComfyUI + IP-Adapter 电商商品图生成环境

一键搭建 **ComfyUI + IP-Adapter** 的本地 AI 商品图生成环境，面向电商场景：上传一张**参考图**（竞品主图/详情图）和一张**商品白底图**，即可生成风格一致的电商主图 / 详情图（类似 zxaixueyuan.com 的"一键同款"效果）。

> IP-Adapter 是腾讯开源的图像提示适配器，可将参考图的**风格 / 内容**迁移到生成结果中，是搭建"参考图同款"类工具的核心技术。本项目使用 ComfyUI 的官方参考实现 [ComfyUI_IPAdapter_plus](https://github.com/cubiq/ComfyUI_IPAdapter_plus)。

## 功能特性

- ✅ 一键脚本安装 ComfyUI + IP-Adapter 节点（Windows / Linux）
- ✅ 自动下载 IP-Adapter 模型与 CLIP 视觉编码器（支持 SD1.5 / SDXL）
- ✅ 开箱即用的电商主图 / 详情图生成流程说明
- ✅ 可选 Docker 部署（Linux + NVIDIA GPU）
- ✅ 全本地推理，数据不出机器

## 目录结构

```
comfyui-ipadapter-ecommerce/
├── README.md                      # 本文件
├── LICENSE
├── .gitignore
├── Dockerfile                     # Docker 镜像（Linux + NVIDIA GPU）
├── docker-compose.yml             # 一键容器化启动
├── scripts/
│   ├── setup_windows.ps1          # Windows 一键安装
│   ├── setup_linux.sh             # Linux / macOS 一键安装
│   ├── download_models.py         # 模型下载脚本（Python 标准库实现）
│   ├── start_windows.bat          # Windows 启动 ComfyUI
│   └── start_linux.sh             # Linux 启动 ComfyUI
├── workflows/
│   └── README.md                  # 工作流导入与电商主图生成流程
├── models/
│   └── README.md                  # 模型存放目录说明
└── docs/
    └── ecommerce-guide.md         # 电商商品图生成实战指南
```

## 环境要求

| 项目 | 要求 |
| --- | --- |
| 系统 | Windows 10/11、Linux（macOS 亦可，需自行调整） |
| GPU | NVIDIA 显卡，显存建议 ≥ 8GB（SD1.5 最低 6GB，SDXL 建议 12GB+） |
| 工具 | Git、Python 3.10+（安装时勾选 "Add to PATH"） |

> 没有 NVIDIA GPU 也可 CPU 运行，但生成速度会非常慢（单张可能数分钟）。

## 快速开始

### Windows

```powershell
# 以管理员权限打开 PowerShell，先允许脚本执行（仅当前用户）
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned

# 进入项目 scripts 目录后执行一键安装
cd scripts
.\setup_windows.ps1
```

安装完成后：

```powershell
# 启动 ComfyUI（首次启动会自动下载少量前端资源）
.\start_windows.bat
```

浏览器打开 http://127.0.0.1:8188 即可使用。

### Linux / macOS

```bash
chmod +x scripts/*.sh
./scripts/setup_linux.sh
./scripts/start_linux.sh
```

### Docker（Linux + NVIDIA GPU）

```bash
docker compose up -d --build
# 打开 http://localhost:8188
```

## 模型清单

安装脚本默认下载 **SD1.5 + IP-Adapter Plus (SD1.5)** 组合（体积小、对显存友好）；如需 SDXL 可运行下载脚本指定：

```bash
# Windows
python download_models.py --type sdxl

# Linux
python3 download_models.py --type sdxl
```

| 模型 | 用途 | 体积 |
| --- | --- | --- |
| `v1-5-pruned-emaonly.safetensors` | SD1.5 基础模型（checkpoint） | ~4GB |
| `sd_xl_base_1.0.safetensors` | SDXL 基础模型（checkpoint，可选） | ~6.9GB |
| `ip-adapter-plus_sd15.safetensors` | IP-Adapter Plus（SD1.5，风格迁移主力） | ~700MB |
| `ip-adapter-plus_sdxl_vit-h.safetensors` | IP-Adapter Plus（SDXL，可选） | ~700MB |
| `CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors` | CLIP 视觉编码器（IP-Adapter 必需） | ~2.5GB |

模型下载源：HuggingFace [`h94/IP-Adapter`](https://huggingface.co/h94/IP-Adapter)（官方仓库）。

## 快速体验：电商主图"一键同款"

1. 打开 ComfyUI 页面，先加载一个 IP-Adapter 工作流（从 [`ComfyUI_IPAdapter_plus/examples`](https://github.com/cubiq/ComfyUI_IPAdapter_plus/tree/main/examples) 下载，或参考 [workflows/README.md](workflows/README.md)）
2. **参考图**：上传你想要模仿的竞品主图 / 详情图
3. **商品图**：上传你自己的白底商品图
4. 设置 IP-Adapter 节点 `weight`（建议 0.6~0.9），点击生成

详细步骤与节点搭配见 [docs/ecommerce-guide.md](docs/ecommerce-guide.md)。

## 常见问题

**Q: 生成图与参考图风格不像？**
A: 适当提高 IP-Adapter 的 `weight`（0.8~1.0），或将 `weight_type` 切换为 `linear` / `style transfer`；同时增加采样步数。

**Q: 显存不足（OOM）？**
A: 使用 SD1.5 组合，降低分辨率（如 512×512），或在 ComfyUI 启动参数中加 `--lowvram`。

**Q: 节点加载失败？**
A: IP-Adapter 节点要求最新版 ComfyUI，请 `git pull` 更新 ComfyUI 后再重启。

## 参考项目

- [ComfyUI](https://github.com/comfyanonymous/ComfyUI) - 开源节点式 AI 图像生成引擎
- [IP-Adapter](https://github.com/tencent-ailab/IP-Adapter) - 腾讯开源，图像提示适配器
- [ComfyUI_IPAdapter_plus](https://github.com/cubiq/ComfyUI_IPAdapter_plus) - IP-Adapter 的 ComfyUI 参考实现

## License

[MIT](LICENSE)
