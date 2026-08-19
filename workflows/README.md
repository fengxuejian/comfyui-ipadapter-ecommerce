# 工作流（Workflow）

ComfyUI 的工作流是 JSON 文件，可通过页面右上角的 **Load** 按钮导入。

## 获取现成工作流

IP-Adapter 官方节点仓库提供了覆盖全部功能的示例工作流，位于：

- GitHub: [`cubiq/ComfyUI_IPAdapter_plus/examples`](https://github.com/cubiq/ComfyUI_IPAdapter_plus/tree/main/examples)
- 已克隆到本地时：`ComfyUI/custom_nodes/ComfyUI_IPAdapter_plus/examples/`

建议优先使用的示例：

| 文件 | 用途 |
| --- | --- |
| `ipadapter_sd15.json` | SD1.5 基础用法（参考图风格迁移） |
| `ipadapter_sdxl.json` | SDXL 基础用法 |
| `ipadapter_style_composition_sd15.json` | **风格 + 构图分离控制**（电商主图推荐） |
| `ipadapter_style_composition_sdxl.json` | SDXL 版风格 + 构图分离控制 |

## 电商主图"一键同款"节点搭配（SD1.5 为例）

核心链路：

```
Load Checkpoint (v1-5-pruned-emaonly)
      │
      ├── Positive Prompt ──┐
      │                     ├──> KSampler ──> VAE Decode ──> Save Image
      └── IPAdapter Plus ───┘      │
              ▲                    └── Latent (Empty Latent Image)
              │
   IPAdapter Unified Loader
      ├── CLIP Vision Loader (CLIP-ViT-H-14-laion2B-s32B-b79K)
      ├── Load Image (参考图: 竞品主图/详情图)
      └── weight = 0.7 ~ 0.9
```

关键参数建议：

- **IPAdapter 节点 weight**：0.6~0.9 效果较好，过高会导致画面生硬
- **weight_type**：`style transfer`（只迁风格）/ `linear`（风格+内容均衡）
- **采样步数**：SD1.5 建议 20~30 步
- **CFG**：6~8

> 想精确控制"构图沿用参考图、商品换成自己的"时，可使用 `ipadapter_style_composition_sd15.json`，把参考图分别接入 Style 和 Composition 两个入口。

## 进阶：商品白底图抠图 + 场景融合

若商品是白底图，可再加一条链路实现"抠出商品 → 融合进参考图场景"：

```
Load Image (商品白底图) ──> Image Remove Background (ComfyUI 内置节点)
                                   │
                                   └──> 与生成结果做 Image Composite (可选)
```

更推荐的做法：把商品白底图作为 IP-Adapter 的**第二个参考图**（多参考图输入），让模型保留商品主体特征，仅重绘背景风格。
