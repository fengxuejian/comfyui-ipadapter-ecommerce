# 电商商品图生成实战指南

本文档演示如何用本环境实现类似"AI 主图/详情图一键同款"的效果：**给一张参考图 + 一张商品白底图，生成风格一致的电商主图。**

## 使用前准备

1. 完成安装（见 [README](../README.md) 快速开始）
2. 启动 ComfyUI，浏览器打开 http://127.0.0.1:8188
3. 从 `ComfyUI/custom_nodes/ComfyUI_IPAdapter_plus/examples/` 导入 `ipadapter_sd15.json` 或 `ipadapter_style_composition_sd15.json`

## 场景一：竞品主图"一键同款"

适合：看到竞品主图好看，想给自己商品生成同风格的主图。

**步骤**

1. **加载工作流**：页面右上角 Load → 选择 `ipadapter_style_composition_sd15.json`
2. **参考图**（Style / Composition 输入）：上传竞品主图
3. **正面提示词**：描述自己的商品，例如
   ```
   a bottle of green glass perfume, professional ecommerce product photo,
   soft studio lighting, clean composition, high quality, 8k
   ```
4. **负面提示词**：`text, watermark, logo, lowres, blurry, jpeg artifacts`
5. **生成参数**：steps 25, CFG 7, 尺寸 768×768
6. 点击 **Queue Prompt** 生成

**效果调优**

| 问题 | 调整 |
| --- | --- |
| 风格不够像 | IPAdapter weight 提高到 0.9~1.0 |
| 商品走形/变色 | 降低 weight 到 0.5~0.6；开启第二参考图（商品白底图） |
| 构图不像 | 把参考图接入 Composition 输入（而非 Style） |
| 背景太花 | 负面词加 `cluttered background`，或用纯色背景提示词 |

## 场景二：白底商品图换场景背景

适合：已有白底商品图，想要场景化主图（放桌面、室内、户外等）。

**做法一：IP-Adapter 风格迁移（推荐）**

- 参考图选择一张目标场景图（如"原木桌面+咖啡杯+晨光"的场景照）
- 正面提示词描述场景，如
  ```
  wooden desk with coffee cup and morning light, product on the desk,
  warm tones, professional product photography
  ```
- IPAdapter 使用 `style transfer` 权重类型

**做法二：商品抠图合成（进阶）**

1. 用 ComfyUI 内置 `Image Remove Background` 节点抠出白底图商品
2. 生成纯场景图（不包含商品）
3. 用 `Image Composite` 节点将商品合成进场景，必要时加阴影

## 场景三：批量生成同风格多 SKU 图

1. 将同一张参考图与多张商品图放入固定文件夹
2. 在 ComfyUI 的 Load Image 节点上选择 **批量模式**（Batch）
3. 一次性 Queue 即可批量出图

> 提示：批量前先单张验证 prompt 与参数，避免浪费算力。

## 提示词模板库（电商主图）

```text
# 通用
{商品英文描述}, professional ecommerce product photo,
{背景描述}, {光线描述}, clean composition, high quality, 8k

# 背景参考
- 原木桌面: wooden table texture, warm ambient
- 纯色渐变: soft gradient background, pastel color
- 户外自然: outdoor natural light, green leaves bokeh
- 极简留白: minimalist, lots of negative space
```

## 常见问题

**Q: 找不到 IP-Adapter 节点？**
A: 确认 `ComfyUI/custom_nodes/ComfyUI_IPAdapter_plus` 存在且 ComfyUI 是最新版；重启 ComfyUI 后刷新页面。

**Q: 生成结果与参考图完全不像？**
A: 检查 CLIP 视觉编码器是否已放入 `models/clip_vision/`，且 IPAdapter 节点加载了正确的编码器。

**Q: 出图很慢？**
A: 本地推理速度取决于显卡。可用 `--lowvram` 启动，或降低分辨率、减少步数。

**Q: 商品细节（文字/包装）被改？**
A: 提高 Checkpoint 中商品语义权重：在提示词里更具体描述商品，降低 IPAdapter weight，或使用 ControlNet 的 Canny/Depth 约束商品结构。
