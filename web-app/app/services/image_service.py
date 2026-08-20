"""调用阿里云百炼 wan2.7 图像生成接口 + AI Agent 增强。

核心策略：预合成方案
  1. 用 VLM 检测参考图中商品位置 (bbox)
  2. 手动将商品贴图到 bbox 区域（预合成）
  3. 单张合成图 + bbox_list 调用模型，让模型做光影融合
  4. 后处理：bbox 外用原图覆盖，100% 保持布局
"""

import base64
import time
import urllib.request
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import requests
from PIL import Image

from app.core.config import settings
from app.services import agent_service

API_URL = "https://dashscope.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation"
IMAGE_MIME = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
}

# 进度节点：0 -> 读取图片 -> 发起请求 -> 等待响应 -> 保存结果 -> 100
ProgressCallback = Optional[Callable[[int], None]]


class ImageGenerateError(Exception):
    pass


def _to_data_uri(image_path: str) -> str:
    path = Path(image_path)
    mime = IMAGE_MIME.get(path.suffix.lower(), "image/jpeg")
    data = base64.b64encode(path.read_bytes()).decode()
    return f"data:{mime};base64,{data}"


def _remove_white_bg(img: Image.Image, threshold: int = 230) -> Image.Image:
    """去除商品白底：将接近白色的像素设为透明，保留商品本身的浅色。"""
    rgba = img.convert("RGBA")
    arr = np.array(rgba)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    white_mask = (r > threshold) & (g > threshold) & (b > threshold) & (np.abs(r.astype(int) - g) < 15) & (np.abs(g.astype(int) - b) < 15)
    arr[white_mask, 3] = 0
    return Image.fromarray(arr)


def _pre_composite(ref_path: str, product_path: str, bbox: list) -> str:
    """预合成：将商品贴图到参考图的 bbox 区域，返回合成图路径。"""
    ref_img = Image.open(ref_path).convert("RGB")
    product_img = Image.open(product_path)

    x1, y1, x2, y2 = bbox
    target_w = x2 - x1
    target_h = y2 - y1

    # 去除白底
    product_rgba = _remove_white_bg(product_img)

    # 等比缩放商品到 bbox 大小，使用 0.9 系数让商品占满 90% bbox
    pw, ph = product_rgba.size
    scale = min(target_w / pw, target_h / ph) * 0.92
    new_w, new_h = max(1, int(pw * scale)), max(1, int(ph * scale))
    product_resized = product_rgba.resize((new_w, new_h), Image.LANCZOS)

    # 居中贴到 bbox 区域
    paste_x = x1 + (target_w - new_w) // 2
    paste_y = y1 + (target_h - new_h) // 2

    composite = ref_img.copy()
    composite.paste(product_resized, (paste_x, paste_y), product_resized)

    import tempfile
    tmp_dir = Path(tempfile.gettempdir())
    tmp_path = tmp_dir / f"composite_{int(time.time()*1000)}.png"
    composite.save(str(tmp_path))
    print(f"[composite] 预合成完成: {tmp_path}, 商品 {new_w}x{new_h}, 粘贴至 ({paste_x},{paste_y})")
    return str(tmp_path)


PRODUCT_SCALE_MAP = {
    "closeup": "商品作为画面主体，占据画面中心约70%面积，特写镜头，聚焦商品细节",
    "medium": "商品适中比例，占据画面中心约45%面积，四周留有足够空间展示环境氛围",
    "full": "商品全景展示，占据画面约25%面积，完整展示商品与周围环境的协调关系",
}


def _build_scale_instruction(
    product_scale: str, ref_path: str, product_path: str
) -> str:
    """根据 product_scale 构建商品构图指令。

    - closeup / medium / full：直接用预设模板
    - auto：调用 Agent 分析，返回 closeup/medium/full 后再映射为预设指令
    - Agent 失败或关闭：回退到 medium 默认模板
    """
    scale_key = product_scale

    if product_scale == "auto" and settings.enable_scale_agent:
        try:
            recommended = agent_service.recommend_scale(ref_path, product_path)
            if recommended and recommended in PRODUCT_SCALE_MAP:
                scale_key = recommended
                print(f"[agent] 比例推荐: auto -> {scale_key}")
            else:
                print("[agent] 比例推荐无结果，使用默认 medium")
                scale_key = "medium"
        except Exception as exc:
            print(f"[agent] 比例推荐 Agent 失败，使用默认 medium: {exc}")
            scale_key = "medium"

    instruction = PRODUCT_SCALE_MAP.get(scale_key, PRODUCT_SCALE_MAP["medium"])
    print(f"[agent] 商品比例指令: {product_scale} -> {scale_key} -> {instruction[:60]}")
    return instruction


def _compute_bbox_list(
    product_scale: str, ref_path: str
) -> Optional[list]:
    """计算 bbox_list（边界框列表），用于 API 交互式编辑模式。

    返回格式：[[], [[x1, y1, x2, y2]]]
    - 第一个 []：商品图（index 0）无需框选
    - 第二个 [[x1,y1,x2,y2]]：参考图（index 1）的商品区域框选

    坐标基于参考图实际像素尺寸。如果 Agent 检测失败，
    根据 product_scale 预设模板生成兜底坐标。
    """
    ref_img = Image.open(ref_path)
    W, H = ref_img.size
    print(f"[agent] 参考图尺寸: {W}x{H}")

    bbox = None

    if settings.enable_bbox_agent:
        try:
            detected = agent_service.detect_product_bbox(ref_path)
            if detected:
                px1 = int(W * detected["x1"] / 100)
                py1 = int(H * detected["y1"] / 100)
                px2 = int(W * detected["x2"] / 100)
                py2 = int(H * detected["y2"] / 100)
                bbox = [px1, py1, px2, py2]
                print(f"[agent] bbox Agent: 百分比[{detected['x1']:.1f}%,{detected['y1']:.1f}%,{detected['x2']:.1f}%,{detected['y2']:.1f}] -> 像素{bbox}")
        except Exception as exc:
            print(f"[agent] bbox Agent 异常，使用兜底: {exc}")

    if not bbox:
        bbox = _scale_to_bbox(product_scale, W, H)
        print(f"[agent] bbox 兜底: scale={product_scale} -> {bbox}")

    if bbox:
        return [[], [bbox]]
    return None


def _build_position_instruction(
    product_scale: str, ref_path: str, product_path: str
) -> str:
    """基于 bbox 检测结果构建精准的位置/比例描述，用于编辑模型 prompt。

    关键改进：使用 v2 接口分离"商品物理主体"与"光源/高光区域"，
    基于参考图主体 bbox 计算商品应占据的画面比例，避免光源干扰。
    同时检测商品白底图的主体 bbox，做参考图主体与商品主体的物理
    尺寸对比，确保替换后比例与原图基本一致。
    """
    from PIL import Image as PILImage

    ref_img = PILImage.open(ref_path)
    W, H = ref_img.size

    ref_subject = None
    ref_light = None
    has_light = False
    if settings.enable_bbox_agent:
        try:
            detected = agent_service.detect_product_bbox(ref_path)
            if detected:
                ref_subject = detected["subject"]
                ref_light = detected.get("light_source")
                has_light = detected.get("has_light", False)
        except Exception as exc:
            print(f"[agent] bbox Agent 异常: {exc}")

    if not ref_subject:
        scale_map = {
            "closeup": (35, 20, 65, 80),
            "medium": (28, 25, 72, 75),
            "full": (20, 20, 80, 80),
        }
        coords = scale_map.get(product_scale, scale_map["medium"])
        ref_subject = {"x1": float(coords[0]), "y1": float(coords[1]), "x2": float(coords[2]), "y2": float(coords[3])}

    x1, y1, x2, y2 = ref_subject["x1"], ref_subject["y1"], ref_subject["x2"], ref_subject["y2"]
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    bw = x2 - x1
    bh = y2 - y1

    if cx < 35:
        h_pos = "画面左侧"
    elif cx > 65:
        h_pos = "画面右侧"
    else:
        h_pos = "画面中央"
    if cy < 33:
        v_pos = "上方"
    elif cy > 67:
        v_pos = "下方"
    else:
        v_pos = "中部"

    pos_desc = f"{h_pos}{v_pos}"
    ratio = bw / max(bh, 1)
    area = (bw * bh) / 100.0

    product_aspect = None
    try:
        prod_img = PILImage.open(product_path)
        PW, PH = prod_img.size
        if PW and PH:
            product_aspect = PW / PH
    except Exception:
        pass

    light_note = ""
    if has_light and ref_light:
        lx1, ly1, lx2, ly2 = ref_light["x1"], ref_light["y1"], ref_light["x2"], ref_light["y2"]
        light_w = lx2 - lx1
        light_h = ly2 - ly1
        light_note = (
            f"注意：参考图商品内部有可见光源（约占画面{light_w*light_h/100:.0f}%），"
            f"新商品如无光源请保留该光晕位置或生成柔和内透光效果。"
        )

    scale_compare = ""
    if product_aspect:
        ref_aspect = bw / max(bh, 0.1)
        if abs(product_aspect - ref_aspect) > 0.3:
            if product_aspect > ref_aspect:
                scale_compare = (
                    f"商品图宽高比({product_aspect:.2f}) 比参考图主体({ref_aspect:.2f}) 更宽，"
                    f"请按参考图比例缩放展示商品宽度，避免商品过宽导致比例失衡。"
                )
            else:
                scale_compare = (
                    f"商品图宽高比({product_aspect:.2f}) 比参考图主体({ref_aspect:.2f}) 更窄，"
                    f"请按参考图比例缩放展示商品高度，避免商品过高。"
                )

    instruction = (
        f"商品主体位置：{pos_desc}（画面水平{cx:.0f}%、垂直{cy:.0f}%位置）。"
        f"商品主体物理大小：宽约画面{bw:.0f}%、高约画面{bh:.0f}%，"
        f"宽高比{ratio:.2f}:1，占画面约{area:.0f}%。"
        + (f" {scale_compare}" if scale_compare else "")
        + (f" {light_note}" if light_note else "")
        + " 重要：以上尺寸是商品物理主体（不含光源/光晕），新商品替换时按此物理尺寸放置。"
    )
    print(f"[agent] 位置指令: {instruction}")
    return instruction


def _scale_to_bbox(product_scale: str, W: int, H: int) -> list:
    """根据 product_scale 生成兜底 bbox（基于中心区域）。"""
    scale_map = {
        "closeup": (35, 20, 65, 80),
        "medium": (28, 25, 72, 75),
        "full": (20, 20, 80, 80),
    }
    coords = scale_map.get(product_scale, scale_map["medium"])
    return [int(W * coords[0] / 100), int(H * coords[1] / 100),
            int(W * coords[2] / 100), int(H * coords[3] / 100)]


def _expand_bbox(bbox: list, W: int, H: int, expand_ratio: float = 0.5) -> list:
    """扩展 bbox 四周各 expand_ratio（0.5=50%），钳制在图像边界内。"""
    x1, y1, x2, y2 = bbox
    bw = x2 - x1
    bh = y2 - y1
    pad_x = int(bw * expand_ratio)
    pad_y = int(bh * expand_ratio)
    return [
        max(0, x1 - pad_x),
        max(0, y1 - pad_y),
        min(W, x2 + pad_x),
        min(H, y2 + pad_y),
    ]


def _call_generation_once(
    image_path: str,
    prompt: str,
    bbox_list: Optional[list] = None,
    report: Callable[[int], None] = None,
) -> Path:
    """单次调用生成接口（单张合成图），返回结果图路径。"""
    parameters = {
        "size": settings.output_size,
        "n": 1,
        "watermark": False,
    }
    if bbox_list:
        parameters["bbox_list"] = bbox_list

    payload = {
        "model": settings.generation_model,
        "input": {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"image": _to_data_uri(image_path)},
                        {"text": prompt},
                    ],
                }
            ]
        },
        "parameters": parameters,
    }

    if report:
        report(40)
    resp = requests.post(
        API_URL,
        json=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {settings.dashscope_api_key}",
        },
        timeout=180,
    )
    if report:
        report(80)

    if resp.status_code != 200:
        try:
            err = resp.json()
        except Exception:
            err = {}
        raise ImageGenerateError(
            f"生成失败（HTTP {resp.status_code}）: {err.get('message') or err.get('code') or resp.text[:200]}"
        )

    data = resp.json()
    try:
        content = data["output"]["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        raise ImageGenerateError(f"生成失败: 响应格式异常 {str(data)[:300]}")

    image_item = next((item.get("image") for item in content if item.get("image")), None)
    if not image_item:
        raise ImageGenerateError("生成失败: 响应中没有返回图片")

    result_path = settings.result_dir / f"{int(time.time() * 1000)}.png"
    if image_item.startswith("data:"):
        result_path.write_bytes(base64.b64decode(image_item.split(",", 1)[-1]))
    else:
        urllib.request.urlretrieve(image_item, result_path)
    return result_path


def generate_image(
    ref_path: str,
    product_path: str,
    prompt: str,
    product_scale: str = "auto",
    progress_callback: ProgressCallback = None,
) -> Path:
    def report(progress: int):
        if progress_callback:
            progress_callback(progress)

    report(2)
    ref_img = Image.open(ref_path)
    W, H = ref_img.size

    # ---- Step 1: 检测 bbox ----
    raw_bbox = None
    if settings.enable_bbox_agent:
        try:
            detected = agent_service.detect_product_bbox(ref_path)
            if detected:
                subject = detected["subject"]
                raw_bbox = [
                    int(subject["x1"] / 100.0 * W),
                    int(subject["y1"] / 100.0 * H),
                    int(subject["x2"] / 100.0 * W),
                    int(subject["y2"] / 100.0 * H),
                ]
                print(f"[agent] bbox 检测: {raw_bbox}")
        except Exception as exc:
            print(f"[agent] bbox Agent 异常: {exc}")

    if not raw_bbox:
        raw_bbox = _scale_to_bbox(product_scale, W, H)
        print(f"[agent] 使用 scale 兜底 bbox: {raw_bbox}")

    # ---- Step 2: 预合成（手动贴图到正确位置）----
    report(5)
    composite_path = _pre_composite(ref_path, product_path, raw_bbox)

    # ---- Step 3: 光照分析 ----
    lighting_hint = ""
    if settings.enable_lighting_agent:
        report(8)
        lighting_hint = agent_service.analyze_lighting_compact(ref_path)
        if lighting_hint:
            print(f"[agent] 光照压缩: {lighting_hint}")

    # ---- Step 4: 构建 prompt ----
    report(10)

    scale_instruction = _build_scale_instruction(product_scale, ref_path, product_path)
    position_instruction = _build_position_instruction(product_scale, ref_path, product_path)

    core_instruction = (
        "这是一张已合成的电商图片，新商品已经被放置在场景中。"
        "请保持新商品的外观、颜色、细节、形状和位置不变，"
        "仅调整商品的光照、阴影和边缘融合，让商品看起来自然融入场景。"
        "背景、家具和其他物品保持原样，布局不要发生改变。"
    )

    user_prompt = prompt.strip() if prompt else ""
    parts = [core_instruction, scale_instruction, position_instruction]
    if user_prompt:
        parts.append(f"用户要求：{user_prompt}")
    if lighting_hint:
        parts.append(f"光照参考：{lighting_hint}")

    final_prompt = "。".join(parts)
    print(f"[prompt] ({len(final_prompt)} 字): {final_prompt[:200]}...")

    # ---- Step 5: 调用 API（单张合成图）----
    report(15)

    try:
        result = _call_generation_once(composite_path, final_prompt, None, None)
        report(90)
        print(f"[generate] 模型生成完成: {result}")
    except ImageGenerateError:
        raise

    # ---- Step 6: 后处理：布局保护 ----
    report(95)
    gen_img = Image.open(str(result)).convert("RGB")
    if gen_img.size != ref_img.size:
        gen_img = gen_img.resize(ref_img.size, Image.LANCZOS)

    expanded_bbox = _expand_bbox(raw_bbox, W, H, expand_ratio=0.30)
    ex1, ey1, ex2, ey2 = expanded_bbox

    final_img = ref_img.convert("RGB").copy()
    final_img.paste(gen_img.crop((ex1, ey1, ex2, ey2)), (ex1, ey1))

    result_path = settings.result_dir / f"{int(time.time() * 1000)}.png"
    final_img.save(str(result_path))
    print(f"[composite] 布局保护完成，保存至: {result_path}")

    report(100)
    return Path(str(result_path))
