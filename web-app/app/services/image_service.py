"""调用阿里云百炼 wan2.7 图像生成接口 + AI Agent 增强。

核心策略：预合成方案
  1. 用 VLM 检测参考图中商品位置 (bbox)
  2. 手动将商品贴图到 bbox 区域（预合成）
  3. 单张合成图 + bbox_list 调用模型，让模型做光影融合
  4. 后处理：bbox 外用原图覆盖，100% 保持布局
"""

import base64
import logging
import time
import urllib.request
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import requests
from PIL import Image

from app.core.config import settings
from app.services import agent_service

# 模块级 logger：项目原本只用 print，这里独立配置一个 StreamHandler，
# 保证 logger.info 能直接输出到服务终端（不改变其他 print 行为）
logger = logging.getLogger("app.image_service")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("[%(name)s] %(levelname)s: %(message)s"))
    logger.addHandler(_handler)
logger.setLevel(logging.INFO)
logger.propagate = False

# 通用空间与摄影常识约束：每次生成时无条件追加到最终 prompt，
# 确保即使 VLM 未描述到位，模型也遵守基础的空间比例与摄影逻辑
SPATIAL_COMMON_SENSE_PROMPT = """【通用空间与摄影常识约束（必须严格遵守）】
1. 透视与空间：遵循近大远小、近实远虚的基本透视规律，商品必须真实融入场景的三维空间，不能"贴"在画面上，也不能悬浮漂移；
2. 比例自然：商品与周围参照物（餐桌、层高、门、床、沙发等）的比例必须符合物理常识与人体尺度，不得违反直觉（如吊灯不应比餐桌还宽、台灯不应比人还高）；
3. 摄影常识：遵循真实摄影的光影逻辑（光源方向、色温、阴影投射方向、环境漫反射），景深与镜头焦距应与场景一致，画面不得出现违反物理的光照矛盾；
4. 空间层次：商品应处于合理的空间层级，与前景、中景、背景物体保持正确的遮挡与距离关系，悬挂物下方应有合理空间，地面物体应脚踏实地；
5. 透视一致性：商品的各个部件（吊绳、灯罩、支架、底座等）的透视角度与收缩必须与场景视角一致，不得出现反透视、畸形拉伸等异常。"""

# 模拟拍摄参数：每次生成时无条件追加，统一画面风格（机身/焦段/光圈/分辨率/胶片滤镜）
CAMERA_PROFILE_PROMPT = """【模拟拍摄参数（必须严格遵守）】
模拟相机配置：佳能 EOS 5D Mark IV（5D4）机身 + EF 50mm f1.8 定焦镜头。
1. 焦段与透视：50mm 标准焦段，透视关系自然、接近人眼视角，不得出现广角畸变或长焦压缩感；
2. 光圈与景深：f1.8 大光圈，主体清晰锐利，背景呈柔和浅景深虚化，焦外散景自然无生硬边缘；
3. 画质：8K 超高清分辨率，细节丰富、边缘锐利，画面干净无噪点、无摩尔纹；
4. 色彩风格：富士 Classic Chrome（CC）胶片滤镜——低饱和、柔和对比，高光带暖调、阴影偏冷青，轻微胶片颗粒质感，色彩过渡自然；
5. 曝光与动态范围：曝光准确，高光不过曝、阴影保留细节，整体观感如真实单反直出。"""

# 固定尺寸锚点：每次生成无条件追加，用固定参照物比例约束商品尺寸，
# 避免 VLM 每次随机估算锚点导致比例漂移（如餐桌 1/3 变成 1/2）
DIMENSION_ANCHOR_PROMPT = """【尺寸锚点固定规则（必须严格遵守，优先级最高）】
以下为固定参照物比例锚点，无论场景如何，新商品尺寸不得偏离以下范围：
1. 商品主体占画面宽度比例：**8%~15%**（悬挂类灯具取 8%~12%，落地类取 10%~15%）；
2. 悬挂类商品（吊灯、吸顶灯等）：灯体横向宽度 **≤ 下方台面/桌面宽度的 1/3**；
3. 悬挂高度：灯体底部与下方台面的垂直距离 **≥ 60cm**（或 ≥ 1.5 倍灯体高度）；
4. 商品主体高度 **≤ 所在空间层高的 1/4**；
5. 若场景中无任何参照物，按第 1 条画面占比锚点执行；
6. 以上锚点与前后文任何描述冲突时，**以本规则为准**。"""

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


def _mask_out_region(img: Image.Image, bbox: list, blur_radius: int = 30) -> Image.Image:
    """将 bbox 区域模糊化处理，用于遮盖旧商品，避免其透过新商品显示。

    策略：对 bbox 区域做高斯模糊 + 边缘羽化，使该区域与背景自然过渡，
    模型在生成时会将该区域视为"待填充"区域。
    """
    from PIL import ImageFilter, ImageDraw
    x1, y1, x2, y2 = bbox
    result = img.copy()
    # 提取 bbox 区域并做重度模糊
    region = result.crop((x1, y1, x2, y2))
    blurred = region.filter(ImageFilter.GaussianBlur(radius=blur_radius))
    # 再做一次均值模糊，让颜色更平均
    for _ in range(2):
        blurred = blurred.filter(ImageFilter.GaussianBlur(radius=blur_radius // 2))
    result.paste(blurred, (x1, y1))
    return result


def _pre_composite(ref_path: str, product_path: str, bbox: list) -> str:
    """预合成：先遮盖旧商品，再将新商品贴图到 bbox 区域，返回合成图路径。"""
    ref_img = Image.open(ref_path).convert("RGB")
    product_img = Image.open(product_path)

    x1, y1, x2, y2 = bbox
    target_w = x2 - x1
    target_h = y2 - y1

    # Step 1: 遮盖旧商品区域（模糊处理），防止旧商品透过新商品显示
    composite = _mask_out_region(ref_img, bbox)

    # Step 2: 去除新商品白底
    product_rgba = _remove_white_bg(product_img)

    # Step 3: 等比缩放商品到 bbox 大小，使用 0.97 系数让商品几乎填满 bbox
    pw, ph = product_rgba.size
    scale = min(target_w / pw, target_h / ph) * 0.97
    new_w, new_h = max(1, int(pw * scale)), max(1, int(ph * scale))
    product_resized = product_rgba.resize((new_w, new_h), Image.LANCZOS)

    # Step 4: 居中贴到 bbox 区域
    paste_x = x1 + (target_w - new_w) // 2
    paste_y = y1 + (target_h - new_h) // 2

    composite.paste(product_resized, (paste_x, paste_y), product_resized)

    import tempfile
    tmp_dir = Path(tempfile.gettempdir())
    tmp_path = tmp_dir / f"composite_{int(time.time()*1000)}.png"
    composite.save(str(tmp_path))
    print(f"[composite] 预合成完成: {tmp_path}, 商品 {new_w}x{new_h}, 粘贴至 ({paste_x},{paste_y}), bbox={bbox}")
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
    image_paths: list,
    prompt: str,
    bbox_list: Optional[list] = None,
    report: Callable[[int], None] = None,
) -> Path:
    """调用生成接口，支持多张输入图（商品白底图+参考场景图），返回结果图路径。

    image_paths: [product_path, ref_path] 按顺序传入，bbox_list 与之对应：
      [[], [x1,y1,x2,y2]]  -> 第1张(商品)不编辑，第2张(场景)编辑框选区域
    """
    parameters = {
        "size": settings.output_size,
        "n": 1,
        "watermark": False,
    }
    if bbox_list:
        parameters["bbox_list"] = bbox_list

    # 构建 content：按顺序放图片，最后放文字 prompt
    content = []
    for img_path in image_paths:
        content.append({"image": _to_data_uri(img_path)})
    content.append({"text": prompt})

    payload = {
        "model": settings.generation_model,
        "input": {
            "messages": [
                {
                    "role": "user",
                    "content": content,
                }
            ]
        },
        "parameters": parameters,
    }

    print(f"[generate] 发送 {len(image_paths)} 张图片, bbox_list={bbox_list}")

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


def _validate_and_fix_bbox(bbox: list, W: int, H: int) -> list:
    """校验 VLM 检测的 bbox 是否合理，不合理则修正为中心区域兜底。

    判定规则：
    - 面积太小（< 8% 画面）：说明漏检了主体部件
    - 中心偏离（bbox 中点距画面中心 > 35% 画面宽度）：位置明显错误
    - 宽高比异常（>3:1 或 <1:3）：可能只框到了局部
    """
    x1, y1, x2, y2 = bbox
    bw = x2 - x1
    bh = y2 - y1
    area_ratio = (bw * bh) / (W * H)
    cx = (x1 + x2) / 2 / W
    cy = (y1 + y2) / 2 / H
    aspect = bw / max(bh, 1)

    issues = []
    if area_ratio < 0.08:
        issues.append(f"面积太小({area_ratio:.1%})")
    if abs(cx - 0.5) > 0.35:
        issues.append(f"水平偏移过大(cx={cx:.2f})")
    if abs(cy - 0.5) > 0.40:
        issues.append(f"垂直偏移过大(cy={cy:.2f})")
    if aspect > 3.0 or aspect < 0.33:
        issues.append(f"宽高比异常({aspect:.2f})")

    if issues:
        print(f"[bbox] 检测结果可疑: {', '.join(issues)}, 使用中心区域兜底")
        # 兜底：画面中央 50%x55% 区域（适用于大多数电商主图构图）
        return [int(W * 0.20), int(H * 0.10), int(W * 0.80), int(H * 0.65)]

    print(f"[bbox] 校验通过: 面积占比{area_ratio:.1%}, 中心({cx:.2f},{cy:.2f}), 宽高比{aspect:.2f}")
    return bbox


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

    # ============================================================
    # 纯 Prompt 模式：VLM 单次调用产出完整 prompt → 无 bbox_list 生成 → 直接输出
    # ============================================================
    if settings.use_pure_prompt_mode:
        print("[mode] 纯 Prompt 驱动模式（无 bbox_list）")

        # Step 1: VLM 分析双图，生成完整替换 prompt
        report(10)
        final_prompt = agent_service.build_replacement_prompt(product_path, ref_path, prompt)
        # 无条件追加空间/摄影常识约束 + 模拟拍摄参数 + 固定尺寸锚点
        # （无论 VLM 输出如何，保证每张图都遵守）
        final_prompt = (
            f"{final_prompt}\n\n{SPATIAL_COMMON_SENSE_PROMPT}\n\n"
            f"{CAMERA_PROFILE_PROMPT}\n\n{DIMENSION_ANCHOR_PROMPT}"
        )

        # Step 2: 直接调用生成 API，不传 bbox_list，完全靠 prompt 引导
        report(20)
        print(f"[prompt] 纯 Prompt 模式，长度 {len(final_prompt)} 字")
        try:
            result = _call_generation_once(
                [product_path, ref_path],  # [图1: 商品白底, 图2: 场景]
                final_prompt,
                bbox_list=None,  # 关键：不传 bbox_list，纯靠 prompt
                report=lambda p: report(20 + int(p * 0.6)),
            )
            print(f"[generate] 模型生成完成: {result}")
        except ImageGenerateError:
            raise

        # Step 3: 轻量后处理 - 仅 resize，不做 bbox 贴回（信任模型保持背景）
        report(95)
        with Image.open(str(result)) as _gen:
            gen_img = _gen.convert("RGB")
        if gen_img.size != ref_img.size:
            gen_img = gen_img.resize(ref_img.size, Image.LANCZOS)
        result_path = settings.result_dir / f"{int(time.time() * 1000)}.png"
        gen_img.save(str(result_path))
        print(f"[output] 保存至: {result_path}")

        report(100)
        return Path(str(result_path))

    # ============================================================
    # 旧模式：bbox 检测 + 上下文锚定 + bbox_list 编辑（保留作为对比/回退）
    # ============================================================
    print("[mode] bbox 辅助模式")

    # ---- Step 1: 检测 bbox（旧商品在参考图中的位置）----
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
                print(f"[agent] bbox 检测原始: {raw_bbox}")
        except Exception as exc:
            print(f"[agent] bbox Agent 异常: {exc}")

    if not raw_bbox:
        raw_bbox = _scale_to_bbox(product_scale, W, H)
        print(f"[agent] 使用 scale 兜底 bbox: {raw_bbox}")

    # ---- Step 1.5: 上下文锚定融合（方案B：独立调用推算物理尺度，校准 bbox 尺寸）----
    report(5)
    if settings.enable_context_agent:
        ctx = agent_service.analyze_context(ref_path)
        if ctx and raw_bbox:
            ew_pct = ctx.get("product_expected_width_pct")
            eh_pct = ctx.get("product_expected_height_pct")
            ew_pct = float(ew_pct) if isinstance(ew_pct, (int, float)) else None
            eh_pct = float(eh_pct) if isinstance(eh_pct, (int, float)) else None
            detected_bbox = list(raw_bbox)  # 融合前快照，用于日志对比

            def _bbox_summary(b, tag=""):
                """生成 bbox 的详细数值摘要（像素 + 百分比 + 中心 + 面积）。"""
                bx1, by1, bx2, by2 = b
                bw, bh = bx2 - bx1, by2 - by1
                return (
                    f"{tag}bbox={b} | 宽高={bw}x{bh}px "
                    f"({bw/W*100:.1f}%x{bh/H*100:.1f}%画面) | "
                    f"中心=({(bx1+bx2)/2:.0f},{(by1+by2)/2:.0f})px "
                    f"({(bx1+bx2)/2/W*100:.1f}%,{(by1+by2)/2/H*100:.1f}%) | "
                    f"面积={bw*bh}px² ({bw*bh/(W*H)*100:.1f}%画面)"
                )

            logger.info("======== 上下文锚定融合（前后对比） ========")
            logger.info("图像尺寸: %dx%d, context: %s", W, H, ctx.get("product_name"))
            logger.info(
                "context 期望: 物理≈%sx%sm, 期望占比≈%sx%s, 比例尺1米≈%s",
                ctx.get("product_real_width_m"), ctx.get("product_real_height_m"),
                f"{ew_pct:.1f}%" if ew_pct is not None else "N/A",
                f"{eh_pct:.1f}%" if eh_pct is not None else "N/A",
                f"{ctx.get('meters_per_height')*100:.0f}%画面高" if ctx.get("meters_per_height") else "N/A",
            )
            logger.info("融合前(检测): %s", _bbox_summary(detected_bbox))

            if ew_pct and eh_pct and 0 < ew_pct <= 100 and 0 < eh_pct <= 100:
                # 以检测 bbox 中心为锚，用期望占比重算尺寸
                cx = (raw_bbox[0] + raw_bbox[2]) // 2
                cy = (raw_bbox[1] + raw_bbox[3]) // 2
                ew = int(W * ew_pct / 100.0)
                eh = int(H * eh_pct / 100.0)
                expected_bbox = [
                    max(0, cx - ew // 2),
                    max(0, cy - eh // 2),
                    min(W, cx + ew // 2),
                    min(H, cy + eh // 2),
                ]
                logger.info("期望bbox: %s", _bbox_summary(expected_bbox, "期望"))

                # 融合 = 检测与期望的并集（宁可大，确保旧商品全部被覆盖）
                raw_bbox = [
                    min(detected_bbox[0], expected_bbox[0]),
                    min(detected_bbox[1], expected_bbox[1]),
                    max(detected_bbox[2], expected_bbox[2]),
                    max(detected_bbox[3], expected_bbox[3]),
                ]
                logger.info("融合后: %s", _bbox_summary(raw_bbox))
                logger.info(
                    "变化: 宽 %d->%d px (%+.1f%%), 高 %d->%d px (%+.1f%%)",
                    detected_bbox[2]-detected_bbox[0], raw_bbox[2]-raw_bbox[0],
                    (raw_bbox[2]-raw_bbox[0])/(detected_bbox[2]-detected_bbox[0])*100-100,
                    detected_bbox[3]-detected_bbox[1], raw_bbox[3]-raw_bbox[1],
                    (raw_bbox[3]-raw_bbox[1])/(detected_bbox[3]-detected_bbox[1])*100-100,
                )
                print(f"[context] 期望占比 {ew_pct:.0f}%x{eh_pct:.0f}% -> 融合后 {raw_bbox}")
            else:
                logger.info("期望尺寸缺失或异常 (w=%s, h=%s)，保持检测 bbox 不变", ew_pct, eh_pct)
                print(f"[context] 期望尺寸缺失或异常 (w={ew_pct}, h={eh_pct})，保持检测 bbox")

    # 合理性校验，检测不准时自动兜底
    if raw_bbox:
        raw_bbox = _validate_and_fix_bbox(raw_bbox, W, H)
        print(f"[agent] bbox 最终: {raw_bbox}")

    # ---- Step 2: 光照分析 ----
    report(8)
    lighting_hint = ""
    if settings.enable_lighting_agent:
        lighting_hint = agent_service.analyze_lighting_compact(ref_path)
        if lighting_hint:
            print(f"[agent] 光照压缩: {lighting_hint}")

    # ---- Step 3: 计算商品位置/尺寸描述，用于 prompt ----
    report(10)
    x1, y1, x2, y2 = raw_bbox
    bw = x2 - x1
    bh = y2 - y1
    cx_pct = (x1 + x2) / 2 / W * 100
    cy_pct = (y1 + y2) / 2 / H * 100
    bw_pct = bw / W * 100
    bh_pct = bh / H * 100

    if cx_pct < 35:
        h_pos = "左侧"
    elif cx_pct > 65:
        h_pos = "右侧"
    else:
        h_pos = "中央"
    if cy_pct < 33:
        v_pos = "上方"
    elif cy_pct > 67:
        v_pos = "下方"
    else:
        v_pos = "中部"

    # ---- Step 4: 构建 prompt（清晰描述"用什么替换什么"）----
    core_instruction = (
        "任务：商品替换。\n"
        "图1是新商品的白底图（要放上去的商品）。\n"
        f"图2是场景参考图，其中红框/标记区域内有一个旧商品（位置约在画面{h_pos}{v_pos}，"
        f"宽约占画面{bw_pct:.0f}%，高约占画面{bh_pct:.0f}%）。\n"
        "请将图2中框选区域的旧商品完全替换为图1中的新商品，要求：\n"
        "1. 新商品必须保持图1中的完整外观、形状、颜色、材质和细节，不能变形、不能改色、不能遗漏部件；\n"
        "2. 新商品的大小要与原旧商品在场景中的物理尺寸相当（即替换后新商品占据与旧商品差不多大的空间）；\n"
        "3. 新商品的位置放在原旧商品的位置（同一点悬挂/放置），朝向与场景协调；\n"
        "4. 根据场景光照重新渲染新商品的光影：光源方向、色温、阴影方向、反光都要与图2场景一致；\n"
        "5. 新商品以外的所有背景（墙壁、天花板、家具、地面、装饰、光线氛围等）必须原样保留，"
        "不得增加、删除或改变任何背景元素，不得改变构图。"
    )

    user_prompt = prompt.strip() if prompt else ""
    parts = [core_instruction]
    if lighting_hint:
        parts.append(f"场景光照特征：{lighting_hint}")
    if user_prompt:
        parts.append(f"用户额外要求：{user_prompt}")

    final_prompt = "\n".join(parts)
    print(f"[prompt] ({len(final_prompt)} 字): {final_prompt[:400]}...")

    # ---- Step 5: 调用 API（双图输入 + bbox_list 标记编辑区域）----
    report(15)

    # bbox_list 与输入图片一一对应：第1张(商品白底图)不编辑=[], 第2张(场景图)=[bbox]
    api_bbox = _expand_bbox(raw_bbox, W, H, expand_ratio=0.20)
    bbox_list_param = [[], [api_bbox]]

    try:
        result = _call_generation_once(
            [product_path, ref_path],  # [图1: 商品白底, 图2: 场景]
            final_prompt,
            bbox_list_param,
            report,
        )
        report(90)
        print(f"[generate] 模型生成完成: {result}")
    except ImageGenerateError:
        raise

    # ---- Step 6: 后处理：布局保护 ----
    # 策略：以生成图为底，bbox 外区域用原图覆盖，确保背景完全不变
    report(95)
    gen_img = Image.open(str(result)).convert("RGB")
    if gen_img.size != ref_img.size:
        gen_img = gen_img.resize(ref_img.size, Image.LANCZOS)

    # bbox 外扩 30% 作为"编辑安全区"，安全区外 100% 用原图覆盖
    keep_bbox = _expand_bbox(raw_bbox, W, H, expand_ratio=0.30)
    kx1, ky1, kx2, ky2 = keep_bbox

    final_img = gen_img.copy()
    ref_rgb = ref_img.convert("RGB")

    # 把生成图 bbox 外的四个边条用原图贴回来，保护背景布局
    # 上边
    if ky1 > 0:
        final_img.paste(ref_rgb.crop((0, 0, W, ky1)), (0, 0))
    # 下边
    if ky2 < H:
        final_img.paste(ref_rgb.crop((0, ky2, W, H)), (0, ky2))
    # 左边
    if kx1 > 0:
        final_img.paste(ref_rgb.crop((0, ky1, kx1, ky2)), (0, ky1))
    # 右边
    if kx2 < W:
        final_img.paste(ref_rgb.crop((kx2, ky1, W, ky2)), (kx2, ky1))

    result_path = settings.result_dir / f"{int(time.time() * 1000)}.png"
    final_img.save(str(result_path))
    print(f"[composite] 布局保护完成，安全区 bbox={keep_bbox}，保存至: {result_path}")

    report(100)
    return Path(str(result_path))
