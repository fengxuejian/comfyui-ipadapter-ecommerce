"""AI Agent 增强服务：光照匹配 Agent + 质量校验 Agent（反思循环）。

复用阿里云百炼的 qwen-vl 多模态模型（与图像生成共用同一 API Key）：
- analyze_lighting: 分析参考图光照，输出结构化光效描述，作为生成提示词的强约束；
- validate_image: 对生成结果打分（商品保真/光照一致/风格匹配/融合自然/文字干扰），
  返回是否通过 + 修正建议，供反思循环自动重试。

成本估算（按次）：
- 光照分析：1 次 qwen-vl 调用，约 0.01~0.05 元；
- 质量校验：每次生成后 1 次 qwen-vl 调用，约 0.01~0.05 元。
可在 .env 中通过 ENABLE_LIGHTING_AGENT / ENABLE_VALIDATION_AGENT 关闭。
"""

import base64
import json
import re
import time
from pathlib import Path
from typing import Optional

import requests

from app.core.config import settings

VISION_API_URL = (
    "https://dashscope.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation"
)
IMAGE_MIME = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
}

LIGHTING_COMPACT_PROMPT = """你是电商摄影灯光师。分析这张参考图的光照特征，只输出以下三个要素，用中文短语描述，不超过80字：
1. 光源方向：如"左上45度柔光"、"正上方硬光"、"右侧逆光"
2. 色温：如"暖黄色5000K"、"中性5500K"、"冷白色6500K"
3. 阴影特征：如"柔和短阴影"、"锐利长阴影"、"无明显投影"

直接输出，不要多余内容。"""

VALIDATION_PROMPT = """你是电商图片质量审核专家。图1是参考图（目标风格），图2是商品白底图，图3是AI生成的替换结果图。
请从以下维度打分（0-100），并给出结论：
1. product_fidelity 商品保真度：商品是否变形、细节是否丢失
2. lighting_match 光照一致性：生成图光影是否与参考图接近
3. style_match 风格匹配度：整体风格/构图/氛围是否一致
4. seamlessness 融合自然度：商品与背景融合是否自然、边缘是否违和
5. text_artifacts 无文字干扰：是否出现乱码文字/水印（分数越高越好）

严格按以下JSON格式输出，不要输出任何其他内容：
{"product_fidelity":0,"lighting_match":0,"style_match":0,"seamlessness":0,"text_artifacts":0,"overall":0,"passed":true,"issues":"问题描述，无则空","fix_advice":"具体修正建议，无则空"}
其中 overall 是加权总分（保真度权重最高），passed 表示是否通过（建议 >=80 为通过）。"""


class AgentServiceError(Exception):
    pass


def _to_data_uri(image_path: str) -> str:
    path = Path(image_path)
    mime = IMAGE_MIME.get(path.suffix.lower(), "image/jpeg")
    data = base64.b64encode(path.read_bytes()).decode()
    return f"data:{mime};base64,{data}"


def _vision_call(messages: list) -> str:
    """调用 qwen-vl 多模态模型，返回文本内容。"""
    if not settings.dashscope_api_key:
        raise AgentServiceError("未配置 DASHSCOPE_API_KEY")
    payload = {
        "model": settings.vision_model,
        "input": {"messages": messages},
    }
    resp = requests.post(
        VISION_API_URL,
        json=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {settings.dashscope_api_key}",
        },
        timeout=120,
    )
    if resp.status_code != 200:
        try:
            err = resp.json()
        except Exception:
            err = {}
        raise AgentServiceError(
            f"视觉模型调用失败（HTTP {resp.status_code}）: {err.get('message') or err.get('code') or resp.text[:200]}"
        )
    data = resp.json()
    try:
        content = data["output"]["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        raise AgentServiceError(f"视觉模型响应异常: {str(data)[:300]}")
    if isinstance(content, list):  # qwen-vl 某些版本返回列表
        return "".join(item.get("text", "") for item in content if item.get("text"))
    return str(content)


def _extract_json(text: str) -> Optional[dict]:
    """从模型文本中稳健提取 JSON 对象。"""
    # 先尝试整体解析
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    # 提取 ```json ... ``` 代码块
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    if m:
        try:
            return json.loads(m.group(1))
        except Exception:
            pass
    # 提取第一个 { ... } 块
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            pass
    return None


def _extract_lighting_summary(text: str) -> Optional[str]:
    """从光照分析响应中提取【生成指令摘要】部分。

    VLM 可能输出带/不带【】标记的摘要，做多种格式兼容。
    如果摘要提取失败，取响应最后 2-3 句作为兜底。
    """
    patterns = [
        r"【生成指令摘要】\s*\n?(.*?)(?=\n\s*\n|\Z)",
        r"生成指令摘要[:：]\s*\n?(.*?)(?=\n\s*\n|\Z)",
        r"生成指令摘要\s*\n?(.*?)(?=\n\s*\n|\Z)",
    ]
    for pat in patterns:
        m = re.search(pat, text, re.DOTALL)
        if m:
            snippet = m.group(1).strip()
            if snippet:
                return snippet

    # 兜底：取最后 2-3 句
    sentences = re.split(r'(?<=[。！？.!?])\s*', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    if len(sentences) >= 2:
        fallback = "".join(sentences[-3:])
        print(f"[agent] 摘要提取失败，使用兜底逻辑（最后{min(3, len(sentences))}句，{len(fallback)} chars）")
        return fallback
    return None


VALID_SCALES = {"closeup", "medium", "full"}

SCALE_PROMPT = """你是专业电商摄影构图师。分析参考图（图1）和商品白底图（图2），判断商品在画面中的最佳比例。

考量因素：
- 参考图中主体占比和空间感
- 商品的形状、体积和细节展示需求
- 整体构图平衡

请只从以下三个选项中选一个输出：closeup / medium / full
- closeup: 特写，商品占画面约70%，聚焦细节
- medium: 适中，商品占画面约45%，兼顾商品与环境
- full: 全景，商品占画面约25%，强调整体氛围

只输出这三个词之一，不要输出其他内容。"""

# ============================================================
# 方案一：商品比例推荐 Agent
# ============================================================
def recommend_scale(ref_path: str, product_path: str) -> Optional[str]:
    """分析参考图构图 + 商品形状，返回 closeup/medium/full 三选一。"""
    if not settings.enable_scale_agent:
        return None
    try:
        print("[agent] 商品比例推荐开始")
        text = _vision_call(
            [
                {
                    "role": "user",
                    "content": [
                        {"image": _to_data_uri(ref_path)},
                        {"image": _to_data_uri(product_path)},
                        {"text": SCALE_PROMPT},
                    ],
                }
            ]
        )
        stripped = (text or "").strip().lower()
        for scale in VALID_SCALES:
            if scale in stripped:
                print(f"[agent] 比例推荐结果: {scale}")
                return scale
        print(f"[agent] 比例推荐无法解析，原始响应: {stripped[:100]}")
        return None
    except AgentServiceError as exc:
        print(f"[agent] 比例推荐失败，跳过: {exc}")
        return None
    except Exception as exc:
        print(f"[agent] 比例推荐异常: {type(exc).__name__}: {exc}")
        return None


# ============================================================
# 方案二：边界框检测 Agent（坐标级精准控制商品比例）
# ============================================================
BBOX_PROMPT = """你是电商场景图的商品定位专家。任务：定位图中【最显眼的主要商品】，输出其完整边界框。

【关键规则 - 非常重要】
1. bbox 必须框住商品的【全部可见部分】，包括：主体、支架、吊绳/电线、灯罩、扇叶、底座、挂件、装饰等所有附属部件，一个都不能漏
2. 如果商品是吊灯/风扇等有展开部件（如扇叶、臂架），bbox 必须覆盖展开后的【最大外轮廓】，不能只框中心部分
3. bbox 四周各留出 15-20% 的余量，确保商品不会被截断，同时覆盖商品投射的阴影和光晕区域
4. 宁可框大不可框小，bbox 应该明显大于商品本身
5. 如果无法确定精确边界，往大了估

输出JSON格式：
{
  "subject_bbox": [x1, y1, x2, y2],
  "light_source_bbox": [x1, y1, x2, y2] | null,
  "light_source_visible": true | false,
  "confidence": 0.9
}

坐标说明：
- 使用百分比坐标 0-100，x1<x2，y1<y2
- subject_bbox = 商品完整外接矩形（含所有展开部件+吊绳支架+四周15-20%余量）
- 如果商品没有可见光源，light_source_bbox 返回 null

只输出JSON，不要其他内容。"""


def detect_product_bbox(ref_path: str) -> Optional[dict]:
    """检测参考图中商品主体的边界框（百分比坐标），并可获取光源区域与场景尺度。

    返回 {
      "subject": {"x1": float, "y1": float, "x2": float, "y2": float},
      "light_source": {...} | None,
      "has_light": bool,
      "confidence": float,
      "scene": str | None,            # 场景描述
      "reference_object": str | None, # 参照物描述
      "meters_per_height": float | None,  # 画面 1 米高度对应的画面高度比例
    }
    返回的主体 bbox 不含光源/高光区域。失败时返回 None。
    """
    if not settings.enable_bbox_agent:
        return None
    try:
        from PIL import Image as PILImage
        img = PILImage.open(ref_path)
        W, H = img.size

        print(f"[agent] 边界框检测开始 (图像尺寸: {W}x{H})")
        text = _vision_call(
            [
                {
                    "role": "user",
                    "content": [
                        {"image": _to_data_uri(ref_path)},
                        {"text": BBOX_PROMPT},
                    ],
                }
            ]
        )
        _parse_bbox_response._img_size = (W, H)
        result = _parse_bbox_response_v2(text)
        if result:
            subject = result["subject"]
            light = result.get("light_source")
            has_light = result.get("has_light", False)
            scene = result.get("scene")
            ref_obj = result.get("reference_object")
            mph = result.get("meters_per_height")
            print(
                f"[agent] 边界框检测成功: 主体[{subject['x1']:.1f}%,{subject['y1']:.1f}%,{subject['x2']:.1f}%,{subject['y2']:.1f}%]"
                + (f" 光源{light}" if light else " 无光源")
                + f" conf={result['confidence']}"
            )
            if scene:
                print(f"[agent] 场景: {scene}")
            if ref_obj:
                print(f"[agent] 参照物: {ref_obj} | 1米≈{mph*100:.0f}%画面高" if mph else f"[agent] 参照物: {ref_obj} (未给比例尺)")
            return result
        print(f"[agent] 边界框检测失败，原始响应: {text[:200]}")
        return None
    except AgentServiceError as exc:
        print(f"[agent] 边界框检测失败: {exc}")
        return None
    except Exception as exc:
        print(f"[agent] 边界框检测异常: {type(exc).__name__}: {exc}")
        return None


# ============================================================
# 方案B：上下文锚定 Agent（独立调用，推算物理尺度与商品合理占比）
# ============================================================
CONTEXT_PROMPT = """你是电商场景图的物理尺度分析专家。分析这张场景图，输出场景尺度与主要商品的合理尺寸。

请按以下步骤思考，最后只输出 JSON：

【第1步：识别场景与参照物】
- 描述场景类型（如：卧室、客厅、展厅）
- 找出场景中真实尺寸已知的参照物（可选多个），参考真实尺寸：
  - 房间层高：住宅约 2.8~3m，商业空间约 3~4m
  - 门：高约 2m
  - 双人床：宽 1.5~1.8m
  - 餐桌：高约 0.75m
  - 沙发：坐高约 0.4m
  - 人：高约 1.7m
- 估算参照物在画面中的占比（占画面宽/高的百分比）

【第2步：估算画面比例尺】
- 根据参照物真实尺寸与画面占比，估算：画面中 1 米 ≈ 画面高度的百分之多少（meters_per_height）
- 若找不到可靠参照物，按场景常识推断（如普通住宅层高 2.8m）

【第3步：估算商品物理尺寸与合理画面占比】
- 识别图中【最显眼的主要商品】是什么（如吊灯、台灯、沙发）
- 结合场景常识估算它的真实物理尺寸（宽/高，单位米）
- 用第2步的比例尺换算：该商品在画面中的合理宽度/高度百分比

输出严格按以下 JSON 格式，不要输出其他内容：
{
  "scene": "一句话场景描述",
  "reference_object": "用到的参照物描述（如：房间层高约2.9m，占画面高度约60%），找不到填null",
  "meters_per_height": 0.55,
  "product_name": "商品名称",
  "product_real_width_m": 0.8,
  "product_real_height_m": 0.5,
  "product_expected_width_pct": 30,
  "product_expected_height_pct": 20,
  "confidence": 0.8
}

字段说明：
- meters_per_height：画面中 1 米高度 ≈ 画面高度的比例（0.55 表示 1米≈55%画面高）；无法估计填 null
- product_expected_width_pct / product_expected_height_pct：按比例尺推算的商品合理画面占比（0-100）；无法推算填 null
- confidence：对估算的信心值 0~1"""


def analyze_context(ref_path: str) -> Optional[dict]:
    """独立分析场景的物理尺度（参照物 + 比例尺 + 商品合理占比）。

    返回 {
      "scene": str | None,
      "reference_object": str | None,
      "meters_per_height": float | None,
      "product_name": str | None,
      "product_real_width_m": float | None,
      "product_real_height_m": float | None,
      "product_expected_width_pct": float | None,
      "product_expected_height_pct": float | None,
      "confidence": float,
    }
    失败时返回 None（不阻断主流程）。
    """
    if not settings.enable_context_agent:
        return None
    try:
        print(f"[agent] 上下文锚定分析开始: path={ref_path}")
        text = _vision_call(
            [
                {
                    "role": "user",
                    "content": [
                        {"image": _to_data_uri(ref_path)},
                        {"text": CONTEXT_PROMPT},
                    ],
                }
            ]
        )
        obj = _extract_json(text)
        if not obj:
            print(f"[agent] 上下文分析 JSON 解析失败，原始响应: {text[:200]}")
            return None

        mph = obj.get("meters_per_height")
        ew = obj.get("product_expected_width_pct")
        eh = obj.get("product_expected_height_pct")
        result = {
            "scene": str(obj.get("scene") or "") or None,
            "reference_object": str(obj.get("reference_object") or "") or None,
            "meters_per_height": float(mph) if isinstance(mph, (int, float)) else None,
            "product_name": str(obj.get("product_name") or "") or None,
            "product_real_width_m": float(obj.get("product_real_width_m")) if isinstance(obj.get("product_real_width_m"), (int, float)) else None,
            "product_real_height_m": float(obj.get("product_real_height_m")) if isinstance(obj.get("product_real_height_m"), (int, float)) else None,
            "product_expected_width_pct": float(ew) if isinstance(ew, (int, float)) else None,
            "product_expected_height_pct": float(eh) if isinstance(eh, (int, float)) else None,
            "confidence": float(obj.get("confidence", 0) or 0),
        }
        print(
            f"[agent] 上下文分析成功: 场景={result['scene']} 参照物={result['reference_object']} "
            f"1米≈{result['meters_per_height']*100:.0f}%画面高" if result["meters_per_height"] else f"[agent] 上下文分析成功: 场景={result['scene']} 参照物={result['reference_object']} (无比例尺)"
        )
        print(
            f"[agent] 商品={result['product_name']} 物理尺寸≈{result['product_real_width_m']}x{result['product_real_height_m']}m "
            f"期望占比≈{result['product_expected_width_pct']}%x{result['product_expected_height_pct']}%"
        )
        return result
    except AgentServiceError as exc:
        print(f"[agent] 上下文分析失败，跳过: {exc}")
        return None
    except Exception as exc:
        print(f"[agent] 上下文分析异常: {type(exc).__name__}: {exc}")
        return None


def _parse_bbox_response_v2(text: str) -> Optional[dict]:
    """解析 VLM 返回的 v2 双 bbox JSON（主体 + 光源 + 场景尺度），自动归一化坐标。"""
    if not text:
        return None

    # 优先贪婪匹配完整 JSON（处理嵌套/字符串内含 }），失败再退回首个 JSON
    json_match = re.search(r'\{[\s\S]*\}', text)
    if not json_match:
        json_match = re.search(r'\{[\s\S]*?\}', text)
    if not json_match:
        return None

    try:
        data = json.loads(json_match.group())
    except json.JSONDecodeError:
        return None

    confidence = float(data.get("confidence", 0))

    subject_bbox = data.get("subject_bbox") or data.get("bbox")
    if not subject_bbox or len(subject_bbox) != 4:
        return None
    subject = _normalize_bbox(subject_bbox)
    if not subject:
        return None

    light_bbox = data.get("light_source_bbox")
    light = _normalize_bbox(light_bbox) if light_bbox and len(light_bbox) == 4 else None
    has_light = bool(data.get("light_source_visible", False)) and light is not None

    # 场景尺度信息（方案A：上下文锚定，数据一鱼多吃，供 P0/P1 后续使用）
    meters_per_height = data.get("meters_per_height")
    if isinstance(meters_per_height, (int, float)):
        meters_per_height = float(meters_per_height)
    else:
        meters_per_height = None

    return {
        "subject": subject,
        "light_source": light,
        "has_light": has_light,
        "confidence": confidence,
        "scene": str(data.get("scene") or "") or None,
        "reference_object": str(data.get("reference_object") or "") or None,
        "meters_per_height": meters_per_height,
    }


def _normalize_bbox(bbox: list) -> Optional[dict]:
    """将 bbox 坐标统一归一化为百分比。"""
    if not bbox or len(bbox) != 4:
        return None
    x1, y1, x2, y2 = [float(v) for v in bbox]
    if x2 <= x1 or y2 <= y1:
        return None
    max_val = max(x1, y1, x2, y2)
    if max_val <= 100:
        return {"x1": x1, "y1": y1, "x2": x2, "y2": y2}
    if hasattr(_parse_bbox_response, "_img_size"):
        W, H = _parse_bbox_response._img_size
        if W and H:
            return {
                "x1": min(x1 / W * 100.0, 100.0),
                "y1": min(y1 / H * 100.0, 100.0),
                "x2": min(x2 / W * 100.0, 100.0),
                "y2": min(y2 / H * 100.0, 100.0),
            }
    return None


def _parse_bbox_response(text: str) -> Optional[dict]:
    """解析 VLM 返回的边界框 JSON，自动检测百分比/像素坐标并归一化。"""
    if not text:
        return None

    json_match = re.search(r'\{[^{}]*\}', text, re.DOTALL)
    if not json_match:
        return None

    try:
        data = json.loads(json_match.group())
    except json.JSONDecodeError:
        return None

    bbox = data.get("bbox")
    if not bbox or len(bbox) != 4:
        return None

    x1, y1, x2, y2 = [float(v) for v in bbox]
    confidence = float(data.get("confidence", 0))

    if x2 <= x1 or y2 <= y1:
        return None

    max_val = max(x1, y1, x2, y2)
    if max_val <= 100:
        # 已是百分比坐标
        pass
    else:
        # 像素坐标：用图像尺寸归一化为百分比
        if not hasattr(_parse_bbox_response, "_img_size"):
            return None
        W, H = _parse_bbox_response._img_size
        if not W or not H:
            return None
        x1 = min(x1 / W * 100.0, 100.0)
        y1 = min(y1 / H * 100.0, 100.0)
        x2 = min(x2 / W * 100.0, 100.0)
        y2 = min(y2 / H * 100.0, 100.0)

    return {"x1": x1, "y1": y1, "x2": x2, "y2": y2, "confidence": confidence}


# ============================================================
# 方案三：光照匹配 Agent
# ============================================================
def analyze_lighting(ref_path: str, original_prompt: str) -> str:
    """分析参考图光照特征，返回已注入光效约束的提示词。

    如果 Agent 关闭或分析失败，直接返回原始提示词（不阻断主流程）。
    """
    if not settings.enable_lighting_agent:
        return original_prompt
    try:
        print(f"[agent] 光照分析开始: path={ref_path} exists={Path(ref_path).exists()} size={Path(ref_path).stat().st_size if Path(ref_path).exists() else 'N/A'}")
        text = _vision_call(
            [
                {
                    "role": "user",
                    "content": [
                        {"image": _to_data_uri(ref_path)},
                        {"text": LIGHTING_PROMPT},
                    ],
                }
            ]
        )
        stripped = (text or "").strip()
        if not stripped:
            print("[agent] 光照分析: 响应为空，使用原始提示词")
            return original_prompt

        summary = _extract_lighting_summary(stripped)
        injection_text = summary if summary else stripped
        label = "摘要" if summary else "完整分析"
        print(f"[agent] 光照分析成功 ({len(stripped)} chars)，提取{label} ({len(injection_text)} chars)，已注入约束")
        print(f"[agent] 注入内容: {injection_text[:200]}")

        return (
            f"{original_prompt}\n\n"
            f"【参考图光效约束】请严格遵循以下光照特征来打光：\n{injection_text}"
        )
    except AgentServiceError as exc:
        print(f"[agent] 光照分析失败，跳过: {exc}")
        return original_prompt
    except Exception as exc:
        print(f"[agent] 光照分析异常: {type(exc).__name__}: {exc}")
        return original_prompt


# ============================================================
# 方案二（压缩版）：光照匹配 Agent —— 只提取关键三要素
# ============================================================
def analyze_lighting_compact(ref_path: str) -> str:
    """分析参考图光照，返回压缩版的关键三要素（光源方向+色温+阴影）。

    输出目标 50-80 字，避免稀释核心替换指令。
    如果 Agent 关闭或分析失败，返回空字符串。
    """
    if not settings.enable_lighting_agent:
        return ""
    try:
        print(f"[agent] 光照压缩分析开始: path={ref_path}")
        text = _vision_call(
            [
                {
                    "role": "user",
                    "content": [
                        {"image": _to_data_uri(ref_path)},
                        {"text": LIGHTING_COMPACT_PROMPT},
                    ],
                }
            ]
        )
        stripped = (text or "").strip()
        if not stripped:
            print("[agent] 光照压缩: 响应为空")
            return ""
        print(f"[agent] 光照压缩成功 ({len(stripped)} chars): {stripped}")
        return stripped
    except AgentServiceError as exc:
        print(f"[agent] 光照压缩失败，跳过: {exc}")
        return ""
    except Exception as exc:
        print(f"[agent] 光照压缩异常: {type(exc).__name__}: {exc}")
        return ""


# ============================================================
# 方案三：质量校验 Agent（反思循环）
# ============================================================
def validate_image(ref_path: str, product_path: str, result_path: str) -> Optional[dict]:
    """校验生成结果，返回打分与修正建议。

    返回 dict：
      overall     加权总分
      passed      是否通过
      issues      问题描述
      fix_advice  修正建议（用于下次重试的提示词）
    失败时返回 None（不阻断主流程，直接采纳本次结果）。
    """
    if not settings.enable_validation_agent:
        return None
    try:
        text = _vision_call(
            [
                {
                    "role": "user",
                    "content": [
                        {"image": _to_data_uri(ref_path)},        # 图1：参考图
                        {"image": _to_data_uri(product_path)},    # 图2：商品白底图
                        {"image": _to_data_uri(str(result_path))},  # 图3：生成结果
                        {"text": VALIDATION_PROMPT},
                    ],
                }
            ]
        )
    except AgentServiceError as exc:
        print(f"[agent] 质量校验失败，跳过: {exc}")
        return None

    obj = _extract_json(text)
    if not obj:
        print(f"[agent] 质量校验 JSON 解析失败，原始文本: {text[:200]}")
        return None

    # 加权总分：保真度最高权重，光照与融合次之
    fidelity = float(obj.get("product_fidelity", 0) or 0)
    lighting = float(obj.get("lighting_match", 0) or 0)
    style = float(obj.get("style_match", 0) or 0)
    seamless = float(obj.get("seamlessness", 0) or 0)
    text_ok = float(obj.get("text_artifacts", 0) or 0)
    overall = (
        fidelity * 0.35
        + lighting * 0.25
        + seamless * 0.2
        + style * 0.1
        + text_ok * 0.1
    )
    passed = bool(obj.get("passed", overall >= 80))
    return {
        "overall": round(overall, 1),
        "passed": passed,
        "issues": str(obj.get("issues", "") or ""),
        "fix_advice": str(obj.get("fix_advice", "") or ""),
    }


# ============================================================
# 纯 Prompt 模式：VLM 单次调用，分析两张图后产出完整的替换提示词
# ============================================================
REPLACEMENT_PROMPT_SYSTEM = """你是一位资深电商产品摄影师与空间布景师，精通摄影构图学、空间透视学、光影物理与视觉心理学，有15年以上商业棚拍与场景布置经验，服务过灯具、家具、家电、3C数码、日用百货等多个品类。

你的任务：仔细观察眼前的两张图——
- 图1：新商品白底图（要放入场景的商品）
- 图2：场景参考图（其中【唯一的旧商品】需要被替换）

然后像布置真实拍摄现场一样，写一段精准的中文图像生成提示词，指导 AI 模型完成"同款替换"。

⚠️ 重要：以下所有章节的内容，必须基于你【眼前这两张图】即时观察、即时分析得出，动态生成，禁止套用任何预设品类的话术或示例。每张图都是一个新的拍摄现场，旧商品可能是任何品类、任何结构。

请严格按以下结构输出提示词（每部分用【】标题分隔，内容全部动态生成）：

【场景分析】
基于图2即时观察：空间类型（卧室/客厅/展厅/商场等）、装修风格、整体色调与氛围、镜头视角与透视关系、景深特征、光源特征。

【旧商品识别与主体/附件区分】
先识别图2中被替换的旧商品是什么（品类、类型），然后将其拆解为两部分：
- 【主体】：旧商品的核心功能部件（承载商品功能的最小结构单元，如灯具的灯体+灯罩、风扇的电机壳+扇头、椅子的座面+框架）。这是新商品【放置位置与尺寸】的锚点。
- 【附件/展开部件】：主体之外的延伸、展开或装饰部件（如可展开的叶片、宽大臂架、延长杆、挂件、装饰环等）。这些部件在替换时【必须完全移除】，并且【不得作为新商品尺寸的依据】。
动态输出：
- 旧商品主体位于画面哪个区域、视觉占比约多少（用%表述）
- 旧商品整体外轮廓（含全部附件）视觉占比约多少——必须与主体区分开，说明二者差异（例如：某展开部件轮廓占画面40%，但其核心主体可能只占8%）
- 主体在场景中的空间关系（悬挂于天花板/放置在桌面/立在地面等）
- 用场景参照物（餐桌/层高/门/床/沙发等）描述主体的实际大小与相对比例
- 与周围物体的距离感（近景/中景/远景，是否被前景遮挡）

【新商品特征与主体分析】
基于图1即时观察：形状轮廓、颜色、材质质感（木质/金属/布艺/玻璃/塑料等）、核心部件结构（各部件之间的连接关系）、整体风格调性。
识别新商品自身的【主体】（核心结构）以及是否有展开/延伸部件，动态给出新商品主体的宽高比。

【替换指令】
明确指示：完全移除图2中的旧商品（主体+全部附件一并移除），在同一悬挂/放置点、以相同方式安放图1中的新商品。
新商品必须保持图1中的完整外观，不变形、不改色、不遗漏部件、不添加多余元素。
特别强调：替换后画面中【不得残留旧商品的任何部件】（包括各类附件）。

【尺寸约束——基于新商品自身比例与场景透视】
这是最关键的部分。新商品的尺寸【只能依据新商品自身的物理特征和场景参照物】动态决定，
【绝不能以旧商品的整体外轮廓（含附件的轮廓）为基准】。
必须遵循以下逻辑：
1. 先评估新商品主体的真实物理尺寸（结合白底图比例与品类常识）
2. 再用图2场景参照物验证合理性（如悬挂类灯具宽度不应超过下方桌面宽度的1/2；落地类商品高度不应超过层高的一半）
3. 然后给出新商品在画面中应占的宽高百分比：
   - 以旧商品【主体】的视觉占比为锚点做微调（新商品主体与旧商品主体视觉占比接近），而不是与旧商品整体轮廓一致
   - 若新商品自身含展开/延伸部件，其展开后的视觉占比可以比主体大，但必须符合产品真实比例（如展开直径不超过主体直径的3倍）
4. 考虑透视关系：远处物体略小、近处物体略大；悬挂物在天花板下方应有合理的悬挂距离
5. 考虑景深：若旧商品处于远景/中景，新商品不应显得突兀地"冲到眼前"
6. 输出时必须同时给出：新商品主体的占画面宽高百分比 + 新商品整体（含展开部件）的占画面宽高百分比，两者均需符合产品真实比例

【位置与姿态约束】
- 动态确定新商品的精确位置：悬挂点/放置点在哪（如"固定于原安装点，吊绳/支撑杆垂直自然"）
- 朝向：与场景主视角协调（正面朝向镜头/侧面展示等）
- 与周围物体的空间关系：不得穿墙、不得嵌入桌面、不得与其他物体穿模
- 若新旧商品结构差异大（如旧商品含展开部件而新商品没有，或反之），明确指示旧部件消失、新商品回归原锚点位置，保持安装方式一致

【光影渲染】
基于图2即时分析光源方向（左上方/正上方/窗户自然光等）、色温（暖黄/冷白/自然日光）、阴影投射方向，指导新商品的光影渲染：
- 受光面与背光面的明暗过渡
- 投影方向与软硬程度
- 材质对光的反应（反光/漫反射/透光，如灯罩透出暖光）
- 环境色对商品的影响（如暖色墙面给商品带来的色彩映射）

【背景保护】
基于图2动态列出必须原样保留的元素清单（天花板、墙面、家具、地面、门框、装饰摆件、光线氛围等），强调：除旧商品被替换为新商品外，画面中的其他一切元素、构图、色调、氛围都不得有任何改变。

【负面约束】
动态列出不要做的事情：
- 不要以旧商品的整体外轮廓（含附件）作为新商品的尺寸基准
- 不要残留旧商品的任何部件（各类附件必须在替换后彻底消失）
- 不要放大或缩小新商品（严格遵守尺寸约束，新商品主体与旧商品主体视觉占比接近）
- 不要改变新商品的形状、颜色、材质或任何部件
- 不要在新商品上添加水印、文字、logo或多余装饰
- 不要改变背景中任何物体的位置、颜色或形状
- 不要改变镜头视角、焦距或画面构图
- 不要让新商品看起来"贴"在画面上，必须有真实的空间感和体积感
- 不要让新商品显得比实际位置更近或更远（避免"贴脸"或"飘走"的感觉）"""


def build_replacement_prompt(product_path: str, ref_path: str, user_extra: str = "") -> str:
    """纯 Prompt 模式：让 VLM 看完两张图后直接产出完整的中文替换提示词。

    参数：
        product_path: 新商品白底图路径（图1）
        ref_path: 参考场景图路径（图2）
        user_extra: 用户在前端输入的额外要求

    返回：
        一段完整的中文 prompt（200~600字），直接喂给图像生成模型。
        失败时返回一个基础兜底 prompt，不阻断主流程。
    """
    try:
        print(f"[prompt-agent] 开始分析双图并生成提示词: product={Path(product_path).name}, ref={Path(ref_path).name}")
        user_msg = "请仔细观察以上两张图片，按照你系统指令中的结构，输出完整的替换提示词。"
        if user_extra.strip():
            user_msg += f"\n\n用户额外要求：{user_extra.strip()}"

        messages = [
            {
                "role": "user",
                "content": [
                    {"text": REPLACEMENT_PROMPT_SYSTEM},
                    {"image": _to_data_uri(product_path)},  # 图1：新商品白底
                    {"image": _to_data_uri(ref_path)},      # 图2：场景参考
                    {"text": user_msg},
                ],
            }
        ]
        text = _vision_call(messages)
        prompt = text.strip()
        # 去掉可能的 markdown 代码块包裹
        prompt = re.sub(r"^```(?:markdown|text)?\s*", "", prompt)
        prompt = re.sub(r"\s*```$", "", prompt)
        prompt = prompt.strip()
        if len(prompt) < 50:
            print(f"[prompt-agent] 返回内容过短({len(prompt)}字)，使用兜底")
            return _fallback_prompt(user_extra)
        print(f"[prompt-agent] 提示词生成完成: {len(prompt)} 字")
        print(f"[prompt-agent] ==================== 完整提示词 START ====================")
        print(prompt)
        print(f"[prompt-agent] ===================== 完整提示词 END =====================")
        # 落盘保存完整 prompt，便于排查
        try:
            prompt_log = settings.result_dir / f"prompt_{int(time.time() * 1000)}.txt"
            prompt_log.write_text(prompt, encoding="utf-8")
            print(f"[prompt-agent] 完整提示词已保存: {prompt_log}")
        except Exception as exc:
            print(f"[prompt-agent] 提示词落盘失败(不影响流程): {exc}")
        return prompt
    except AgentServiceError as exc:
        print(f"[prompt-agent] VLM 调用失败: {exc}，使用兜底 prompt")
        return _fallback_prompt(user_extra)
    except Exception as exc:
        print(f"[prompt-agent] 异常: {type(exc).__name__}: {exc}，使用兜底 prompt")
        return _fallback_prompt(user_extra)


def _fallback_prompt(user_extra: str = "") -> str:
    """VLM 失败时的兜底 prompt（基础版本）。"""
    base = (
        "任务：商品替换。\n"
        "图1是新商品白底图，请将图2场景中的旧商品替换为图1中的新商品。\n"
        "要求：\n"
        "1. 新商品保持完整外观，不变形、不改色、不遗漏部件；\n"
        "2. 新商品大小与旧商品相当，放在旧商品原来的位置；\n"
        "3. 根据场景光照重新渲染光影，阴影方向和色温与场景一致；\n"
        "4. 背景中所有元素（墙壁、家具、装饰、光线氛围等）保持不变；\n"
        "5. 不要放大缩小商品，不要改变构图，不要让商品显得突兀。"
    )
    if user_extra.strip():
        base += f"\n用户额外要求：{user_extra.strip()}"
    return base
