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
BBOX_PROMPT = """你是计算机视觉标注专家。请分析这张商品参考图，找出画面中主要商品（主角物体）的完整边界框。

【关键规则】
1. 必须框住商品的全部物理部分，包括：主体、支架、吊绳、灯罩、底座等所有附属部件
2. 如果商品有内置光源（灯泡、LED 等），高光发光区域属于光源，主体是灯罩/外壳/支架
3. bbox 要尽量宽松，在商品四周各留出约 10-15% 的余量，确保商品不会被截断
4. bbox 必须覆盖商品的最大外接矩形，不要遗漏任何部分

输出JSON格式：
{
  "subject_bbox": [x1, y1, x2, y2],
  "light_source_bbox": [x1, y1, x2, y2] | null,
  "light_source_visible": true | false,
  "confidence": 0.95
}

坐标说明：
- x1, y1: 左上角坐标；x2, y2: 右下角坐标
- 可以使用百分比（如 [30, 10, 70, 80]）或像素坐标
- subject_bbox = 商品完整物理轮廓（含吊绳/支架，四周留 10% 余量）
- 如果商品没有可见光源，light_source_bbox 返回 null，light_source_visible 为 false

只输出JSON，不要其他内容。"""


def detect_product_bbox(ref_path: str) -> Optional[dict]:
    """检测参考图中商品主体的边界框（百分比坐标），并可获取光源区域。

    返回 {
      "subject": {"x1": float, "y1": float, "x2": float, "y2": float},
      "light_source": {...} | None,
      "has_light": bool,
      "confidence": float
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
            print(
                f"[agent] 边界框检测成功: 主体[{subject['x1']:.1f}%,{subject['y1']:.1f}%,{subject['x2']:.1f}%,{subject['y2']:.1f}%]"
                + (f" 光源{light}" if light else " 无光源")
                + f" conf={result['confidence']}"
            )
            return result
        print(f"[agent] 边界框检测失败，原始响应: {text[:200]}")
        return None
    except AgentServiceError as exc:
        print(f"[agent] 边界框检测失败: {exc}")
        return None
    except Exception as exc:
        print(f"[agent] 边界框检测异常: {type(exc).__name__}: {exc}")
        return None


def _parse_bbox_response_v2(text: str) -> Optional[dict]:
    """解析 VLM 返回的 v2 双 bbox JSON（主体 + 光源），自动归一化坐标。"""
    if not text:
        return None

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

    return {
        "subject": subject,
        "light_source": light,
        "has_light": has_light,
        "confidence": confidence,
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
