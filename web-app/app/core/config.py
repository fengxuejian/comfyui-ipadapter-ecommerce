import os
from pathlib import Path

from dotenv import load_dotenv

# 项目根目录（web-app/）
PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


class Settings:
    def __init__(self):
        # 阿里云百炼
        self.dashscope_api_key = os.getenv("DASHSCOPE_API_KEY", "")
        self.generation_model = os.getenv("GENERATION_MODEL", "wan2.7-image")
        self.output_size = os.getenv("OUTPUT_SIZE", "2K")

        # AI Agent 增强（光照匹配 + 商品比例推荐 + 质量校验反思循环）
        self.vision_model = os.getenv("VISION_MODEL", "qwen-vl-max")
        self.use_pure_prompt_mode = os.getenv("USE_PURE_PROMPT_MODE", "true").lower() == "true"  # 纯prompt驱动（不使用bbox_list）
        self.enable_lighting_agent = os.getenv("ENABLE_LIGHTING_AGENT", "true").lower() == "true"
        self.enable_bbox_agent = os.getenv("ENABLE_BBOX_AGENT", "true").lower() == "true"
        self.enable_scale_agent = os.getenv("ENABLE_SCALE_AGENT", "true").lower() == "true"
        self.enable_validation_agent = os.getenv("ENABLE_VALIDATION_AGENT", "true").lower() == "true"
        self.enable_context_agent = os.getenv("ENABLE_CONTEXT_AGENT", "true").lower() == "true"  # 上下文锚定（独立调用）
        self.agent_max_retries = int(os.getenv("AGENT_MAX_RETRIES", "1"))  # 反思循环最大重试次数（0=不重试）

        # 业务参数
        self.prompt_template = os.getenv("GENERATE_PROMPT", "")
        self.free_mode = os.getenv("FREE_MODE", "true").lower() == "true"
        self.free_daily_limit = int(os.getenv("FREE_DAILY_LIMIT", "20"))
        self.price_per_image = float(os.getenv("PRICE_PER_IMAGE", "2.0"))

        # 目录
        self.storage_dir = PROJECT_ROOT / "storage"
        self.upload_dir = self.storage_dir / "uploads"
        self.result_dir = self.storage_dir / "results"
        self.db_path = self.storage_dir / "app.db"
        self.static_dir = PROJECT_ROOT / "static"

    def ensure_dirs(self):
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.result_dir.mkdir(parents=True, exist_ok=True)


settings = Settings()
