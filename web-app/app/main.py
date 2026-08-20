from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.api import generate, orders
from app.core.config import settings
from app.services import order_service

# 初始化目录与数据库
settings.ensure_dirs()
order_service.init_db()

app = FastAPI(title="AI 电商换图", version="0.1.0")

# 开发期允许跨域，生产环境应收紧为具体域名
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# API 路由
app.include_router(generate.router, prefix="/api")
app.include_router(orders.router, prefix="/api")

# 生成结果图片
app.mount("/storage", StaticFiles(directory=settings.storage_dir), name="storage")

# 静态页面（放在最后注册，避免覆盖 /api 路由）
app.mount("/", StaticFiles(directory=settings.static_dir, html=True), name="static")
