import uuid
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from app.core.config import settings
from app.models import schemas
from app.services import order_service, task_service

router = APIRouter()

ALLOWED_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MAX_SIZE = 20 * 1024 * 1024  # 接口限制单张图片不超过 20MB


async def _save_upload(file: UploadFile) -> Path:
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED_EXT:
        raise HTTPException(status_code=400, detail=f"不支持的图片格式: {ext}")
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="图片内容为空")
    if len(data) > MAX_SIZE:
        raise HTTPException(status_code=400, detail="图片不能超过 20MB")
    path = settings.upload_dir / f"{uuid.uuid4().hex}{ext}"
    path.write_bytes(data)
    return path


@router.post("/tasks", response_model=schemas.TaskCreateResponse)
async def create_task(
    ref_image: UploadFile = File(..., description="参考图（主图/详情图）"),
    product_image: UploadFile = File(..., description="商品白底图"),
    prompt: str = Form(""),
    client_id: str = Form("anonymous"),
    product_scale: str = Form("auto"),
):
    # 1. 额度校验
    ok, reason = order_service.can_generate(client_id)
    if not ok:
        return JSONResponse(status_code=402, content={"detail": reason})

    # 2. 保存上传文件
    ref_path = await _save_upload(ref_image)
    product_path = await _save_upload(product_image)

    # 3. 创建任务与订单（支付模块留白）
    final_prompt = prompt.strip()
    task = task_service.create_task(client_id, str(ref_path), str(product_path), final_prompt, product_scale)
    order = order_service.create_order(
        task["task_id"],
        client_id,
        amount=0 if settings.free_mode else settings.price_per_image,
    )
    task_service.link_order(task["task_id"], order["id"])

    # 免费模式：直接放行并开始生成；付费模式：等待订单支付确认
    if settings.free_mode:
        order_service.mark_order_paid(order["id"])
        order_service.consume_quota(client_id)
        task_service.submit_task(task["task_id"])

    return schemas.TaskCreateResponse(task_id=task["task_id"], status=task["status"])


@router.get("/tasks/{task_id}", response_model=schemas.TaskStatusResponse)
async def get_task(task_id: str):
    task = task_service.get_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="任务不存在")

    order = None
    if task["order_id"]:
        order = order_service.get_order(task["order_id"])
    return schemas.TaskStatusResponse(
        task_id=task["task_id"],
        status=task["status"],
        progress=task.get("progress"),
        result_url=task["result_url"],
        error=task["error"],
        order={
            "id": order["id"],
            "amount": order["amount"],
            "status": order["status"],
        }
        if order
        else None,
    )


@router.get("/usage", response_model=schemas.UsageResponse)
async def get_usage(client_id: str = "anonymous"):
    if client_id == "anonymous":
        used = 0
    else:
        used = order_service.used_today(client_id)
    return schemas.UsageResponse(
        free_mode=settings.free_mode,
        free_daily_limit=settings.free_daily_limit,
        used_today=used,
        remaining=max(0, settings.free_daily_limit - used),
        price_per_image=settings.price_per_image,
    )
