"""内存任务管理与单线程后台执行队列。

生成耗时长（约 10~60 秒），采用异步任务模式：
创建任务 -> 轮询状态 -> 成功返回结果图 URL。
单线程队列避免并发打爆 API 配额/费用。
"""

import queue
import threading
import time
import uuid
from typing import Optional

from app.services import image_service

_TASKS: dict = {}
_LOCK = threading.Lock()
_QUEUE: queue.Queue = queue.Queue()
_WORKER: Optional[threading.Thread] = None
_WORKER_LOCK = threading.Lock()


def create_task(client_id: str, ref_path: str, product_path: str, prompt: str, product_scale: str = "auto") -> dict:
    task = {
        "task_id": uuid.uuid4().hex,
        "client_id": client_id,
        "ref_path": ref_path,
        "product_path": product_path,
        "prompt": prompt,
        "product_scale": product_scale,
        "status": "pending",
        "progress": 0,
        "result_url": None,
        "error": None,
        "order_id": None,
        "created_at": time.time(),
    }
    with _LOCK:
        _TASKS[task["task_id"]] = task
    return dict(task)


def get_task(task_id: str) -> Optional[dict]:
    with _LOCK:
        task = _TASKS.get(task_id)
        return dict(task) if task else None


def link_order(task_id: str, order_id: str):
    with _LOCK:
        task = _TASKS.get(task_id)
        if task:
            task["order_id"] = order_id


def _update(task_id: str, **fields):
    with _LOCK:
        task = _TASKS.get(task_id)
        if task:
            task.update(fields)


def submit_task(task_id: str):
    with _WORKER_LOCK:
        global _WORKER
        if _WORKER is None or not _WORKER.is_alive():
            _WORKER = threading.Thread(target=_worker_loop, daemon=True)
            _WORKER.start()
    _QUEUE.put(task_id)


def _worker_loop():
    while True:
        task_id = _QUEUE.get()
        task = get_task(task_id)
        if not task or task["status"] in ("succeeded", "failed"):
            continue
        _update(task_id, status="processing", progress=5)
        try:
            result = image_service.generate_image(
                task["ref_path"],
                task["product_path"],
                task["prompt"],
                product_scale=task.get("product_scale", "auto"),
                progress_callback=lambda p: _update(task_id, progress=p),
            )
            _update(task_id, status="succeeded", result_url=f"/storage/results/{result.name}", progress=100)
        except image_service.ImageGenerateError as exc:
            _update(task_id, status="failed", error=str(exc))
        except Exception as exc:  # 兜底，避免 worker 线程崩溃
            _update(task_id, status="failed", error=f"内部错误: {exc}")
