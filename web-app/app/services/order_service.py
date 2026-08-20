"""订单与每日额度服务。

支付模块留白说明：
- 免费模式（FREE_MODE=true）下，生成前直接放行，不涉及真实支付。
- 关闭 FREE_MODE 后，`create_order` 会创建待支付订单，只有调用
  `verify_payment`（目前为占位实现）确认后才开始生成。
- 正式商用前需接入支付宝/微信支付，见文末 TODO。
"""

import sqlite3
import time
import uuid
from datetime import date
from typing import Optional

from app.core.config import settings


def _connect() -> sqlite3.Connection:
    settings.ensure_dirs()
    conn = sqlite3.connect(settings.db_path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = _connect()
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS orders (
                id         TEXT PRIMARY KEY,
                task_id    TEXT NOT NULL,
                client_id  TEXT NOT NULL,
                amount     REAL NOT NULL DEFAULT 0,
                status     TEXT NOT NULL DEFAULT 'created',
                created_at REAL NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS daily_usage (
                client_id  TEXT NOT NULL,
                day        TEXT NOT NULL,
                used_count INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (client_id, day)
            )
            """
        )
        conn.commit()
    finally:
        conn.close()


def used_today(client_id: str) -> int:
    conn = _connect()
    try:
        row = conn.execute(
            "SELECT used_count FROM daily_usage WHERE client_id=? AND day=?",
            (client_id, date.today().isoformat()),
        ).fetchone()
        return row["used_count"] if row else 0
    finally:
        conn.close()


def can_generate(client_id: str) -> tuple[bool, str]:
    """额度校验：返回 (是否允许, 原因)。"""
    if client_id == "anonymous":
        return True, ""
    used = used_today(client_id)
    if used >= settings.free_daily_limit:
        return False, f"今日免费次数已用完（{settings.free_daily_limit} 次），请明天再来或购买次数"
    return True, ""


def consume_quota(client_id: str) -> int:
    """消耗一次额度，返回今日累计次数。"""
    day = date.today().isoformat()
    conn = _connect()
    try:
        conn.execute(
            "INSERT INTO daily_usage (client_id, day, used_count) VALUES (?, ?, 1) "
            "ON CONFLICT(client_id, day) DO UPDATE SET used_count = used_count + 1",
            (client_id, day),
        )
        conn.commit()
        row = conn.execute(
            "SELECT used_count FROM daily_usage WHERE client_id=? AND day=?",
            (client_id, day),
        ).fetchone()
        return row["used_count"]
    finally:
        conn.close()


def create_order(task_id: str, client_id: str, amount: float) -> dict:
    order = {
        "id": "o_" + uuid.uuid4().hex,
        "task_id": task_id,
        "client_id": client_id,
        "amount": amount,
        "status": "created",  # created -> paid
        "created_at": time.time(),
    }
    conn = _connect()
    try:
        conn.execute(
            "INSERT INTO orders (id, task_id, client_id, amount, status, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (order["id"], task_id, client_id, amount, order["status"], order["created_at"]),
        )
        conn.commit()
    finally:
        conn.close()
    return order


def mark_order_paid(order_id: str):
    conn = _connect()
    try:
        conn.execute("UPDATE orders SET status='paid' WHERE id=?", (order_id,))
        conn.commit()
    finally:
        conn.close()


def get_order(order_id: str) -> Optional[dict]:
    conn = _connect()
    try:
        row = conn.execute("SELECT * FROM orders WHERE id=?", (order_id,)).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


# ============================================================
# 支付模块（留白）
# ============================================================
# TODO: 正式接入支付宝/微信支付：
#   1. create_order 后调用支付平台下单接口，返回支付二维码/跳转链接；
#   2. 配置支付平台异步回调地址（如 POST /api/orders/{order_id}/notify），
#      回调中校验签名后调用 mark_order_paid 更新订单；
#   3. 将本函数替换为真实校验：查询支付平台订单状态。
# 当前占位实现：任何待支付订单调用后都视为已支付（仅用于开发联调）。
def verify_payment(order_id: str) -> bool:
    order = get_order(order_id)
    if not order:
        return False
    if order["status"] == "paid":
        return True
    # ---- 占位：开发阶段直接返回 True，请替换为真实支付状态查询 ----
    return True
