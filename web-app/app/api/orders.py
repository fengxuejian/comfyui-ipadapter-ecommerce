from fastapi import APIRouter, HTTPException

from app.services import order_service, task_service

router = APIRouter()


@router.post("/orders/{order_id}/verify")
async def verify_order(order_id: str):
    """支付确认（支付模块留白）。

    当前为占位实现：免费模式订单已直接标记 paid；
    关闭 FREE_MODE 后，此接口校验支付状态并触发生成。
    """
    order = order_service.get_order(order_id)
    if not order:
        raise HTTPException(status_code=404, detail="订单不存在")
    if order["status"] == "paid":
        return {"order_id": order_id, "status": "paid"}

    if not order_service.verify_payment(order_id):
        raise HTTPException(status_code=402, detail="支付未完成")

    order_service.mark_order_paid(order_id)
    order_service.consume_quota(order["client_id"])
    task_service.submit_task(order["task_id"])
    return {"order_id": order_id, "status": "paid"}


@router.get("/orders/{order_id}")
async def get_order(order_id: str):
    order = order_service.get_order(order_id)
    if not order:
        raise HTTPException(status_code=404, detail="订单不存在")
    return {
        "id": order["id"],
        "amount": order["amount"],
        "status": order["status"],
    }
