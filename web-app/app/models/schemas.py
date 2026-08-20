from typing import Optional

from pydantic import BaseModel


class TaskCreateResponse(BaseModel):
    task_id: str
    status: str


class TaskStatusResponse(BaseModel):
    task_id: str
    status: str
    progress: Optional[float] = None
    result_url: Optional[str] = None
    error: Optional[str] = None
    order: Optional[dict] = None


class UsageResponse(BaseModel):
    free_mode: bool
    free_daily_limit: int
    used_today: int
    remaining: int
    price_per_image: float
