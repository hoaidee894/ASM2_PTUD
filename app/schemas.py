from datetime import datetime
from pydantic import BaseModel, ConfigDict, Field


class OrderCreate(BaseModel):
    customer_name: str = Field(..., min_length=2, max_length=120)
    product_description: str = Field(..., min_length=3, max_length=2000)
    priority: str | None = Field(default=None)
    status: str = Field(default="Pending", max_length=30)


class OrderUpdate(BaseModel):
    customer_name: str | None = Field(default=None, min_length=2, max_length=120)
    product_description: str | None = Field(default=None, min_length=3, max_length=2000)
    priority: str | None = None
    status: str | None = None


class OrderLogRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    order_id: int
    action: str
    draft_email: str | None
    status: str
    error_message: str | None
    processing_time_ms: int
    created_at: datetime


class OrderRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    order_id: int
    customer_name: str
    product_description: str
    priority: str
    status: str
    created_at: datetime
    logs: list[OrderLogRead] = []