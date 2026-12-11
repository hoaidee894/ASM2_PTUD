from datetime import datetime
from pydantic import BaseModel, ConfigDict


class OrderBase(BaseModel):
    customer_name: str
    product_description: str = ""
    priority: str = "Medium"
    status: str = "Pending"
    price: float | None = None
    quantity: int | None = None
    ship_mode: str | None = None


class OrderCreate(OrderBase):
    pass


class OrderUpdate(BaseModel):
    customer_name: str | None = None
    product_description: str | None = None
    priority: str | None = None
    status: str | None = None
    price: float | None = None
    quantity: int | None = None
    ship_mode: str | None = None


class OrderRead(OrderBase):
    model_config = ConfigDict(from_attributes=True)

    order_id: int
    confidence: float | None = None
    evaluation_reason: str | None = None
    created_at: datetime


class OrderLogRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    order_id: int
    action: str
    draft_email: str | None = None
    status: str
    error_message: str | None = None
    processing_time_ms: int
    created_at: datetime