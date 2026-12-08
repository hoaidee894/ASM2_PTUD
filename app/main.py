from pathlib import Path
from fastapi import BackgroundTasks, Depends, FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.ai_service import run_high_priority_email_task
from app.database import Base, engine, get_db
from app.ml_service import predict_priority
from app.models import Order, OrderLog
from app.schemas import OrderCreate, OrderLogRead, OrderRead, OrderUpdate
from app.security import verify_api_key

BASE_DIR = Path(__file__).resolve().parent.parent
app = FastAPI(title="ASM2_PTUD - Hệ thống Phân loại & Đánh giá Đơn hàng AI")

try:
    Base.metadata.create_all(bind=engine)
except Exception as e:
    print(f"[Warning] DB init: {e}")

app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


def _create_order_flow(
    db: Session,
    background_tasks: BackgroundTasks,
    customer_name: str,
    product_description: str,
    priority_input: str | None,
    status: str = "Pending",
) -> Order:
    if not priority_input or priority_input == "Auto":
        resolved_priority = predict_priority(product_description)
        mode_text = "ML tự động phân loại"
    else:
        resolved_priority = priority_input
        mode_text = "Chọn thủ công"

    order = Order(
        customer_name=customer_name.strip(),
        product_description=product_description.strip(),
        priority=resolved_priority,
        status=status,
    )
    db.add(order)
    db.commit()
    db.refresh(order)

    db.add(
        OrderLog(
            order_id=order.order_id,
            action=f"Phân loại: {resolved_priority} ({mode_text})",
            status="completed",
            processing_time_ms=2,
        )
    )
    db.commit()

    if resolved_priority == "High":
        email_log = OrderLog(
            order_id=order.order_id,
            action="Soạn email tự động cho đơn High Priority",
            status="pending",
        )
        db.add(email_log)
        db.commit()
        db.refresh(email_log)

        background_tasks.add_task(
            run_high_priority_email_task,
            order_id=order.order_id,
            log_id=email_log.id,
        )

    return order


@app.get("/", response_class=HTMLResponse)
def dashboard_page(
    request: Request,
    priority_filter: str = "",
    db: Session = Depends(get_db),
):
    stmt = select(Order).options(selectinload(Order.logs)).order_by(Order.order_id.desc())
    if priority_filter in {"High", "Medium", "Low"}:
        stmt = stmt.where(Order.priority == priority_filter)
    orders = list(db.scalars(stmt))

    all_orders = list(db.scalars(select(Order)))
    stats = {
        "total": len(all_orders),
        "high": sum(1 for o in all_orders if o.priority == "High"),
        "medium": sum(1 for o in all_orders if o.priority == "Medium"),
        "low": sum(1 for o in all_orders if o.priority == "Low"),
    }
    return templates.TemplateResponse(
        "dashboard.html",
        {"request": request, "orders": orders, "stats": stats, "priority_filter": priority_filter},
    )


@app.post("/orders/create")
def create_order_form(
    background_tasks: BackgroundTasks,
    customer_name: str = Form(...),
    product_description: str = Form(...),
    priority: str = Form("Auto"),
    status: str = Form("Pending"),
    db: Session = Depends(get_db),
):
    order = _create_order_flow(db, background_tasks, customer_name, product_description, priority, status)
    return RedirectResponse(url=f"/orders/{order.order_id}", status_code=303)


@app.get("/orders/{order_id}", response_class=HTMLResponse)
def order_detail_page(order_id: int, request: Request, db: Session = Depends(get_db)):
    stmt = select(Order).options(selectinload(Order.logs)).where(Order.order_id == order_id)
    order = db.scalar(stmt)
    if not order:
        raise HTTPException(status_code=404, detail="Không tìm thấy đơn hàng")
    has_pending = any(log.status in {"pending", "running"} for log in order.logs)
    return templates.TemplateResponse(
        "order_detail.html",
        {"request": request, "order": order, "has_pending_task": has_pending},
    )


@app.post("/orders/{order_id}/status")
def update_order_status_form(order_id: int, status: str = Form(...), db: Session = Depends(get_db)):
    order = db.get(Order, order_id)
    if not order:
        raise HTTPException(status_code=404, detail="Không tìm thấy đơn hàng")
    order.status = status
    db.add(OrderLog(order_id=order.order_id, action=f"Đổi trạng thái -> {status}", status="completed"))
    db.commit()
    return RedirectResponse(url=f"/orders/{order_id}", status_code=303)


@app.post("/orders/{order_id}/delete")
def delete_order_form(order_id: int, db: Session = Depends(get_db)):
    order = db.get(Order, order_id)
    if not order:
        raise HTTPException(status_code=404, detail="Không tìm thấy đơn hàng")
    db.delete(order)
    db.commit()
    return RedirectResponse(url="/", status_code=303)


@app.get("/api/orders", response_model=list[OrderRead])
def api_list_orders(db: Session = Depends(get_db)):
    stmt = select(Order).options(selectinload(Order.logs)).order_by(Order.order_id.desc())
    return list(db.scalars(stmt))


@app.post("/api/orders", response_model=OrderRead, status_code=201)
def api_create_order(payload: OrderCreate, background_tasks: BackgroundTasks, db: Session = Depends(get_db)):
    order = _create_order_flow(
        db, background_tasks, payload.customer_name, payload.product_description, payload.priority, payload.status
    )
    stmt = select(Order).options(selectinload(Order.logs)).where(Order.order_id == order.order_id)
    return db.scalar(stmt)


@app.put("/api/orders/{order_id}", response_model=OrderRead)
def api_update_order(order_id: int, payload: OrderUpdate, db: Session = Depends(get_db)):
    order = db.get(Order, order_id)
    if not order:
        raise HTTPException(status_code=404, detail="Không tìm thấy đơn hàng")
    for k, v in payload.model_dump(exclude_unset=True).items():
        setattr(order, k, v)
    db.commit()
    db.refresh(order)
    return order


@app.delete("/api/orders/{order_id}")
def api_delete_order(order_id: int, _: str = Depends(verify_api_key), db: Session = Depends(get_db)):
    order = db.get(Order, order_id)
    if not order:
        raise HTTPException(status_code=404, detail="Không tìm thấy đơn hàng")
    db.delete(order)
    db.commit()
    return {"detail": f"Đã xóa đơn hàng #{order_id}"}


@app.get("/api/admin/logs", response_model=list[OrderLogRead])
def api_admin_logs(_: str = Depends(verify_api_key), db: Session = Depends(get_db)):
    stmt = select(OrderLog).order_by(OrderLog.id.desc()).limit(50)
    return list(db.scalars(stmt))