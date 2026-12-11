from pathlib import Path

from fastapi import BackgroundTasks, Depends, FastAPI, Form, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from app.ai_service import run_high_priority_email_task
from app.database import Base, engine, get_db
from app.ml_service import build_order_ai_insights, evaluate_order_priority, get_model_metrics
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

_CACHED_METRICS: dict | None = None
_ORDER_COLUMNS: set[str] = set(Order.__table__.columns.keys())


def _get_cached_metrics() -> dict:
    global _CACHED_METRICS
    if _CACHED_METRICS is None:
        _CACHED_METRICS = get_model_metrics() or {}
    return _CACHED_METRICS


def _count_customer_high_orders(db: Session, customer_name: str) -> int:
    clean_name = (customer_name or "").strip()
    if not clean_name:
        return 0
    stmt = (
        select(func.count())
        .select_from(Order)
        .where(
            func.lower(Order.customer_name) == clean_name.lower(),
            Order.priority == "High",
        )
    )
    return int(db.scalar(stmt) or 0)


def _get_order_stats(db: Session) -> dict[str, int]:
    rows = db.execute(
        select(Order.priority, func.count(Order.order_id)).group_by(Order.priority)
    ).all()
    counts = {"High": 0, "Medium": 0, "Low": 0}
    total = 0
    for prio, cnt in rows:
        c = int(cnt or 0)
        total += c
        if prio in counts:
            counts[prio] = c
    return {
        "total": total,
        "high": counts["High"],
        "medium": counts["Medium"],
        "low": counts["Low"],
    }


def _create_order_flow(
    db: Session,
    background_tasks: BackgroundTasks,
    customer_name: str,
    product_description: str | None,
    priority_input: str | None,
    status: str = "Pending",
    price: float | None = None,
    quantity: int | None = None,
    ship_mode: str | None = None,
) -> Order:
    history_high = _count_customer_high_orders(db, customer_name)
    eval_res = evaluate_order_priority(
        description=product_description,
        customer_name=customer_name,
        price=price,
        quantity=quantity,
        ship_mode=ship_mode,
        history_high_count=history_high,
    )

    if not priority_input or priority_input == "Auto":
        resolved_priority = eval_res.priority
        confidence_val = eval_res.confidence
        reason_text = eval_res.reason
        mode_text = "Tự động đánh giá (AI + Rule)"
    else:
        resolved_priority = priority_input
        confidence_val = 100.0
        reason_text = f"Người dùng chọn thủ công -> {resolved_priority}"
        mode_text = "Chọn thủ công"

    final_desc = (product_description or "").strip() or eval_res.effective_description

    candidate_fields = {
        "customer_name": customer_name.strip(),
        "product_description": final_desc,
        "priority": resolved_priority,
        "status": status,
        "price": price,
        "quantity": quantity,
        "ship_mode": (ship_mode or "").strip() or None,
        "confidence": confidence_val,
        "evaluation_reason": reason_text,
    }
    order_kwargs = {k: v for k, v in candidate_fields.items() if k in _ORDER_COLUMNS}
    order = Order(**order_kwargs)
    db.add(order)
    db.commit()
    db.refresh(order)

    db.add(
        OrderLog(
            order_id=order.order_id,
            action=f"Phân loại: {resolved_priority} ({confidence_val:.1f}%) · {mode_text}",
            draft_email=f"Lý do đánh giá: {reason_text}",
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
    page: int = Query(1, ge=1),
    limit: int = Query(50, ge=1, le=200),
    db: Session = Depends(get_db),
):
    offset = (page - 1) * limit
    stmt = select(Order).order_by(Order.order_id.desc())
    if priority_filter in {"High", "Medium", "Low"}:
        stmt = stmt.where(Order.priority == priority_filter)

    fetched = list(db.scalars(stmt.offset(offset).limit(limit + 1)))
    has_next = len(fetched) > limit
    orders = fetched[:limit]

    model_metrics = _get_cached_metrics()
    return templates.TemplateResponse(
        request=request,
        name="dashboard.html",
        context={
            "orders": orders,
            "stats": None,
            "priority_filter": priority_filter,
            "model_metrics": model_metrics,
            "page": page,
            "limit": limit,
            "has_next": has_next,
        },
    )


@app.post("/orders/create")
def create_order_form(
    background_tasks: BackgroundTasks,
    customer_name: str = Form(...),
    product_description: str = Form(""),
    priority: str = Form("Auto"),
    status: str = Form("Pending"),
    price: str = Form(""),
    quantity: str = Form(""),
    ship_mode: str = Form(""),
    db: Session = Depends(get_db),
):
    try:
        parsed_price = float(price.strip().replace(",", "")) if price and price.strip() else None
        parsed_qty = int(float(quantity.strip())) if quantity and quantity.strip() else None
        order = _create_order_flow(
            db=db,
            background_tasks=background_tasks,
            customer_name=customer_name,
            product_description=product_description,
            priority_input=priority,
            status=status,
            price=parsed_price,
            quantity=parsed_qty,
            ship_mode=ship_mode,
        )
        return RedirectResponse(url=f"/orders/{order.order_id}", status_code=303)
    except Exception as exc:
        db.rollback()
        print(f"[ERROR /orders/create] {type(exc).__name__}: {exc}")
        raise HTTPException(status_code=500, detail=f"Lỗi tạo đơn hàng: {exc}")


@app.get("/orders/{order_id}", response_class=HTMLResponse)
def order_detail_page(order_id: int, request: Request, db: Session = Depends(get_db)):
    stmt = select(Order).options(selectinload(Order.logs)).where(Order.order_id == order_id)
    order = db.scalar(stmt)
    if not order:
        raise HTTPException(status_code=404, detail="Không tìm thấy đơn hàng")
    has_pending = any(log.status in {"pending", "running"} for log in order.logs)
    ai_insights = build_order_ai_insights(order)
    return templates.TemplateResponse(
        request=request,
        name="order_detail.html",
        context={
            "order": order,
            "has_pending_task": has_pending,
            "model_metrics": _get_cached_metrics(),
            "ai_insights": ai_insights,
        },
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
def api_list_orders(
    page: int = Query(1, ge=1),
    limit: int = Query(50, ge=1, le=200),
    db: Session = Depends(get_db),
):
    offset = (page - 1) * limit
    stmt = (
        select(Order)
        .options(selectinload(Order.logs))
        .order_by(Order.order_id.desc())
        .offset(offset)
        .limit(limit)
    )
    return list(db.scalars(stmt))


@app.post("/api/orders", response_model=OrderRead, status_code=201)
def api_create_order(payload: OrderCreate, background_tasks: BackgroundTasks, db: Session = Depends(get_db)):
    order = _create_order_flow(
        db=db,
        background_tasks=background_tasks,
        customer_name=payload.customer_name,
        product_description=payload.product_description,
        priority_input=payload.priority,
        status=payload.status,
        price=payload.price,
        quantity=payload.quantity,
        ship_mode=payload.ship_mode,
    )
    stmt = select(Order).options(selectinload(Order.logs)).where(Order.order_id == order.order_id)
    return db.scalar(stmt)


@app.put("/api/orders/{order_id}", response_model=OrderRead)
def api_update_order(order_id: int, payload: OrderUpdate, db: Session = Depends(get_db)):
    order = db.get(Order, order_id)
    if not order:
        raise HTTPException(status_code=404, detail="Không tìm thấy đơn hàng")
    for k, v in payload.model_dump(exclude_unset=True).items():
        if k in _ORDER_COLUMNS:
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