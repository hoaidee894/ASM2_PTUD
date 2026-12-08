import time
from openai import OpenAI
from app.config import settings
from app.database import SessionLocal
from app.models import Order, OrderLog
from app.security import log_system_error


def generate_high_priority_email(customer_name: str, order_id: int, description: str) -> str:
    if not settings.OPENAI_API_KEY:
        return (
            f"Subject: Xác nhận đơn hàng ưu tiên cao #{order_id}\n\n"
            f"Kính gửi {customer_name},\n"
            f"Đơn hàng #{order_id} ({description}) đang được ưu tiên xử lý sớm nhất."
        )

    client = OpenAI(
        api_key=settings.OPENAI_API_KEY,
        base_url=settings.OPENAI_BASE_URL,
    )
    prompt = (
        f"Hãy soạn một email ngắn gọn, chuyên nghiệp bằng tiếng Việt phản hồi đơn hàng ƯU TIÊN CAO (High):\n"
        f"- Mã đơn hàng: #{order_id}\n"
        f"- Khách hàng: {customer_name}\n"
        f"- Chi tiết đơn hàng: {description}\n"
        f"Có tiêu đề (Subject), xác nhận ưu tiên xử lý nhanh và thông tin hỗ trợ."
    )

    resp = client.chat.completions.create(
        model=settings.OPENAI_MODEL,
        messages=[
            {"role": "system", "content": "Bạn là trợ lý CSKH chuyên nghiệp xử lý đơn hàng ưu tiên cao."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.5,
        max_tokens=600,
    )
    return resp.choices[0].message.content or "Không nhận được nội dung email."


def run_high_priority_email_task(order_id: int, log_id: int) -> None:
    db = SessionLocal()
    started = time.perf_counter()
    try:
        order = db.get(Order, order_id)
        log_entry = db.get(OrderLog, log_id)
        if not order or not log_entry:
            return

        log_entry.status = "running"
        db.commit()

        draft = generate_high_priority_email(
            customer_name=order.customer_name,
            order_id=order.order_id,
            description=order.product_description,
        )

        elapsed_ms = int((time.perf_counter() - started) * 1000)
        log_entry.draft_email = draft
        log_entry.status = "completed"
        log_entry.processing_time_ms = elapsed_ms
        db.commit()
    except Exception as exc:
        db.rollback()
        log_system_error(f"Background Email Order #{order_id}", exc)
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        log_entry = db.get(OrderLog, log_id)
        if log_entry:
            log_entry.status = "failed"
            log_entry.error_message = str(exc)
            log_entry.processing_time_ms = elapsed_ms
            db.commit()
    finally:
        db.close()