import traceback
from datetime import datetime
from typing import Annotated
from fastapi import Header, HTTPException
from app.config import settings


def verify_api_key(x_api_key: Annotated[str | None, Header()] = None) -> str:
    if not x_api_key:
        raise HTTPException(status_code=401, detail="Thiếu Header X-API-Key")
    if x_api_key != settings.APP_API_KEY:
        raise HTTPException(status_code=403, detail="X-API-Key không hợp lệ")
    return x_api_key


def log_system_error(context: str, exc: Exception) -> None:
    timestamp = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
    msg = f"[{timestamp}] [ERROR] [{context}]: {exc}\n"
    print(msg)
    try:
        with open("error_log.txt", "a", encoding="utf-8") as f:
            f.write(msg + traceback.format_exc() + "\n" + "=" * 50 + "\n")
    except OSError:
        pass