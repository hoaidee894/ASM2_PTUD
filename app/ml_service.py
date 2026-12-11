from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
import re
import joblib

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "model" / "order_priority_model.pkl"
METRICS_PATH = BASE_DIR / "model" / "model_metrics.json"

_pipeline = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None

HIGH_KEYWORDS = [
    "urgent", "critical", "asap", "emergency", "express", "rush", "immediately",
    "outage", "priority one", "hotfix", "expedited", "same day", "vip",
    "gấp", "hỏa tốc", "khẩn", "ngay lập tức", "sự cố", "nghiêm trọng",
    "siêu tốc", "báo động", "ngừng hoạt động", "cực kỳ quan trọng",
    "hoa toc", "khan cap", "don hang gap",
]

MEDIUM_KEYWORDS = [
    "second class", "nhanh", "sớm", "som", "cần xác nhận", "can xac nhan",
    "fragile", "dễ vỡ", "de vo",
]

LOW_KEYWORDS = [
    "no rush", "no hurry", "low priority", "low urgency", "not urgent",
    "non-urgent", "economy", "whenever convenient", "minor", "optional",
    "brochure", "catalog", "sample", "deferred",
    "ưu tiên thấp", "mức ưu tiên thấp", "không gấp", "không vội", "tiết kiệm",
    "không khẩn cấp", "chưa cần ngay", "giao chậm", "số lượng ít", "nhỏ lẻ",
    "uu tien thap", "khong gap", "tiet kiem",
]

PRIORITY_DEVICE_KEYWORDS = [
    "điện thoại", "dien thoai", "phone", "phones", "smartphone",
    "iphone", "samsung", "galaxy", "xiaomi", "oppo", "vivo", "pixel",
    "laptop", "macbook", "ipad", "tablet", "cisco", "hp", "hewlett packard", "brother",
]

HIGH_PRICE_THRESHOLD_VND = 15_000_000.0
HIGH_PRICE_THRESHOLD_USD = 500.0


@dataclass
class PriorityEvaluation:
    priority: str
    confidence: float
    reason: str
    effective_description: str
    probabilities: dict[str, float]
    matched_keywords: list[str]
    low_confidence_warning: dict | None


def get_model_metrics() -> dict:
    default_metrics = {
        "model_name": "TF-IDF + LogisticRegression",
        "accuracy": None,
        "f1_macro": None,
        "train_samples": 0,
        "test_samples": 0,
        "model_loaded": _pipeline is not None,
    }
    candidate_paths = [
        METRICS_PATH,
        Path.cwd() / "model" / "model_metrics.json",
    ]
    for path in candidate_paths:
        if path.exists():
            try:
                with open(path, "r", encoding="utf-8-sig") as f:
                    data = json.load(f)
                if isinstance(data, dict):
                    merged = {**default_metrics, **data}
                    merged["model_loaded"] = _pipeline is not None
                    return merged
            except Exception as exc:
                print(f"[Warning] Failed to read {path}: {exc}")
    return default_metrics


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def _is_high_price(price: float | None) -> bool:
    if price is None or price <= 0:
        return False
    if price <= 5000:
        return price >= HIGH_PRICE_THRESHOLD_USD
    return price >= HIGH_PRICE_THRESHOLD_VND


def _extract_price_from_text(text: str) -> float | None:
    if not text:
        return None
    m_vnd = re.search(r"(\d+(?:[.,]\d+)?)\s*(?:triệu|tr|m)\b", text.lower())
    if m_vnd:
        return float(m_vnd.group(1).replace(",", ".")) * 1_000_000

    m_usd = re.search(r"(?:\$|usd)\s*(\d+(?:[.,]\d+)?)", text.lower())
    if m_usd:
        return float(m_usd.group(1).replace(",", ""))

    m_num = re.search(r"\b(\d{1,3}(?:[.,]\d{3})+|\d{5,})\b", text)
    if m_num:
        raw_num = m_num.group(1).replace(",", "").replace(".", "")
        try:
            return float(raw_num)
        except ValueError:
            return None
    return None


def _rule_based_priority(clean_text: str) -> tuple[str, float, str]:
    if any(k in clean_text for k in LOW_KEYWORDS):
        return "Low", 75.0, "Khớp từ khóa mức ưu tiên thấp / giao tiết kiệm"
    if any(k in clean_text for k in HIGH_KEYWORDS):
        return "High", 80.0, "Khớp từ khóa khẩn cấp / giao nhanh / ưu tiên cao"
    return "Medium", 60.0, "Không có từ khóa khẩn cấp hoặc ưu tiên thấp -> đánh giá Medium"


def _normalize_three_class_probs(raw_probs: dict[str, float]) -> dict[str, float]:
    clean = {
        "High": max(0.0, float(raw_probs.get("High", 0.0))),
        "Medium": max(0.0, float(raw_probs.get("Medium", 0.0))),
        "Low": max(0.0, float(raw_probs.get("Low", 0.0))),
    }
    total = sum(clean.values())
    if total <= 0:
        return {"High": 33.4, "Medium": 33.3, "Low": 33.3}

    pcts = {k: round((v / total) * 100.0, 1) for k, v in clean.items()}
    top_key = max(pcts, key=lambda key: pcts[key])
    diff = round(100.0 - sum(pcts.values()), 1)
    pcts[top_key] = round(max(0.0, pcts[top_key] + diff), 1)
    return pcts


def _fallback_probs_from_label(label: str, conf: float) -> dict[str, float]:
    lbl = label if label in ("High", "Medium", "Low") else "Medium"
    top_c = max(34.0, min(99.0, round(float(conf), 1)))
    rem = round(max(0.0, 100.0 - top_c), 1)
    if lbl == "High":
        p_med = round(rem * 0.65, 1)
        p_low = round(max(0.0, rem - p_med), 1)
        return _normalize_three_class_probs({"High": top_c, "Medium": p_med, "Low": p_low})
    if lbl == "Low":
        p_med = round(rem * 0.65, 1)
        p_high = round(max(0.0, rem - p_med), 1)
        return _normalize_three_class_probs({"High": p_high, "Medium": p_med, "Low": top_c})
    p_high = round(rem * 0.55, 1)
    p_low = round(max(0.0, rem - p_high), 1)
    return _normalize_three_class_probs({"High": p_high, "Medium": top_c, "Low": p_low})


def _build_low_conf_warning(probs: dict[str, float], margin_threshold: float = 12.0) -> dict | None:
    ordered = sorted(probs.items(), key=lambda x: x[1], reverse=True)
    top1_label, top1_val = ordered[0]
    top2_label, top2_val = ordered[1]
    margin = round(top1_val - top2_val, 1)

    if top1_val < 55.0 or margin < margin_threshold:
        return {
            "active": True,
            "margin": margin,
            "top1_label": top1_label,
            "top1_val": top1_val,
            "top2_label": top2_label,
            "top2_val": top2_val,
            "message": (
                f"Độ tin cậy dự đoán chưa cao ({top1_val}%), chênh lệch với lớp '{top2_label}' ({top2_val}%) "
                f"chỉ {margin}%. Nên kiểm tra thủ công trước khi xử lý."
            ),
        }
    return None


def evaluate_without_description(
    customer_name: str | None = None,
    price: float | None = None,
    quantity: int | None = None,
    ship_mode: str | None = None,
    history_high_count: int = 0,
    now: datetime | None = None,
) -> PriorityEvaluation:
    current_dt = now or datetime.now()
    signals: list[str] = []
    score = 0

    high_price = _is_high_price(price)
    if price is not None and price > 0:
        signals.append(f"giá trị {price:,.0f}")
        if high_price:
            score += 3
        elif (price <= 5000 and price >= 150) or (price > 5000 and price >= 3_000_000):
            score += 1

    if quantity is not None and quantity > 0:
        signals.append(f"số lượng {quantity}")
        if quantity >= 20:
            score += 2
        elif quantity >= 5:
            score += 1

    if ship_mode and ship_mode.strip():
        ship_low = ship_mode.strip().lower()
        signals.append(f"giao '{ship_mode.strip()}'")
        if any(k in ship_low for k in ("same day", "first class", "express", "hỏa tốc", "hoa toc", "nhanh")):
            score += 2
        elif any(k in ship_low for k in ("economy", "standard", "tiết kiệm", "tiet kiem")):
            score -= 1

    if history_high_count >= 2:
        score += 2
        signals.append(f"khách có {history_high_count} đơn High trước đó")
    elif history_high_count == 1:
        score += 1
        signals.append("khách từng có 1 đơn High")

    if 8 <= current_dt.hour <= 17:
        score += 1
        signals.append(f"tạo lúc {current_dt.strftime('%H:%M')} (giờ xử lý)")

    synthetic_desc = (
        f"[Đơn tự động không mô tả] Khách: {(customer_name or 'N/A').strip()} | "
        f"Tín hiệu: {', '.join(signals) if signals else 'không có dữ kiện phụ'}"
    )

    if not signals:
        probs = _fallback_probs_from_label("Medium", 50.0)
        return PriorityEvaluation(
            priority="Medium",
            confidence=50.0,
            reason="Không có mô tả và không có dữ kiện phụ (giá/số lượng/lịch sử) -> gán mặc định Medium",
            effective_description=synthetic_desc,
            probabilities=probs,
            matched_keywords=[],
            low_confidence_warning=_build_low_conf_warning(probs),
        )

    if score >= 3:
        conf = round(min(92.0, 72.0 + score * 4.0), 1)
        probs = _fallback_probs_from_label("High", conf)
        return PriorityEvaluation(
            priority="High",
            confidence=conf,
            reason=f"Thiếu mô tả -> ưu tiên High dựa trên: {', '.join(signals)}",
            effective_description=synthetic_desc,
            probabilities=probs,
            matched_keywords=[],
            low_confidence_warning=_build_low_conf_warning(probs),
        )

    if score <= 0:
        probs = _fallback_probs_from_label("Low", 65.0)
        return PriorityEvaluation(
            priority="Low",
            confidence=65.0,
            reason=f"Thiếu mô tả -> ưu tiên Low dựa trên: {', '.join(signals)}",
            effective_description=synthetic_desc,
            probabilities=probs,
            matched_keywords=[],
            low_confidence_warning=_build_low_conf_warning(probs),
        )

    probs = _fallback_probs_from_label("Medium", 64.0)
    return PriorityEvaluation(
        priority="Medium",
        confidence=64.0,
        reason=f"Thiếu mô tả -> đánh giá Medium dựa trên: {', '.join(signals)}",
        effective_description=synthetic_desc,
        probabilities=probs,
        matched_keywords=[],
        low_confidence_warning=_build_low_conf_warning(probs),
    )


def evaluate_order_priority(
    description: str | None,
    customer_name: str | None = None,
    price: float | None = None,
    quantity: int | None = None,
    ship_mode: str | None = None,
    history_high_count: int = 0,
) -> PriorityEvaluation:
    raw_desc = (description or "").strip()
    clean_text = _normalize(raw_desc)
    ship_clean = _normalize(ship_mode or "")
    combined_text = f"{clean_text} {ship_clean}".strip()

    if not clean_text:
        return evaluate_without_description(
            customer_name=customer_name,
            price=price,
            quantity=quantity,
            ship_mode=ship_mode,
            history_high_count=history_high_count,
        )

    matched_high = [k for k in HIGH_KEYWORDS if k in combined_text]
    matched_med = [k for k in MEDIUM_KEYWORDS if k in combined_text]
    matched_low = [k for k in LOW_KEYWORDS if k in combined_text]
    matched_devices = [k for k in PRIORITY_DEVICE_KEYWORDS if k in combined_text]
    matched_keywords = list(dict.fromkeys(matched_high + matched_med + matched_low + matched_devices))

    effective_price = price if price is not None else _extract_price_from_text(clean_text)
    high_price = _is_high_price(effective_price)

    pred_label = "Medium"
    ml_conf = 60.0
    source_desc = f"ML ({_pipeline.__class__.__name__})" if _pipeline is not None else "Rule"
    ml_probs: dict[str, float] | None = None

    if _pipeline is not None and hasattr(_pipeline, "predict_proba"):
        raw_p = _pipeline.predict_proba([clean_text])[0]
        classes = [str(c) for c in _pipeline.classes_]
        ml_probs = _normalize_three_class_probs(
            {classes[i]: float(raw_p[i]) * 100.0 for i in range(len(classes))}
        )
        best_idx = int(raw_p.argmax())
        pred_label = classes[best_idx]
        ml_conf = ml_probs.get(pred_label, round(float(raw_p[best_idx]) * 100.0, 1))

        if ml_conf < 45.0:
            rule_lbl, rule_conf, _ = _rule_based_priority(clean_text)
            pred_label = rule_lbl
            ml_conf = rule_conf
            source_desc = "ML độ tin cậy thấp -> Rule dự phòng"
            ml_probs = _fallback_probs_from_label(pred_label, ml_conf)
    elif _pipeline is not None:
        pred_label = str(_pipeline.predict([clean_text])[0])
        ml_conf = 70.0
        ml_probs = _fallback_probs_from_label(pred_label, ml_conf)
    else:
        pred_label, ml_conf, _ = _rule_based_priority(clean_text)
        ml_probs = _fallback_probs_from_label(pred_label, ml_conf)

    reasons: list[str] = [f"{source_desc} dự đoán {pred_label} (tin cậy {ml_conf}%)"]
    final_label = pred_label
    final_conf = ml_conf

    if matched_devices and high_price and effective_price is not None:
        final_label = "High"
        final_conf = max(ml_conf, 90.0)
        reasons.append(
            f"Ưu tiên High vì có thiết bị/hãng [{', '.join(matched_devices[:3])}] và giá cao ({effective_price:,.0f})"
        )
    elif matched_devices and matched_high:
        final_label = "High"
        final_conf = max(ml_conf, 88.0)
        reasons.append(f"Ưu tiên High vì thiết bị [{', '.join(matched_devices[:3])}] kèm yêu cầu gấp")
    elif high_price and effective_price is not None:
        final_label = "High"
        final_conf = max(ml_conf, 85.0)
        reasons.append(f"Ưu tiên High do giá trị đơn cao ({effective_price:,.0f})")
    elif matched_high and final_label != "High":
        final_label = "High"
        final_conf = max(ml_conf, 82.0)
        reasons.append(f"Nâng lên High do từ khóa khẩn cấp: {', '.join(matched_high[:3])}")
    elif matched_devices and pred_label == "Low":
        final_label = "Medium"
        final_conf = max(ml_conf, 72.0)
        reasons.append(f"Nâng lên Medium vì liên quan thiết bị/hãng [{', '.join(matched_devices[:3])}]")

    if ship_mode and ship_mode.strip():
        ship_low = ship_mode.strip().lower()
        if any(k in ship_low for k in ("same day", "first class", "express", "hỏa tốc", "hoa toc")):
            final_label = "High"
            final_conf = max(final_conf, 86.0)
            reasons.append(f"Hình thức giao nhanh ({ship_mode.strip()})")

    if quantity is not None and quantity >= 10:
        reasons.append(f"Số lượng đặt lớn ({quantity} sản phẩm)")

    if matched_low:
        reasons.append(f"Nhận diện từ khóa ưu tiên thấp: {', '.join(matched_low[:3])}")

    final_probs = dict(ml_probs) if ml_probs else _fallback_probs_from_label(final_label, final_conf)
    if final_probs.get(final_label, 0.0) < final_conf:
        final_probs = _fallback_probs_from_label(final_label, final_conf)
    else:
        final_probs = _normalize_three_class_probs(final_probs)

    return PriorityEvaluation(
        priority=final_label,
        confidence=round(final_conf, 1),
        reason=" | ".join(reasons),
        effective_description=raw_desc,
        probabilities=final_probs,
        matched_keywords=matched_keywords,
        low_confidence_warning=_build_low_conf_warning(final_probs),
    )


def build_order_ai_insights(order) -> dict:
    eval_res = evaluate_order_priority(
        description=getattr(order, "product_description", None),
        customer_name=getattr(order, "customer_name", None),
        price=getattr(order, "price", None),
        quantity=getattr(order, "quantity", None),
        ship_mode=getattr(order, "ship_mode", None),
        history_high_count=0,
    )

    order_prio = getattr(order, "priority", None) or eval_res.priority
    order_conf = getattr(order, "confidence", None)

    if order_conf is not None:
        try:
            conf_val = float(order_conf)
            if 0.0 <= conf_val <= 1.0:
                conf_val = round(conf_val * 100.0, 1)
            probs = dict(eval_res.probabilities)
            if order_prio in probs and probs[order_prio] < conf_val:
                probs = _fallback_probs_from_label(order_prio, conf_val)
            else:
                probs = _normalize_three_class_probs(probs)
        except (TypeError, ValueError):
            probs = eval_res.probabilities
    else:
        probs = eval_res.probabilities

    reasons: list[str] = []
    saved_reason = getattr(order, "evaluation_reason", None)
    if saved_reason:
        reasons.extend([part.strip() for part in str(saved_reason).split(" | ") if part.strip()])
    if eval_res.reason:
        for part in eval_res.reason.split(" | "):
            cleaned = part.strip()
            if cleaned and cleaned not in reasons:
                reasons.append(cleaned)

    return {
        "probabilities": probs,
        "reasons": reasons,
        "matched_keywords": eval_res.matched_keywords,
        "low_confidence_warning": _build_low_conf_warning(probs),
    }


def predict_priority(description: str) -> str:
    return evaluate_order_priority(description=description).priority