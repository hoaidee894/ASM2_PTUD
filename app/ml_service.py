from pathlib import Path
import re
import joblib

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "model" / "order_priority_model.pkl"

_pipeline = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None

HIGH_KEYWORDS = [
    "urgent", "critical", "asap", "emergency", "express", "rush", "immediately",
    "outage", "priority one", "hotfix", "expedited", "same day", "vip",
    "gấp", "hỏa tốc", "khẩn", "ngay lập tức", "sự cố", "nghiêm trọng",
    "siêu tốc", "báo động", "ngừng hoạt động", "cực kỳ quan trọng",
    "hoa toc", "khan cap", "don hang gap",
]

LOW_KEYWORDS = [
    "no rush", "no hurry", "low priority", "low urgency", "not urgent",
    "non-urgent", "economy", "whenever convenient", "minor", "optional",
    "brochure", "catalog", "sample", "deferred",
    "ưu tiên thấp", "mức ưu tiên thấp", "không gấp", "không vội", "tiết kiệm",
    "không khẩn cấp", "chưa cần ngay", "giao chậm", "số lượng ít", "nhỏ lẻ",
    "uu tien thap", "khong gap", "tiet kiem",
]


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def _rule_based_priority(clean_text: str) -> str:
    if any(k in clean_text for k in LOW_KEYWORDS):
        return "Low"
    if any(k in clean_text for k in HIGH_KEYWORDS):
        return "High"
    return "Medium"


def predict_priority(description: str) -> str:
    clean_text = _normalize(description)
    if not clean_text:
        return "Medium"

    if _pipeline is not None:
        if hasattr(_pipeline, "predict_proba"):
            probs = _pipeline.predict_proba([clean_text])[0]
            classes = list(_pipeline.classes_)
            best_idx = int(probs.argmax())
            best_label = str(classes[best_idx])
            best_conf = float(probs[best_idx])

            # Nếu model ML đủ tự tin thì lấy thẳng kết quả ML
            if best_conf >= 0.45:
                return best_label
            # Nếu câu chứa từ hoàn toàn lạ khiến ML phân vân, nhờ rule song ngữ chốt
            return _rule_based_priority(clean_text)

        return str(_pipeline.predict([clean_text])[0])

    return _rule_based_priority(clean_text)