from pathlib import Path
import joblib

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "model" / "order_priority_model.pkl"

_pipeline = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None


def predict_priority(description: str) -> str:
    if _pipeline is not None:
        return str(_pipeline.predict([description])[0])

    lower = description.lower()
    if any(k in lower for k in ["urgent", "critical", "gấp", "hỏa tốc", "khẩn", "express", "rush"]):
        return "High"
    if any(k in lower for k in ["no rush", "low", "không gấp", "tiết kiệm"]):
        return "Low"
    return "Medium"