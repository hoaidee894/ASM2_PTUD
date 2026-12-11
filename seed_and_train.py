import json
import os
from typing import Iterable
import joblib
import pandas as pd
from sqlalchemy import select
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from app.database import Base, SessionLocal, engine
from app.models import Order, OrderLog

GLOBAL_SUPERSTORE_SAMPLES: list[tuple[str, str, str, str]] = [
    ("Claire Gute", "Technology / Phones - Cisco Smart Desk Phone, Cordless | Urgent enterprise deployment", "High", "Pending"),
    ("Darrin Van Huff", "Technology / Copiers - Hewlett Packard LaserJet Pro MFP | Critical office outage replacement", "High", "Pending"),
    ("Sean O'Donnell", "Office Supplies / Supplies - Rush shipment Staples Heavy-Duty Box Cutter & Packing Tape", "High", "Pending"),
    ("Kunst Miller", "Furniture / Chairs - HON Olson Leather Task Chair, Black | Standard office order", "Medium", "Pending"),
    ("Joy Smith", "Office Supplies / Paper - Xerox 1908 Multipurpose Copy Paper, 10 Reams", "Medium", "Completed"),
    ("Sandra Flanagan", "Office Supplies / Labels - Avery Address Labels, White, 750/Pack | No rush", "Low", "Pending"),
    ("Emily Phan", "Office Supplies / Envelopes - Staples Security Tinted Envelopes #10", "Low", "Completed"),
]


def _map_priority(raw_val: object) -> str:
    if raw_val is None or pd.isna(raw_val):
        return "Medium"
    val = str(raw_val).strip().lower()
    if val in {"critical", "high", "urgent"}:
        return "High"
    if val in {"low"}:
        return "Low"
    return "Medium"


def _build_description(row: pd.Series) -> str:
    cat = str(row.get("Category") or "General").strip()
    subcat = str(row.get("Sub-Category") or row.get("Sub_Category") or "Item").strip()
    prod = str(row.get("Product Name") or row.get("Product_Name") or "Order Item").strip()
    ship_mode = str(row.get("Ship Mode") or row.get("Ship_Mode") or "").strip()
    if ship_mode:
        return f"{cat} / {subcat} - {prod} ({ship_mode})"
    return f"{cat} / {subcat} - {prod}"


def load_superstore_df(max_rows: int | None = None) -> pd.DataFrame | None:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    file_candidates = [
        (os.path.join(base_dir, "Global Superstore.txt"), "\t"),
        ("Global Superstore.txt", "\t"),
        (os.path.join(base_dir, "Global Superstore.csv"), ","),
        ("Global Superstore.csv", ","),
        ("global_superstore.csv", ","),
        ("superstore.csv", ","),
    ]
    seen: set[str] = set()
    for fname, sep in file_candidates:
        if fname in seen or not os.path.exists(fname):
            continue
        seen.add(fname)
        try:
            df = pd.read_csv(fname, sep=sep, encoding="utf-8", low_memory=False)
        except UnicodeDecodeError:
            df = pd.read_csv(fname, sep=sep, encoding="latin1", low_memory=False)

        prio_col = "Order Priority" if "Order Priority" in df.columns else (
            "Order_Priority" if "Order_Priority" in df.columns else None
        )
        if prio_col:
            df = df[df[prio_col].notna()].copy()

        if max_rows is not None and len(df) > max_rows:
            df = df.sample(n=max_rows, random_state=42)

        print(f"Da doc {len(df)} dong tu file: {fname}")
        return df

    print("Khong thay file Global Superstore goc -> se dung bo du lieu mau fallback.")
    return None


def df_to_order_rows(df: pd.DataFrame | None, limit: int | None = None) -> list[tuple[str, str, str, str]]:
    if df is None or df.empty:
        return GLOBAL_SUPERSTORE_SAMPLES

    sub_df = df if limit is None or len(df) <= limit else df.sample(n=limit, random_state=42)
    rows: list[tuple[str, str, str, str]] = []
    for _, r in sub_df.iterrows():
        customer = str(r.get("Customer Name") or r.get("Customer_Name") or "Superstore Customer").strip()
        desc = _build_description(r)
        raw_prio = r.get("Order Priority") if "Order Priority" in r else r.get("Order_Priority")
        prio = _map_priority(raw_prio)
        rows.append((customer, desc, prio, "Pending"))
    return rows


def seed_database(
    rows: Iterable[tuple[str, str, str, str]],
    batch_size: int = 1000,
    skip_duplicates: bool = True,
) -> None:
    Base.metadata.create_all(bind=engine)
    row_list = list(rows)
    db = SessionLocal()
    try:
        existing_keys: set[tuple[str, str]] = set()
        if skip_duplicates:
            existing_rows = db.execute(
                select(Order.customer_name, Order.product_description)
            ).all()
            existing_keys = {(r[0], r[1]) for r in existing_rows}

        to_insert: list[tuple[str, str, str, str]] = []
        for item in row_list:
            key = (item[0], item[1])
            if skip_duplicates and key in existing_keys:
                continue
            to_insert.append(item)
            existing_keys.add(key)

        if not to_insert:
            print("Khong co dong moi nao can nap them vao database.")
            return

        inserted_total = 0
        for start in range(0, len(to_insert), batch_size):
            chunk = to_insert[start : start + batch_size]
            for customer, desc, prio, status in chunk:
                order = Order(
                    customer_name=customer,
                    product_description=desc,
                    priority=prio,
                    status=status,
                    confidence=90.0,
                    evaluation_reason="Nạp từ dữ liệu lịch sử Global Superstore",
                )
                db.add(order)
                db.flush()
                db.add(
                    OrderLog(
                        order_id=order.order_id,
                        action=f"Seed Global Superstore ({prio})",
                        status="completed",
                        processing_time_ms=1,
                    )
                )
            db.commit()
            inserted_total += len(chunk)
            print(f"Da nap {inserted_total}/{len(to_insert)} don hang moi...")

        print(f"Hoan tat nap du lieu! Da them {inserted_total} don hang vao ASM2_PTUD.")
    finally:
        db.close()


def train_model(df: pd.DataFrame | None, train_limit: int | None = None) -> None:
    if df is not None and not df.empty:
        train_df = (
            df
            if train_limit is None or len(df) <= train_limit
            else df.sample(n=train_limit, random_state=42)
        )
        texts = [_build_description(r) for _, r in train_df.iterrows()]
        raw_col = "Order Priority" if "Order Priority" in train_df.columns else "Order_Priority"
        labels = [_map_priority(val) for val in train_df[raw_col]]
    else:
        texts = [r[1] for r in GLOBAL_SUPERSTORE_SAMPLES]
        labels = [r[2] for r in GLOBAL_SUPERSTORE_SAMPLES]

    metrics: dict[str, object] = {
        "model_name": "TF-IDF + LogisticRegression",
        "total_samples": len(texts),
        "train_samples": len(texts),
        "test_samples": 0,
        "accuracy": None,
        "f1_macro": None,
        "classes": sorted(list(set(labels))),
    }

    if len(set(labels)) >= 2 and len(texts) >= 20:
        X_train, X_test, y_train, y_test = train_test_split(
            texts, labels, test_size=0.2, random_state=42, stratify=labels
        )
    else:
        X_train, y_train = texts, labels
        X_test, y_test = [], []

    pipeline = Pipeline([
        ("vectorizer", TfidfVectorizer(ngram_range=(1, 2), lowercase=True, min_df=2, sublinear_tf=True)),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
    ])
    pipeline.fit(X_train, y_train)

    if X_test:
        preds = pipeline.predict(X_test)
        acc = float(accuracy_score(y_test, preds))
        f1_m = float(f1_score(y_test, preds, average="macro", zero_division=0))
        metrics["train_samples"] = len(X_train)
        metrics["test_samples"] = len(X_test)
        metrics["accuracy"] = round(acc * 100, 2)
        metrics["f1_macro"] = round(f1_m * 100, 2)
        print(f"Accuracy tren tap test ({len(X_test)} mau): {acc:.4f} ({metrics['accuracy']}%)")
        print(f"Macro F1 tren tap test: {f1_m:.4f} ({metrics['f1_macro']}%)")
        print(classification_report(y_test, preds, zero_division=0))

    os.makedirs("model", exist_ok=True)
    out_path = os.path.join("model", "order_priority_model.pkl")
    metrics_path = os.path.join("model", "model_metrics.json")
    joblib.dump(pipeline, out_path)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"Da huan luyen va luu model tai: {out_path}")
    print(f"Da luu chi so danh gia tai: {metrics_path}")


if __name__ == "__main__":
    raw_df = load_superstore_df(max_rows=None)
    seed_rows = df_to_order_rows(raw_df, limit=None)
    seed_database(seed_rows, batch_size=1000, skip_duplicates=True)
    train_model(raw_df, train_limit=None)