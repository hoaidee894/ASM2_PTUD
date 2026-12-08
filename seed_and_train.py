import os
import joblib
import pandas as pd
from sqlalchemy import select
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from app.database import Base, SessionLocal, engine
from app.models import Order, OrderLog

GLOBAL_SUPERSTORE_SAMPLES = [
    # High Priority
    ("Claire Gute", "Technology / Phones - Cisco Smart Desk Phone, Cordless | Urgent enterprise deployment", "High", "Processing"),
    ("Darrin Van Huff", "Technology / Copiers - Hewlett Packard LaserJet Pro MFP | Critical office outage replacement", "High", "Pending"),
    ("Sean O'Donnell", "Office Supplies / Supplies - Rush shipment Staples Heavy-Duty Box Cutter & Packing Tape", "High", "Pending"),
    ("Brosina Hoffman", "Technology / Machines - Express delivery Brother MFC Laser Printer for event", "High", "Processing"),
    ("Andrew Allen", "Furniture / Tables - Urgent conference table delivery before board meeting", "High", "Pending"),
    ("Irene Maddox", "Technology / Accessories - Immediate replacement Logitech Wireless Presenter & Dongle", "High", "Pending"),
    ("Harold Pawlan", "Office Supplies / Storage - Priority shipment Fellowes Bankers Box File Cartons", "High", "Processing"),
    ("Pete Kriz", "Technology / Phones - High priority 15x Polycom VVX IP Phones for call center", "High", "Pending"),

    # Medium Priority
    ("Kunst Miller", "Furniture / Chairs - HON Olson Leather Task Chair, Black | Standard office order", "Medium", "Pending"),
    ("Joy Smith", "Office Supplies / Paper - Xerox 1908 Multipurpose Copy Paper, 10 Reams", "Medium", "Completed"),
    ("Erica Bern", "Furniture / Bookcases - Bush Somerset Collection Bookcase, Cherry", "Medium", "Pending"),
    ("Aaron Smayling", "Office Supplies / Appliances - Oster 6-Slice Toaster Oven for breakroom", "Medium", "Pending"),
    ("Ken Brennan", "Technology / Accessories - Microsoft Sculpt Ergonomic Keyboard & Mouse", "Medium", "Completed"),
    ("Gene McClure", "Furniture / Furnishings - Luxo Professional Clamp-On Task Lamp", "Medium", "Pending"),
    ("Vivian Mathis", "Office Supplies / Binders - Avery Durable View Binder 3 inch, Pack of 6", "Medium", "Pending"),
    ("Kelly Williams", "Technology / Accessories - Belkin 12-Outlet Surge Protector Strip", "Medium", "Completed"),

    # Low Priority
    ("Sandra Flanagan", "Office Supplies / Labels - Avery Address Labels, White, 750/Pack | No rush", "Low", "Pending"),
    ("Emily Phan", "Office Supplies / Envelopes - Staples Security Tinted Envelopes #10", "Low", "Completed"),
    ("Darren Powers", "Office Supplies / Art - Sanford Prismacolor Colored Pencils, 24/Set", "Low", "Pending"),
    ("Patrick Jones", "Office Supplies / Fasteners - ACCO Binder Clips, Assorted Sizes, Box of 144", "Low", "Pending"),
    ("Ruben Dartt", "Office Supplies / Paper - Memo pads and sticky notes bulk restock", "Low", "Completed"),
    ("Tracy Blumstein", "Furniture / Furnishings - Decorative throw pillow cover for lounge", "Low", "Pending"),
    ("Melanie Bissell", "Office Supplies / Envelopes - Kraft catalog envelopes 9x12, low urgency", "Low", "Pending"),
    ("Shirley Daniels", "Office Supplies / Labels - Barcode inventory stickers roll", "Low", "Completed"),
]


def _map_priority(raw_val: str | None) -> str:
    if not raw_val:
        return "Medium"
    val = str(raw_val).strip().lower()
    if val in {"critical", "high", "urgent"}:
        return "High"
    if val in {"low"}:
        return "Low"
    return "Medium"


def load_superstore_rows() -> list[tuple[str, str, str, str]]:
    csv_candidates = ["Global Superstore.csv", "global_superstore.csv", "superstore.csv"]
    for fname in csv_candidates:
        if os.path.exists(fname):
            df = pd.read_csv(fname, encoding="latin1")
            rows: list[tuple[str, str, str, str]] = []
            for _, r in df.head(100).iterrows():
                customer = str(r.get("Customer Name") or r.get("Customer_Name") or "Superstore Customer")
                cat = str(r.get("Category") or "General")
                subcat = str(r.get("Sub-Category") or r.get("Sub_Category") or "Item")
                prod = str(r.get("Product Name") or r.get("Product_Name") or "Order Item")
                prio = _map_priority(r.get("Order Priority") or r.get("Order_Priority"))
                desc = f"{cat} / {subcat} - {prod}"
                rows.append((customer, desc, prio, "Pending"))
            if rows:
                print(f"Da doc {len(rows)} dong tu file CSV: {fname}")
                return rows
    print("Khong thay file CSV Global Superstore goc -> su dung bo du lieu chuan Global Superstore mau.")
    return GLOBAL_SUPERSTORE_SAMPLES


def seed_database(rows: list[tuple[str, str, str, str]]) -> None:
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    try:
        existing_count = len(list(db.scalars(select(Order).limit(1))))
        if existing_count > 0:
            print("Bang orders da co du lieu, bo qua buoc seed trung.")
            return

        for customer, desc, prio, status in rows:
            order = Order(
                customer_name=customer,
                product_description=desc,
                priority=prio,
                status=status,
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
        print(f"Da import {len(rows)} don hang vao database ASM2_PTUD.")
    finally:
        db.close()


def train_model(rows: list[tuple[str, str, str, str]]) -> None:
    texts = [r[1] for r in rows]
    labels = [r[2] for r in rows]

    pipeline = Pipeline([
        ("vectorizer", TfidfVectorizer(ngram_range=(1, 2), lowercase=True)),
        ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
    ])
    pipeline.fit(texts, labels)

    os.makedirs("model", exist_ok=True)
    out_path = os.path.join("model", "order_priority_model.pkl")
    joblib.dump(pipeline, out_path)
    print(f"Da huan luyen va luu model thanh cong tai: {out_path}")


if __name__ == "__main__":
    dataset = load_superstore_rows()
    seed_database(dataset)
    train_model(dataset)