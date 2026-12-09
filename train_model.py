from pathlib import Path
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH = MODEL_DIR / "order_priority_model.pkl"

# Dữ liệu huấn luyện song ngữ (Tiếng Việt + Tiếng Anh) đa dạng tình huống
TRAIN_DATA = [
    # ================= HIGH PRIORITY =================
    # Tiếng Việt - Khẩn cấp / Hỏa tốc / Sự cố nghiêm trọng
    ("Đơn hàng gấp cần giao ngay trong ngày", "High"),
    ("Giao hỏa tốc trước 10h sáng mai cho khách VIP", "High"),
    ("Sự cố hệ thống khẩn cấp cần thay thiết bị ngay lập tức", "High"),
    ("Server bị sập cần gửi ổ cứng thay thế gấp", "High"),
    ("Khách hàng đang chờ tại sự kiện giao gấp trong 2 giờ", "High"),
    ("Đơn hàng ưu tiên cao xuất kho ngay bây giờ", "High"),
    ("Cần xử lý khẩn đơn lỗi cho đối tác lớn", "High"),
    ("Báo động đỏ hệ thống mạng đứt kết nối cần router gấp", "High"),
    ("Yêu cầu giao siêu tốc trong hôm nay", "High"),
    ("Đơn bù hàng bị thiếu giao gấp kẻo trễ hợp đồng", "High"),
    ("Máy chủ ngừng hoạt động cần linh kiện khẩn cấp", "High"),
    ("Khách yêu cầu giao hỏa tốc nội thành ngay", "High"),
    ("Đơn hàng cực kỳ quan trọng ưu tiên xử lý trước", "High"),
    ("Cần gấp 20 bộ thiết bị cho buổi khai trương ngày mai", "High"),
    ("Lỗi nghiêm trọng dây chuyền sản xuất cần cảm biến gấp", "High"),
    ("Giao ngay lập tức không được trễ hẹn", "High"),
    ("Đơn hàng VIP cần chuyển phát nhanh hỏa tốc", "High"),
    ("Thay thế nguồn UPS bị cháy khẩn cấp cho phòng máy", "High"),
    ("Đơn hàng bồi thường khách khiếu nại giao gấp", "High"),
    ("Cần nhận hàng trước giờ bay chiều nay", "High"),
    ("Don hang gap can giao ngay trong ngay", "High"),
    ("Giao hoa toc khan cap cho khach hang", "High"),
    # Tiếng Anh - Urgent / Critical / Rush / Enterprise Outage
    ("Urgent enterprise order - Cisco Smart Desk Phone", "High"),
    ("Critical server rack replacement immediately", "High"),
    ("Emergency network switch for warehouse outage", "High"),
    ("ASAP firewall license renewal system down", "High"),
    ("Urgent UPS battery backup for datacenter", "High"),
    ("Rush delivery needed before 9 AM tomorrow", "High"),
    ("Express shipping required for VIP client launch", "High"),
    ("High priority production line component failure", "High"),
    ("Immediate dispatch needed for broken POS terminal", "High"),
    ("Critical medical equipment supply urgent order", "High"),
    ("Same day delivery required emergency replacement", "High"),
    ("Top priority executive order ship immediately", "High"),
    ("System crash replacement motherboard needed ASAP", "High"),
    ("Urgent restock for flagship store opening", "High"),
    ("Expedited overnight shipping critical spare parts", "High"),
    ("Customer escalation urgent replacement unit", "High"),
    ("Priority one incident hardware replacement", "High"),
    ("Need this delivered today urgent deadline", "High"),
    ("Hotfix hardware kit express courier now", "High"),
    ("Emergency cold chain package dispatch immediately", "High"),

    # ================= MEDIUM PRIORITY =================
    # Tiếng Việt - Đơn tiêu chuẩn / Bổ sung định kỳ / Đặt hàng thông thường
    ("Đơn hàng tiêu chuẩn giao trong 2 đến 3 ngày", "Medium"),
    ("Đặt mua 5 bộ bàn phím và chuột cho nhân viên mới", "Medium"),
    ("Bổ sung hàng tồn kho tuần này cho chi nhánh", "Medium"),
    ("Đơn hàng thiết bị văn phòng giao theo lịch bình thường", "Medium"),
    ("Mua thêm 3 màn hình máy tính cho phòng kế toán", "Medium"),
    ("Đặt hàng linh kiện nâng cấp máy trạm tuần sau", "Medium"),
    ("Đơn nhập hàng định kỳ tháng này", "Medium"),
    ("Khách đặt mua laptop làm việc giao giờ hành chính", "Medium"),
    ("Đơn hàng thương mại điện tử giao tiêu chuẩn", "Medium"),
    ("Cần cung cấp 10 ghế xoay văn phòng trong tuần", "Medium"),
    ("Đặt mua máy in laser cho bộ phận hành chính", "Medium"),
    ("Đơn hàng phụ kiện điện thoại giao bình thường", "Medium"),
    ("Bổ sung vật tư đóng gói cho kho hàng", "Medium"),
    ("Đặt bộ phát wifi cho tầng 2 văn phòng", "Medium"),
    ("Đơn hàng khách doanh nghiệp giao theo tiến độ", "Medium"),
    ("Mua thêm cáp mạng và đầu bấm RJ45", "Medium"),
    ("Đơn đặt hàng thiết bị hội nghị trực tuyến", "Medium"),
    ("Cấp phát tai nghe và webcam cho nhóm dự án", "Medium"),
    ("Đơn hàng gia dụng giao trong vài ngày tới", "Medium"),
    ("Đặt hàng theo báo giá đã duyệt tuần trước", "Medium"),
    ("Don hang tieu chuan giao binh thuong", "Medium"),
    ("Dat mua thiet bi van phong giao trong tuan", "Medium"),
    # Tiếng Anh - Standard / Regular / Normal Business Orders
    ("Standard office stationery and printer paper order", "Medium"),
    ("Need 5 enterprise switches delivered next week", "Medium"),
    ("Regular desk chair order for new hires", "Medium"),
    ("Standard office keyboard and mouse set", "Medium"),
    ("Monthly printer ink and toner cartridge refill", "Medium"),
    ("Normal shipping order for 4 computer monitors", "Medium"),
    ("Scheduled restock for retail branch inventory", "Medium"),
    ("Standard business laptop order for marketing team", "Medium"),
    ("Regular purchase order for barcode scanners", "Medium"),
    ("Routine replacement of office docking stations", "Medium"),
    ("Standard delivery conference room webcam", "Medium"),
    ("Order 15 ergonomic chairs standard freight", "Medium"),
    ("Normal priority restock of USB-C hubs", "Medium"),
    ("Weekly warehouse packaging materials order", "Medium"),
    ("Standard commercial order for desk lamps", "Medium"),
    ("Regular fulfillment for online store customer", "Medium"),
    ("Purchase order for 3 office projectors", "Medium"),
    ("Standard transit order for networking cables", "Medium"),
    ("Mid-priority order for backup external drives", "Medium"),
    ("Normal lead time order for tablet stands", "Medium"),

    # ================= LOW PRIORITY =================
    # Tiếng Việt - Mức ưu tiên thấp / Không gấp / Nhỏ lẻ / Tham khảo
    ("Yêu cầu nhỏ với mức ưu tiên thấp", "Low"),
    ("Đơn hàng không gấp giao lúc nào tiện cũng được", "Low"),
    ("Mua bút bi văn phòng số lượng ít không cần vội", "Low"),
    ("Hóa đơn lẻ số lượng ít giao tiết kiệm", "Low"),
    ("Gửi kèm tài liệu giới thiệu sản phẩm khi có chuyến", "Low"),
    ("Yêu cầu gửi catalogue mẫu không gấp", "Low"),
    ("Đơn hàng mức ưu tiên thấp gom đơn giao sau", "Low"),
    ("Mua vài cuốn sổ tay và kẹp giấy không vội", "Low"),
    ("Đặt hàng dự phòng cho quý sau chưa cần ngay", "Low"),
    ("Yêu cầu bổ sung nhãn dán trang trí không khẩn cấp", "Low"),
    ("Gửi hàng mẫu dùng thử miễn phí giao chậm cũng được", "Low"),
    ("Đơn hàng nhỏ lẻ giao tiết kiệm chi phí", "Low"),
    ("Khách dặn giao cuối tháng cũng được không gấp", "Low"),
    ("Yêu cầu cấp thêm dây đeo thẻ nhân viên dự phòng", "Low"),
    ("Mua đồ trang trí bàn làm việc không ưu tiên", "Low"),
    ("Đơn hàng nội bộ chưa cần dùng tới ngay", "Low"),
    ("Gửi ấn phẩm quảng cáo và tờ rơi định kỳ", "Low"),
    ("Yêu cầu nhỏ lẻ không ảnh hưởng vận hành", "Low"),
    ("Đặt trước vật tư cho năm sau không vội", "Low"),
    ("Giao hàng tiết kiệm chậm vài ngày không sao", "Low"),
    ("Yeu cau nho voi muc uu tien thap", "Low"),
    ("Don hang khong gap giao tiet kiem", "Low"),
    # Tiếng Anh - Low Priority / No Rush / Minor / Economy
    ("Routine quarterly survey feedback booklet", "Low"),
    ("General catalog brochure request no rush", "Low"),
    ("Optional newsletter feedback note and flyer", "Low"),
    ("Low priority minor request for spare stickers", "Low"),
    ("No rush economy shipping for sample swatches", "Low"),
    ("Non-urgent informational pamphlet delivery", "Low"),
    ("Small low priority order for extra notebooks", "Low"),
    ("Whenever convenient delivery for promotional pens", "Low"),
    ("Economy freight order for next quarter stock", "Low"),
    ("Minor accessory request no deadline", "Low"),
    ("Low urgency order for breakroom supplies", "Low"),
    ("Free sample kit request standard slow mail", "Low"),
    ("Deferred delivery order for archive folders", "Low"),
    ("Not urgent spare mouse pad order", "Low"),
    ("Low priority internal request for name badges", "Low"),
    ("Optional marketing banner restock next month", "Low"),
    ("Slow shipping economy parcel minor items", "Low"),
    ("Casual restock of sticky notes no hurry", "Low"),
    ("Background inventory item low priority", "Low"),
    ("Small non-critical stationery request", "Low"),
]


def main():
    texts = [t.strip().lower() for t, _ in TRAIN_DATA]
    labels = [label for _, label in TRAIN_DATA]

    pipeline = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                    min_df=1,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    C=2.0,
                    random_state=42,
                ),
            ),
        ]
    )

    pipeline.fit(texts, labels)
    joblib.dump(pipeline, MODEL_PATH)
    print(f"Đã train và lưu model thành công tại: {MODEL_PATH}")


if __name__ == "__main__":
    main()