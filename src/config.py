"""Cấu hình chung của 5 task: đường dẫn, cột, nhãn, ngưỡng, lưới siêu tham số. Mọi con số chỉnh được đều nằm ở đây."""
import os
from pathlib import Path

# ---------------------------------------------------------------- Đường dẫn
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"   # chỉ chứa 2 bảng sạch (mỗi bảng .parquet cho code, .csv để xem)
# Cho phép đổi thư mục mô hình bằng biến môi trường (chạy thử --smoke ghi ra thư mục tạm, không đụng models/).
MODEL_DIR = Path(os.environ.get("HOTEL_ML_MODEL_DIR", ROOT / "models"))
REPORT_DIR = ROOT / "reports"
DOCS_DIR = ROOT / "docs"          # các file markdown cho báo cáo (eda_summary, results_summary, ghi chú)
FIG_DIR = REPORT_DIR / "figures"
RUNS_DIR = MODEL_DIR / "runs"
FINAL_DIR = MODEL_DIR / "final"
# Log chi tiết của từng lần chạy train / validation / chốt / test (src/log_run/)
LOG_DIR = MODEL_DIR / "logs"
# True: ghi mọi mini-batch của mọi epoch; False: chỉ ghi batch đầu và batch cuối của mỗi epoch (file nhỏ hơn)
LOG_EVERY_BATCH = True

BOOKING_CSV = RAW_DIR / "hotel_bookings.csv"
REVIEW_CSV = RAW_DIR / "tripadvisor_hotel_reviews.csv"

RANDOM_STATE = 42
# Chia cứng train / validation / test = 70 / 15 / 15 (không dùng cross-validation).
# validation: chọn siêu tham số, ngưỡng, hiệu chỉnh xác suất. test: chỉ dùng một lần ở cuối.
TEST_SIZE = 0.15
VAL_SIZE = 0.15

MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]

# ---------------------------------------------------------------- Nhãn (mục 2.2)
# cancel_timing: gap = arrival_date - reservation_status_date (ngày)
LATE_DAYS = 7      # gap <= 7 hoặc No-Show -> Sat_ngay
EARLY_DAYS = 30    # gap > 30 -> Som; còn lại (8..30) -> Vua
TIMING_CLASSES = ["Som", "Vua", "Sat_ngay"]

URGENT_MAX_RATING = 1          # chỉ 1 sao -> urgent = 1 (khác nhãn "tiêu cực" = 1-2 sao của task cảm xúc)
SENTIMENT_CLASSES = ["Tieu_cuc", "Trung_lap", "Tich_cuc"]

# ---------------------------------------------------------------- Làm sạch (mục 3.1)
ADR_MAX = 1000                 # adr > 1000 là phi lý
MAX_GUESTS = 5                 # 1 đơn = 1 phòng: EDA cho thấy số khách nhảy từ 5 lên 6-55 (gõ nhầm hoặc đơn giữ chỗ giá 0)
MEAL_ALIASES = {"Undefined": "SC"}   # tài liệu bộ dữ liệu: Undefined/SC đều là "không kèm bữa ăn"
COUNTRY_MISSING = "Unknown"    # không điền PRT: đơn thiếu country hủy ít hơn hẳn đơn PRT (xem EDA mục 1.2)
LEAK_COLS = ["reservation_status", "reservation_status_date", "assigned_room_type"]
DROP_AFTER_LABEL = LEAK_COLS + ["agent", "company"]

# ---------------------------------------------------------------- Đặc trưng của xac_suat_huy, thoi_diem_huy
NUM_FEATURES = ["lead_time", "adr", "previous_cancellations", "previous_bookings_not_canceled",
                "total_of_special_requests", "total_nights", "total_guests", "has_children", "has_agent",
                "has_company", "is_repeated_guest"]
CAT_FEATURES = ["deposit_type", "market_segment", "distribution_channel", "customer_type",
                "hotel", "arrival_date_month", "meal", "reserved_room_type"]
COUNTRY_COL = "country"
# Đặc trưng thêm, bật/tắt theo nhóm (ô "them_..." trên giao diện train). Không gộp vào NUM/CAT_FEATURES: hai danh sách
# đó là khóa chia train/val/test (clean.split_bookings), thêm vào sẽ làm đổi tập test.
AGENT_COL = "agent_id"
AGENT_NONE = "Khong_co"        # đơn không qua đại lý
AGENT_MAX_CATEGORIES = 21      # số nhóm đại lý khi one-hot (đại lý ít đơn trên train gộp thành "khác")
EXTRA_GROUPS = {
    "them_dai_ly": [AGENT_COL],
    "them_lich": ["arrival_dow", "booking_dow", "arrival_date_week_number", "stays_in_weekend_nights"],
    "them_gia": ["adr_per_guest", "total_price"],
    "them_lich_su": ["previous_bookings", "previous_cancel_rate"],
}
EXTRA_HELP = {
    "them_dai_ly": "thêm mã đại lý (one-hot các đại lý nhiều đơn nhất trên train)",
    "them_lich": "thêm thứ của ngày đến, thứ của ngày đặt, tuần trong năm, số đêm cuối tuần",
    "them_gia": "thêm giá mỗi khách mỗi đêm và tổng tiền đơn",
    "them_lich_su": "thêm số lần đặt trước đây và tỷ lệ đã hủy trong số đó",
}
# Nhóm đặc trưng thêm cho review (review_khan, cam_xuc, so_sao): vài con số tính trên cả review, ghép cạnh TF-IDF (features.TextFeatures)
TEXT_EXTRA_TASKS = ("review_khan", "cam_xuc", "so_sao")
TEXT_EXTRA_GROUPS = {
    "them_khen_che": ["ty_le_khen", "ty_le_che", "lan_lon_khen_che", "can_bang_khen_che"],
    "them_phu_dinh": ["ty_le_phu_dinh", "ty_le_phu_dinh_tu_khen"],
    "them_do_dai": ["log_so_tu"],
}
TEXT_EXTRA_HELP = {
    "them_khen_che": "thêm tỷ lệ từ khen, từ chê, mức lẫn lộn và cân bằng khen - chê (từ điển Hu & Liu)",
    "them_phu_dinh": "thêm tỷ lệ từ phủ định và tỷ lệ phủ định đứng ngay trước từ khen (not good, not very clean)",
    "them_do_dai": "thêm độ dài review (log số từ)",
}
# Nhóm bật mặc định của từng bài, chọn trên validation
EXTRA_DEFAULTS = {"xac_suat_huy": ["them_dai_ly", "them_lich"],
                  "cam_xuc": ["them_khen_che", "them_phu_dinh", "them_do_dai"],
                  "so_sao": ["them_khen_che"]}
# Cột ghi ở trạng thái cuối của đơn (chưa biết lúc dự đoán): bản chính bỏ, bản _alt dùng để làm mốc.
CHANGEABLE_FEATURES = ["booking_changes", "days_in_waiting_list", "required_car_parking_spaces"]
USE_CHANGEABLE = False

# Cột bị cắt ngoại lệ bằng IQRClipper (chỉ trong pipeline tuyến tính).
# days_in_waiting_list có Q1 = Q3 = 0 -> IQR = 0 -> cắt sẽ biến cả cột thành 0 (xem EDA),
# nên không đưa vào danh sách cắt.
IQR_COLS = ["lead_time", "adr", "total_nights"]
IQR_K = 1.5
COUNTRY_MAX_CATEGORIES = 11

# ---------------------------------------------------------------- Ngưỡng rủi ro xac_suat_huy (mục 5), chọn trên validation
HIGH_RISK_PRECISION = 0.80     # ngưỡng Cao: xác suất nhỏ nhất có precision lớp Hủy >= 0.80
LOW_RISK_CANCEL_RATE = 0.07    # ngưỡng Thấp: xác suất lớn nhất mà dưới đó tỷ lệ hủy thực <= 7%

# ---------------------------------------------------------------- Ghép kết quả các model (src/huy_phong.py, src/danh_gia.py)
CANCEL_THRESHOLD = 0.5         # "Có hủy" khi xác suất hủy (đã hiệu chỉnh) >= 50%
STAR_NEGATIVE = 2.5            # số sao dự đoán < 2.5 mà cảm xúc Tích cực -> mâu thuẫn
STAR_POSITIVE = 3.5            # số sao dự đoán >= 3.5 mà cảm xúc Tiêu cực -> mâu thuẫn

# ---------------------------------------------------------------- Văn bản (mục 3.2)
TEXT_MAX_FEATURES = 10000
TEXT_MIN_DF = 2
URGENT_RECALL = 0.90           # ngưỡng review_khan (chọn trên validation): xác suất lớn nhất mà recall lớp khẩn >= 0.90

# ---------------------------------------------------------------- Mô hình chính của từng bài
# Ứng dụng và đánh giá cả chuỗi dùng mô hình đã chốt có tên này (models/final/<bài>__<tên>.pkl).
MAIN_ALGO = {
    "xac_suat_huy": "random_forest", "thoi_diem_huy": "random_forest",
    "so_sao": "lasso", "cam_xuc": "softmax", "review_khan": "logistic",
}

# ---------------------------------------------------------------- Lưới siêu tham số (mục 4.1)
# logistic, softmax, lasso train bằng mini-batch gradient descent (viết trong từng src/train_*.py): lưới gồm learning rate
_LOGIT = {"learning_rate": [0.001, 0.01, 0.1], "alpha": [1e-5, 1e-4, 1e-3], "class_weight": [None, "balanced"]}
GRIDS = {
    "dummy": {},
    "logistic": _LOGIT,
    "softmax": _LOGIT,
    "random_forest": {"max_features": ["sqrt", 0.2], "min_samples_leaf": [2, 5, 10],
                      "class_weight": [None, "balanced"]},
    "lasso": {"learning_rate": [0.001, 0.01], "alpha": [1e-5, 1e-4, 1e-3, 1e-2]},
}
GRID_OVERRIDES = {
    ("lasso", "so_sao"): {"learning_rate": [0.01, 0.1], "alpha": [1e-6, 1e-5, 1e-4]},
}


def grid_for(algo, task):
    return GRID_OVERRIDES.get((algo, task), GRIDS[algo])
