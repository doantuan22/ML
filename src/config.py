"""Cấu hình chung: đường dẫn, cột, ngưỡng, lưới siêu tham số, bảng lá -> hành động.
Mọi con số có thể chỉnh sau EDA đều nằm ở đây (roadmap mục 2.2, 3.2, 4.1, 5, 7)."""
import os
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------- Đường dẫn
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"   # chỉ chứa 2 bảng sạch (mỗi bảng .parquet cho code, .csv để xem)
NIGHTLY_CACHE = ROOT / "data" / "cache" / "nightly.parquet"   # bảng tạm theo đêm, tính lại được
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

URGENT_MAX_RATING = 2          # Rating <= 2 -> urgent = 1
SENTIMENT_CLASSES = ["Tieu_cuc", "Trung_lap", "Tich_cuc"]

# ---------------------------------------------------------------- Làm sạch (mục 3.1)
ADR_MAX = 1000                 # adr > 1000 là phi lý
MAX_GUESTS = 5                 # 1 đơn = 1 phòng: EDA cho thấy số khách nhảy từ 5 lên 6-55 (gõ nhầm hoặc đơn giữ chỗ giá 0)
MEAL_ALIASES = {"Undefined": "SC"}   # tài liệu bộ dữ liệu: Undefined/SC đều là "không kèm bữa ăn"
COUNTRY_MISSING = "Unknown"    # không điền PRT: đơn thiếu country hủy ít hơn hẳn đơn PRT (xem EDA mục 1.2)
LEAK_COLS = ["reservation_status", "reservation_status_date", "assigned_room_type"]
DROP_AFTER_LABEL = LEAK_COLS + ["agent", "company"]

# ---------------------------------------------------------------- Đặc trưng xac_suat_huy, thoi_diem_huy, luat_rui_ro_huy (mục 5)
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
# Nhóm đặc trưng thêm cho review (cam_xuc, so_sao): vài con số tính trên cả review, ghép cạnh TF-IDF (features.TextFeatures)
TEXT_EXTRA_TASKS = ("cam_xuc", "so_sao")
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
# Nhóm bật mặc định của từng bài, chọn trên validation (docs/train_12262026.md). Các nhóm còn lại không giúp bài nào.
EXTRA_DEFAULTS = {"xac_suat_huy": ["them_dai_ly", "them_lich"], "so_sao": ["them_khen_che"]}
# Cột ghi ở trạng thái cuối của đơn (chưa biết lúc dự đoán): bản chính bỏ, bản _alt dùng để làm mốc.
CHANGEABLE_FEATURES = ["booking_changes", "days_in_waiting_list", "required_car_parking_spaces"]
USE_CHANGEABLE = False

# Cột bị cắt ngoại lệ bằng IQRClipper (chỉ trong pipeline tuyến tính).
# days_in_waiting_list có Q1 = Q3 = 0 -> IQR = 0 -> cắt sẽ biến cả cột thành 0 (xem EDA),
# nên không đưa vào danh sách cắt (quyết định sau EDA, ghi trong docs/ghi_chu_bao_cao.md).
IQR_COLS = ["lead_time", "adr", "total_nights"]
IQR_K = 1.5
COUNTRY_MAX_CATEGORIES = 11

# ---------------------------------------------------------------- Ngưỡng rủi ro xac_suat_huy (mục 5), chọn trên validation
HIGH_RISK_PRECISION = 0.80     # ngưỡng Cao: xác suất nhỏ nhất có precision lớp Hủy >= 0.80
LOW_RISK_CANCEL_RATE = 0.07    # ngưỡng Thấp: xác suất lớn nhất mà dưới đó tỷ lệ hủy thực <= 7%

# ---------------------------------------------------------------- luat_rui_ro_huy: cây luật và bảng lá -> hành động
RULE_TREE_DEPTH = 4
RULE_TREE_MIN_LEAF = 200
# Lá Cao / Thấp dùng cùng thước đo với ngưỡng rủi ro xac_suat_huy. Quy tắc đầu tiên khớp được chọn.
LEAF_ACTION_RULES = [
    (f"cancel_rate >= {HIGH_RISK_PRECISION} and share_group >= 0.5", "Liên hệ trưởng đoàn / đại lý xác nhận danh sách"),
    (f"cancel_rate >= {HIGH_RISK_PRECISION} and share_no_deposit >= 0.5", "Đề nghị yêu cầu đặt cọc"),
    (f"cancel_rate >= {HIGH_RISK_PRECISION}", "Gọi điện xác nhận"),
    (f"cancel_rate > {LOW_RISK_CANCEL_RATE}", "Gửi email / SMS nhắc xác nhận"),
    ("True", "Không cần hành động"),
]

# ---------------------------------------------------------------- Bảng theo đêm, du_bao_phong (mục 3.1, 5)
NIGHT_START = pd.Timestamp("2015-07-15")
NIGHT_END = pd.Timestamp("2017-08-31")
HORIZONS = [7, 14, 30]
# Mô hình mốc k dùng otb_k, otb_(k+7), otb_(k+14) -> cần các lag 7, 14, 21, 28, 30, 37, 44
OTB_LAGS = sorted({7, 14, 21, 30} | {k + d for k in HORIZONS for d in (0, 7, 14)})
# du_bao_phong chia theo thời gian: train < DU_BAO_PHONG_VAL_START <= validation < DU_BAO_PHONG_TEST_START <= test
DU_BAO_PHONG_VAL_START = pd.Timestamp("2016-09-01")
DU_BAO_PHONG_TEST_START = pd.Timestamp("2017-03-01")
# Khoảng đêm bất thường cần bỏ (hotel, từ ngày, đến ngày). Chốt sau EDA:
# City Hotel 15/7 -> 4/8/2015 chỉ 6-64 phòng/đêm giữa mùa cao điểm (cùng kỳ 2016 ~ 200, Resort cùng lúc gần kín)
# -> giai đoạn hệ thống của City Hotel mới bắt đầu ghi dữ liệu. Các đêm thấp đơn lẻ mùa đông là nhu cầu thật
# (otb_7 thấp tương ứng) nên giữ.
ANOMALY_NIGHTS: list[tuple[str, str, str]] = [("City Hotel", "2015-07-15", "2015-08-04")]
ANOMALY_RATIO = 0.5            # EDA: đêm có occupied < 50% trung vị 28 ngày quanh nó -> bất thường
CAPACITY_QUANTILE = 0.99
MARGIN_QUANTILE = 0.90         # biên an toàn khi nhận thêm đơn: đủ che 90% số đêm đoán thiếu trên validation

# ---------------------------------------------------------------- Văn bản (mục 3.2)
TEXT_MAX_FEATURES = 10000
TEXT_MIN_DF = 2
THEME_MAX_FEATURES = 2000
THEME_MIN_DF = 5
N_THEMES = 8                   # chọn bằng tay trong 6..10 sau khi xem bảng phương sai và từ khóa
URGENT_RECALL = 0.90           # ngưỡng review_khan (chọn trên validation): xác suất lớn nhất mà recall lớp khẩn >= 0.90
THEME_TREE_DEPTH = 4
# Tên chủ đề đặt thủ công sau khi xem top từ (điền sau khi chạy chu_de_phan_nan). Khóa: số thứ tự thành phần.
THEME_NAMES: dict[int, str] = {}
THEME_SIGN: dict[int, int] = {}  # đổi dấu thành phần để đầu dương là đầu có nghĩa (1 hoặc -1)

# ---------------------------------------------------------------- Mô hình chính của từng bài
# Ứng dụng và đánh giá cả chuỗi dùng mô hình đã chốt có tên này (models/final/<bài>__<tên>.pkl).
MAIN_ALGO = {
    "xac_suat_huy": "random_forest", "thoi_diem_huy": "random_forest", "luat_rui_ro_huy": "decision_tree",
    "du_bao_phong_k7": "ridge", "du_bao_phong_k14": "ridge", "du_bao_phong_k30": "ridge",
    "review_khan": "logistic", "cam_xuc": "softmax", "so_sao": "lasso", "chu_de_phan_nan": "pca",
    "luat_chu_de": "logistic",
}

# ---------------------------------------------------------------- Lưới siêu tham số (mục 4.1)
# logistic, softmax, ridge, lasso train bằng mini-batch gradient descent (viết trong từng src/train_*.py): lưới gồm learning rate
_LOGIT = {"learning_rate": [0.001, 0.01, 0.1], "alpha": [1e-5, 1e-4, 1e-3], "class_weight": [None, "balanced"]}
GRIDS = {
    "dummy": {},
    "logistic": _LOGIT,
    "softmax": _LOGIT,
    "decision_tree": {"criterion": ["gini", "entropy"], "max_depth": [3, 4, 5, 6, 8],
                      "min_samples_leaf": [20, 50, 200], "class_weight": [None, "balanced"]},
    "random_forest": {"max_features": ["sqrt", 0.2], "min_samples_leaf": [2, 5, 10],
                      "class_weight": [None, "balanced"]},
    "ridge": {"learning_rate": [0.001, 0.01], "alpha": [1e-4, 1e-3, 1e-2, 1e-1]},
    "lasso": {"learning_rate": [0.001, 0.01], "alpha": [1e-5, 1e-4, 1e-3, 1e-2]},
    "pca": {"n_components": [6, 7, 8, 9, 10]},
}
GRID_OVERRIDES = {
    ("lasso", "so_sao"): {"learning_rate": [0.01, 0.1], "alpha": [1e-6, 1e-5, 1e-4]},
    ("decision_tree", "luat_rui_ro_huy"): {"max_depth": [3, 4], "min_samples_leaf": [200]},
}


def grid_for(algo, task):
    return GRID_OVERRIDES.get((algo, task), GRIDS[algo])
