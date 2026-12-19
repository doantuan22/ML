"""Cấu hình chung: đường dẫn, cột, ngưỡng, lưới siêu tham số, bảng lá -> hành động.
Mọi con số có thể chỉnh sau EDA đều nằm ở đây (roadmap mục 2.2, 3.2, 4.1, 5, 7)."""
import os
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------- Đường dẫn
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
# Cho phép đổi thư mục mô hình bằng biến môi trường (chạy thử --smoke ghi ra thư mục tạm, không đụng models/).
MODEL_DIR = Path(os.environ.get("HOTEL_ML_MODEL_DIR", ROOT / "models"))
REPORT_DIR = ROOT / "reports"
DOCS_DIR = ROOT / "docs"          # các file markdown cho báo cáo (eda_summary, results_summary, ghi chú)
FIG_DIR = REPORT_DIR / "figures"
RUNS_DIR = MODEL_DIR / "runs"
FINAL_DIR = MODEL_DIR / "final"
# Log chi tiết của từng lần chạy train / validation / chốt / test (src/run_log.py)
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
LEAK_COLS = ["reservation_status", "reservation_status_date", "assigned_room_type"]
DROP_AFTER_LABEL = LEAK_COLS + ["agent", "company"]

# ---------------------------------------------------------------- Đặc trưng xac_suat_huy, thoi_diem_huy, luat_rui_ro_huy (mục 5)
NUM_FEATURES = ["lead_time", "adr", "previous_cancellations", "previous_bookings_not_canceled",
                "total_of_special_requests", "total_nights", "total_guests", "has_children", "has_agent",
                "has_company", "is_repeated_guest"]
CAT_FEATURES = ["deposit_type", "market_segment", "distribution_channel", "customer_type",
                "hotel", "arrival_date_month", "meal", "reserved_room_type"]
COUNTRY_COL = "country"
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
LOW_RISK_CANCEL_RATE = 0.10    # ngưỡng Thấp: xác suất lớn nhất mà dưới đó tỷ lệ hủy thực <= 10%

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

# ---------------------------------------------------------------- Văn bản (mục 3.2)
TEXT_MAX_FEATURES = 10000
TEXT_MIN_DF = 2
SO_SAO_LINEAR_MAX_FEATURES = 2000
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
    "xac_suat_huy": "logistic", "thoi_diem_huy": "softmax", "luat_rui_ro_huy": "decision_tree",
    "du_bao_phong_k7": "ridge", "du_bao_phong_k14": "ridge", "du_bao_phong_k30": "ridge",
    "review_khan": "bernoulli_nb", "cam_xuc": "multinomial_nb", "so_sao": "lasso", "chu_de_phan_nan": "pca",
    "luat_chu_de": "decision_tree",
}

# ---------------------------------------------------------------- Lưới siêu tham số (mục 4.1)
# logistic, softmax, linear_regression, ridge, lasso train bằng mini-batch gradient descent (viết trong từng src/train_*.py): lưới gồm learning rate
_LOGIT = {"learning_rate": [0.001, 0.01, 0.1], "alpha": [1e-5, 1e-4, 1e-3], "class_weight": [None, "balanced"]}
GRIDS = {
    "dummy": {},
    "logistic": _LOGIT,
    "softmax": _LOGIT,
    "decision_tree": {"criterion": ["gini", "entropy"], "max_depth": [3, 4, 5, 6, 8],
                      "min_samples_leaf": [20, 50, 200], "class_weight": [None, "balanced"]},
    "linear_regression": {"learning_rate": [0.001, 0.01, 0.1]},
    "ridge": {"learning_rate": [0.001, 0.01], "alpha": [1e-4, 1e-3, 1e-2, 1e-1]},
    "lasso": {"learning_rate": [0.001, 0.01], "alpha": [1e-5, 1e-4, 1e-3, 1e-2]},
    "bernoulli_nb": {"alpha": [0.1, 0.5, 1.0, 2.0]},
    "multinomial_nb": {"alpha": [0.1, 0.5, 1.0, 2.0], "fit_prior": [True, False]},
    "pca": {"n_components": [6, 7, 8, 9, 10]},
}
GRID_OVERRIDES = {
    ("ridge", "so_sao"): {"learning_rate": [0.01, 0.1], "alpha": [1e-5, 1e-4, 1e-3]},
    ("lasso", "so_sao"): {"learning_rate": [0.01, 0.1], "alpha": [1e-6, 1e-5, 1e-4]},
    ("decision_tree", "luat_rui_ro_huy"): {"max_depth": [3, 4], "min_samples_leaf": [200]},
    ("decision_tree", "luat_chu_de"): {"criterion": ["gini", "entropy"], "max_depth": [3, 4],
                              "min_samples_leaf": [20, 50, 200], "class_weight": ["balanced"]},
}


def grid_for(algo, task):
    return GRID_OVERRIDES.get((algo, task), GRIDS[algo])
