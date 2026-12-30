"""Nạp 5 model đã chốt (models/final) và các tên hiển thị dùng chung cho mọi màn hình."""
from src import runs, tasks
from src.config import MAIN_ALGO
from src.danh_gia import predict_reviews
from src.huy_phong import predict_bookings

ALGO = {"random_forest": "Random Forest", "lasso": "Lasso Regression", "softmax": "Softmax Regression",
        "logistic": "Logistic Regression"}
SENTIMENT = {"Tieu_cuc": "Tiêu cực", "Trung_lap": "Trung lập", "Tich_cuc": "Tích cực"}
TIMING = {"Som": "Sớm", "Vua": "Vừa", "Sat_ngay": "Sát ngày"}


def model_label(task):
    """Ví dụ 'Model 1 – Random Forest': hai task cùng thuật toán vẫn là hai model khác nhau."""
    return f"Model {tasks.TASKS[task]['so']} – {ALGO[MAIN_ALGO[task]]}"


def task_rows(function):
    """[(task, 'Task 1 · Có hủy không', 'Model 1 – Random Forest')] của một chức năng."""
    return [(t, f"Task {s['so']} · {s['name']}", model_label(t)) for t, s in tasks.TASKS.items()
            if s["chuc_nang"] == function]


def missing_models():
    return [t for t, a in MAIN_ALGO.items() if not runs.has_final(t, a)]


class Models:
    def __init__(self):
        self.model = {t: runs.load_final(t, a) for t, a in MAIN_ALGO.items()}
        self.meta = {t: runs.load_final_meta(t, a) for t, a in MAIN_ALGO.items()}

    def bookings(self, df):
        return predict_bookings(df, self.model["xac_suat_huy"], self.model["thoi_diem_huy"],
                                self.meta["xac_suat_huy"]["risk_thresholds"])

    def reviews(self, texts):
        return predict_reviews(texts, self.model["so_sao"], self.model["cam_xuc"], self.model["review_khan"],
                               self.meta["review_khan"]["threshold"])
