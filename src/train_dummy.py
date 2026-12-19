"""Huấn luyện mô hình mốc (baseline) trên tập train, và mốc nghiệp vụ otb_k × tỷ lệ cho du_bao_phong.
Mô hình mốc không nhìn vào đặc trưng; dùng để biết mô hình thật hơn "đoán bừa" bao nhiêu. Viết trong file này:
    Phân lớp (BaselineClassifier):
        prior:         xác suất mỗi lớp = tỷ lệ lớp trên train, nhãn dự đoán = lớp nhiều nhất
        most_frequent: luôn dự đoán lớp nhiều nhất (xác suất 1 cho lớp đó)
        stratified:    rút ngẫu nhiên nhãn theo tỷ lệ lớp trên train
        uniform:       rút ngẫu nhiên nhãn, các lớp đều nhau
    Hồi quy (BaselineRegressor): luôn dự đoán một hằng số tính trên train: mean / median / quantile."""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

from src import fit, run_log, tasks
from src.features import RatioBaseline

ALGO = "dummy"
DEFAULTS = {"strategy": "auto", "quantile": 0.5}
CHOICES = {"strategy": ["auto", "prior", "most_frequent", "stratified", "uniform", "mean", "median", "quantile",
                        "ratio"]}
HELP = {"strategy": "phân loại: prior/most_frequent/stratified/uniform; hồi quy: mean/median/quantile; "
                    "du_bao_phong: ratio = otb_k × tỷ lệ; auto = prior hoặc mean",
        "quantile": "phân vị dùng khi strategy = quantile"}


def so_dong(X):
    return X.shape[0] if hasattr(X, "shape") else len(X)


class BaselineClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, strategy="prior", random_state=42):
        self.strategy = strategy
        self.random_state = random_state

    def fit(self, X, y):
        self.classes_, counts = np.unique(np.asarray(y), return_counts=True)
        self.class_prior_ = counts / counts.sum()               # tỷ lệ mỗi lớp trên train
        self._rng = np.random.default_rng(self.random_state)
        log = run_log.get()
        log.step(f"Thống kê nhãn trên train ({counts.sum():,} mẫu): " + ", ".join(
            f"{c}: {n:,} ({p:.4f})" for c, n, p in zip(self.classes_, counts, self.class_prior_)))
        log.step(f"strategy = {self.strategy}: " + {
            "prior": "mọi mẫu nhận xác suất = tỷ lệ lớp trên, nhãn = lớp nhiều nhất",
            "most_frequent": f"luôn đoán lớp nhiều nhất {self.classes_[self.class_prior_.argmax()]}",
            "stratified": "rút ngẫu nhiên nhãn theo tỷ lệ lớp trên",
            "uniform": "rút ngẫu nhiên nhãn, các lớp đều nhau"}.get(self.strategy, ""))
        return self

    def predict_proba(self, X):
        m, K = so_dong(X), len(self.classes_)
        if self.strategy == "prior":
            return np.tile(self.class_prior_, (m, 1))
        if self.strategy == "uniform":
            return np.full((m, K), 1.0 / K)
        P = np.zeros((m, K))
        if self.strategy == "most_frequent":
            P[:, self.class_prior_.argmax()] = 1.0
        elif self.strategy == "stratified":
            P[np.arange(m), self._rng.choice(K, size=m, p=self.class_prior_)] = 1.0
        else:
            raise ValueError(f"strategy phân lớp không hợp lệ: {self.strategy!r}")
        return P

    def predict(self, X):
        m, K = so_dong(X), len(self.classes_)
        if self.strategy == "uniform":
            return self.classes_[self._rng.integers(0, K, size=m)]
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


class BaselineRegressor(RegressorMixin, BaseEstimator):
    def __init__(self, strategy="mean", quantile=None):
        self.strategy = strategy
        self.quantile = quantile

    def fit(self, X, y):
        y = np.sort(np.asarray(y, dtype=float))
        if self.strategy == "mean":
            self.constant_ = float(y.sum() / len(y))
        elif self.strategy in ("median", "quantile"):
            q = 0.5 if self.strategy == "median" else float(self.quantile)
            # phân vị: nội suy tuyến tính giữa hai phần tử liền kề của dãy đã sắp xếp
            pos = q * (len(y) - 1)
            lo = int(np.floor(pos))
            hi = min(lo + 1, len(y) - 1)
            self.constant_ = float(y[lo] + (pos - lo) * (y[hi] - y[lo]))
        else:
            raise ValueError(f"strategy hồi quy không hợp lệ: {self.strategy!r}")
        run_log.get().step(f"strategy = {self.strategy}: luôn dự đoán hằng số {self.constant_:.6g} tính trên "
                           f"{len(y):,} nhãn train (min {y[0]:.4g}, max {y[-1]:.4g}, tb {y.mean():.4g})")
        return self

    def predict(self, X):
        return np.full(so_dong(X), self.constant_)


def build(task, params=None):
    p = tasks.full_params(task, ALGO, DEFAULTS, params or {})
    spec, strategy = tasks.TASKS[task], p["strategy"]
    if strategy == "ratio":
        return RatioBaseline(col=f"otb_{spec['k']}")
    if spec["kind"] == "regression":
        strategy = "mean" if strategy == "auto" else strategy
        quantile = p["quantile"] if strategy == "quantile" else None
        return tasks.pipeline(task, ALGO, BaselineRegressor(strategy=strategy, quantile=quantile))
    strategy = "prior" if strategy == "auto" else strategy
    return tasks.pipeline(task, ALGO, BaselineClassifier(strategy=strategy, random_state=42))


def train(task, **params):
    return fit.fit_and_save(task, ALGO, build, DEFAULTS, params)


if __name__ == "__main__":
    # Gọi train qua module src.train_<thuật toán> (không phải __main__) để file .pkl ghi đúng đường dẫn
    # lớp mô hình; nếu không, validate / app sẽ không nạp lại được mô hình.
    import importlib

    from src import runs
    runs.cli(importlib.import_module(f"src.train_{ALGO}").train, ALGO, DEFAULTS)
