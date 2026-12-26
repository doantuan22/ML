"""Huấn luyện Random Forest trên tập train (xac_suat_huy xác suất hủy, thoi_diem_huy thời điểm hủy).
Từng cây dùng lại DecisionTree tự viết trong src/train_decision_tree.py; phần rừng viết trong file này theo tài liệu:

    Bước 1: tạo mẫu bootstrap: với mỗi cây, lấy ngẫu nhiên CÓ HOÀN LẠI M dòng từ tập train M dòng. Mỗi mẫu chứa
            khoảng 63% số dòng khác nhau, nên các cây học từ dữ liệu không giống nhau.
    Bước 2: xây các cây quyết định độc lập, mỗi cây trên một mẫu bootstrap. Ở mỗi nút chỉ xét ngẫu nhiên m trong
            n đặc trưng rồi chọn cách chia tốt nhất trong đó; bài phân loại dùng m ≈ √n (max_features = "sqrt").
    Bước 3: tổng hợp: mỗi cây bỏ một phiếu cho một lớp, nhãn dự đoán là lớp được nhiều cây bỏ phiếu nhất.
            Xác suất của một lớp = số phiếu của lớp đó / tổng số cây.

Mở rộng so với tài liệu: voting = "soft" lấy trung bình xác suất ở lá của các cây thay vì đếm phiếu (xác suất mịn hơn).
Các cây độc lập nên được dựng song song trên nhiều nhân CPU; kết quả không phụ thuộc số nhân vì mỗi cây có hạt giống riêng."""
import os

import numpy as np
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, ClassifierMixin

from src import fit, run_log, tasks
from src.train_decision_tree import DecisionTree, ve_mang

ALGO = "random_forest"
DEFAULTS = {"n_estimators": 100, "max_features": "sqrt", "criterion": "gini", "max_depth": None,
            "min_samples_split": 2, "min_samples_leaf": 5, "min_impurity_decrease": 0.0, "class_weight": None,
            "voting": "hard", "random_state": 42}
CHOICES = {"n_estimators": [10, 30, 50, 100, 200], "max_features": ["sqrt", "log2", 0.2, 0.33, 0.5, None],
           "criterion": ["gini", "entropy"], "max_depth": [5, 10, 15, 20, 30, None],
           "min_samples_split": [2, 10, 50, 100], "min_samples_leaf": [1, 2, 5, 10, 20, 50],
           "min_impurity_decrease": [0.0, 0.00001, 0.0001, 0.001], "class_weight": [None, "balanced"],
           "voting": ["hard", "soft"]}
HELP = {"n_estimators": "số cây trong rừng; nhiều cây = ổn định hơn nhưng chậm hơn, không làm overfit thêm",
        "max_features": "m: số đặc trưng chọn ngẫu nhiên ở mỗi nút; sqrt = √n (tài liệu, bài phân loại); số thực = tỷ lệ",
        "criterion": "độ đo độ hỗn loạn để chọn điểm chia: gini hoặc entropy",
        "max_depth": "độ sâu tối đa của mỗi cây; None = không giới hạn",
        "min_samples_split": "nút cần ít nhất bấy nhiêu mẫu mới được chia tiếp",
        "min_samples_leaf": "mỗi lá phải có ít nhất bấy nhiêu mẫu; lớn hơn = ít overfit hơn",
        "min_impurity_decrease": "chỉ chia khi (số mẫu nút / tổng mẫu) × Gain ít nhất bấy nhiêu",
        "class_weight": "balanced: tăng trọng số lớp ít (tính trên mẫu bootstrap của từng cây)",
        "voting": "hard: mỗi cây một phiếu (tài liệu); soft: trung bình xác suất ở lá của các cây",
        "random_state": "hạt giống ngẫu nhiên (bootstrap và chọn đặc trưng)"}


def _fit_tree(X, y, params, seed):
    """Bước 1 + 2 cho một cây. Trả về (cây, tỷ lệ dòng train khác nhau có trong mẫu bootstrap)."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), size=len(y))                  # Bước 1: lấy M dòng có hoàn lại
    tree = DecisionTree(**params, random_state=int(rng.integers(2**31)))
    run_log._stack.append(run_log.NULL)                         # không ghi log từng nút của từng cây (quá lớn)
    try:
        tree.fit(X[idx], y[idx])                                # Bước 2: mỗi nút chọn ngẫu nhiên m đặc trưng
    finally:
        run_log._stack.pop()
    return tree, len(np.unique(idx)) / len(y)


class RandomForest(ClassifierMixin, BaseEstimator):
    def __init__(self, n_estimators=100, max_features="sqrt", criterion="gini", max_depth=None, min_samples_split=2,
                 min_samples_leaf=5, min_impurity_decrease=0.0, class_weight=None, voting="hard", random_state=42):
        self.n_estimators = n_estimators
        self.max_features = max_features
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_impurity_decrease = min_impurity_decrease
        self.class_weight = class_weight
        self.voting = voting
        self.random_state = random_state

    def fit(self, X, y):
        if self.voting not in ("hard", "soft"):
            raise ValueError(f"voting phải là 'hard' hoặc 'soft', nhận {self.voting!r}")
        X = ve_mang(X)
        self.classes_, yi = np.unique(np.asarray(y), return_inverse=True)
        self.n_features_in_ = X.shape[1]
        params = {k: getattr(self, k) for k in ("max_features", "criterion", "max_depth", "min_samples_split",
                                                "min_samples_leaf", "min_impurity_decrease", "class_weight")}
        log = run_log.get()
        m = DecisionTree(max_features=self.max_features)._n_features_to_try(X.shape[1])
        log.step(f"Dữ liệu: {X.shape[0]:,} mẫu × {X.shape[1]} đặc trưng; mỗi nút xét ngẫu nhiên m = {m} đặc trưng")
        log.step(f"Bước 1-2: dựng {self.n_estimators} cây độc lập, mỗi cây trên một mẫu bootstrap {X.shape[0]:,} dòng")
        seeds = np.random.SeedSequence(self.random_state).spawn(self.n_estimators)
        built = Parallel(n_jobs=min(os.cpu_count() or 1, self.n_estimators), return_as="generator")(
            delayed(_fit_tree)(X, yi, params, s) for s in seeds)
        self.trees_ = []
        for i, (tree, unique) in enumerate(built):
            self.trees_.append(tree)
            log.line(f"cây {i + 1:>3}: {unique:.1%} dòng khác nhau, {tree.node_count_:,} nút, "
                     f"{tree.get_n_leaves():,} lá, sâu {tree.get_depth()}")
        self.feature_importances_ = np.mean([t.feature_importances_ for t in self.trees_], axis=0)
        self.node_count_ = sum(t.node_count_ for t in self.trees_)
        log.step("Độ quan trọng đặc trưng (trung bình các cây):")
        for f in np.argsort(self.feature_importances_)[::-1][:20]:
            log.line(f"  {log.name(int(f)):<50} {self.feature_importances_[f]:.4f}")
        return self

    # ------------------------------------------------------------ dự đoán (Bước 3)
    def predict_proba(self, X):
        """hard: tỷ lệ phiếu của từng lớp; soft: trung bình xác suất ở lá."""
        X = ve_mang(X)
        K = len(self.classes_)
        total = np.zeros((len(X), K))
        for tree in self.trees_:
            p = np.zeros((len(X), K))
            p[:, tree.classes_] = tree.predict_proba(X)         # nhãn trong cây là chỉ số lớp 0..K-1
            total += np.eye(K)[p.argmax(axis=1)] if self.voting == "hard" else p
        return total / len(self.trees_)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]

    def get_depth(self):
        return max(t.get_depth() for t in self.trees_)

    def get_n_leaves(self):
        return sum(t.get_n_leaves() for t in self.trees_)


def build(task, params=None):
    prep, p = tasks.split_params(task, ALGO, tasks.full_params(task, ALGO, DEFAULTS, params or {}))
    return tasks.pipeline(task, ALGO, RandomForest(**p), prep)


def train(task, **params):
    return fit.fit_and_save(task, ALGO, build, DEFAULTS, params)


if __name__ == "__main__":
    # Gọi train qua module src.train_<thuật toán> (không phải __main__) để file .pkl ghi đúng đường dẫn
    # lớp mô hình; nếu không, validate / app sẽ không nạp lại được mô hình.
    import importlib

    from src import runs
    runs.cli(importlib.import_module(f"src.train_{ALGO}").train, ALGO, DEFAULTS)
