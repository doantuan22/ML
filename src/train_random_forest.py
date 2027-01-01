# Random Forest, dùng DecisionTree trong src/train_decision_tree.py
#     Bước 1: lấy mẫu bootstrap (M dòng, có hoàn lại) cho mỗi cây
#     Bước 2: mỗi cây một mẫu, mỗi nút chỉ xét m ≈ √n đặc trưng ngẫu nhiên
#     Bước 3: bỏ phiếu đa số; xác suất = số phiếu / số cây
#
# Mở rộng: voting="soft" lấy trung bình xác suất ở lá.
import os

import numpy as np
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, ClassifierMixin

from src import fit, log_run, tasks
from src.log_run.random_forest import NhatKyRung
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
    # Trả về (cây, tỷ lệ dòng khác nhau trong mẫu bootstrap)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), size=len(y))                  # Bước 1: lấy M dòng có hoàn lại
    tree = DecisionTree(**params, random_state=int(rng.integers(2**31)))
    with log_run.tat():                                         # không ghi log từng nút của từng cây (quá lớn)
        tree.fit(X[idx], y[idx])                                # Bước 2: mỗi nút chọn ngẫu nhiên m đặc trưng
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
        nk = NhatKyRung(self)                                   # chỉ ghi nhật ký, không ảnh hưởng kết quả
        nk.bat_dau(X, DecisionTree(max_features=self.max_features)._n_features_to_try(X.shape[1]))
        seeds = np.random.SeedSequence(self.random_state).spawn(self.n_estimators)
        built = Parallel(n_jobs=min(os.cpu_count() or 1, self.n_estimators), return_as="generator")(
            delayed(_fit_tree)(X, yi, params, s) for s in seeds)
        self.trees_ = []
        for tree, unique in built:
            self.trees_.append(tree)
            nk.cay(tree, unique)
        self.feature_importances_ = np.mean([t.feature_importances_ for t in self.trees_], axis=0)
        self.node_count_ = sum(t.node_count_ for t in self.trees_)
        nk.ket_thuc()
        return self

    # dự đoán (Bước 3)
    def predict_proba(self, X):
        # hard: tỷ lệ phiếu; soft: trung bình xác suất ở lá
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
    import importlib

    from src import runs
    runs.cli(importlib.import_module(f"src.train_{ALGO}").train, ALGO, DEFAULTS)
