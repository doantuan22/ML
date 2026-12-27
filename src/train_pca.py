"""Huấn luyện PCA (không giám sát) trên TF-IDF của review 1-2 sao trong tập train (chu_de_phan_nan chủ đề phàn nàn).
Toàn bộ thuật toán viết trong file này theo lý thuyết buổi 3 (X: m mẫu × n đặc trưng), không lặp theo epoch:

    Bước 1: chuẩn hóa dữ liệu. Đầu vào là TF-IDF (đã cùng thang [0, 1], mỗi review chuẩn hóa độ dài)
            nên chỉ cần tính trung bình từng cột μ_j = (1/m) Σ_i x_ij và trừ đi: độ lệch X̄ = X - μ.
    Bước 2: ma trận hiệp phương sai  C = X̄ᵀ·X̄ / (m - 1),  C_jk = Σ_i (x_ij - μ_j)(x_ik - μ_k) / (m - 1).
    Bước 3: tính trị riêng λ và vector riêng v của C (C·v = λ·v). C đối xứng nên dùng np.linalg.eigh
            (phân rã trị riêng cho ma trận đối xứng); sắp trị riêng giảm dần, giữ k vector riêng đầu làm các
            thành phần chính W (k × n). Tỷ lệ phương sai giải thích của thành phần j = λ_j / Σ λ.
    Bước 4: chiếu lên tập dữ liệu cũ:  Z = (X - μ)·Wᵀ   (m × k).
Khôi phục gần đúng (để đo phương sai giữ lại):  X̂ = Z·W + μ."""
import numpy as np
import scipy.sparse as sp
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline

from src import fit, tasks
from src.config import N_THEMES, THEME_NAMES, THEME_SIGN
from src.features import ColumnSigner
from src.log_run.pca import ghi_nhat_ky

ALGO = "pca"
DEFAULTS = {"n_components": N_THEMES, "whiten": False}
CHOICES = {"n_components": [6, 7, 8, 9, 10, 12, 15]}
HELP = {"n_components": "số chủ đề (thành phần chính = vector riêng ứng với trị riêng lớn nhất) giữ lại",
        "whiten": "chuẩn hóa điểm mỗi thành phần về phương sai 1 (chia cho √λ)"}


def theme_names(n):
    return [THEME_NAMES.get(i, f"PC{i + 1}") for i in range(n)]


def ve_mang(X):
    return X.toarray().astype(float) if sp.issparse(X) else np.asarray(X, dtype=float)


class PrincipalComponents(TransformerMixin, BaseEstimator):
    def __init__(self, n_components=8, whiten=False):
        self.n_components = n_components
        self.whiten = whiten

    def fit(self, X, y=None):
        X = ve_mang(X)
        m, n = X.shape
        k = min(self.n_components or n, n, m)

        # Bước 1: trung bình từng cột, trừ đi để được độ lệch
        self.mean_ = X.mean(axis=0)
        X_lech = X - self.mean_

        # Bước 2: ma trận hiệp phương sai (n × n)
        C = X_lech.T @ X_lech / (m - 1)

        # Bước 3: trị riêng, vector riêng; sắp giảm dần theo trị riêng, giữ k vector đầu
        tri_rieng, vector_rieng = np.linalg.eigh(C)
        thu_tu = np.argsort(tri_rieng)[::-1]
        tri_rieng = np.clip(tri_rieng[thu_tu], 0.0, None)     # sai số làm tròn có thể cho trị riêng âm rất nhỏ
        W = vector_rieng[:, thu_tu[:k]].T                      # mỗi hàng là một thành phần chính
        # dấu của vector riêng là tùy ý: cố định để phần tử có |giá trị| lớn nhất luôn dương (chạy lại ra cùng kết quả)
        W *= np.sign(W[np.arange(k), np.abs(W).argmax(axis=1)])[:, None]

        self.components_ = W
        self.explained_variance_ = tri_rieng[:k]
        self.explained_variance_ratio_ = tri_rieng[:k] / tri_rieng.sum()
        self.n_components_ = k
        self.n_features_in_ = n
        self.n_samples_ = m

        ghi_nhat_ky(self, X_lech, C, tri_rieng)                # chỉ ghi nhật ký, không ảnh hưởng kết quả
        return self

    def transform(self, X):
        """Bước 4: Z = (X - μ)·Wᵀ; whiten: chia mỗi thành phần cho √λ để phương sai bằng 1."""
        Z = (ve_mang(X) - self.mean_) @ self.components_.T
        if self.whiten:
            Z = Z / np.sqrt(np.maximum(self.explained_variance_, 1e-12))
        return Z

    def inverse_transform(self, Z):
        """X̂ = Z·W + μ."""
        Z = np.asarray(Z, dtype=float)
        if self.whiten:
            Z = Z * np.sqrt(np.maximum(self.explained_variance_, 1e-12))
        return Z @ self.components_ + self.mean_


def build(task, params=None):
    prep, p = tasks.split_params(task, ALGO, tasks.full_params(task, ALGO, DEFAULTS, params or {}))
    return Pipeline(tasks.prep_steps(task, ALGO, prep)
                    + [("model", PrincipalComponents(**p)), ("sign", ColumnSigner(THEME_SIGN))])


def train(task, **params):
    return fit.fit_and_save(task, ALGO, build, DEFAULTS, params)


if __name__ == "__main__":
    # Gọi train qua module src.train_<thuật toán> (không phải __main__) để file .pkl ghi đúng đường dẫn
    # lớp mô hình; nếu không, validate / app sẽ không nạp lại được mô hình.
    import importlib

    from src import runs
    runs.cli(importlib.import_module(f"src.train_{ALGO}").train, ALGO, DEFAULTS)
