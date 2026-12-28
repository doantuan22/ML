"""PCA dùng để giảm số chiều: bước biến đổi đặt được trong Pipeline, chỉ fit trên train. Hiện chưa bài nào dùng.
Toàn bộ thuật toán viết trong file này theo lý thuyết buổi 3 (X: m mẫu × n đặc trưng), không lặp theo epoch:

    Bước 1: đưa dữ liệu về trung bình 0. Các cột cần cùng thang đo từ trước (StandardScaler hoặc TF-IDF),
            ở đây chỉ tính trung bình từng cột μ_j = (1/m) Σ_i x_ij và trừ đi: độ lệch X̄ = X - μ.
    Bước 2: ma trận hiệp phương sai  C = X̄ᵀ·X̄ / (m - 1),  C_jk = Σ_i (x_ij - μ_j)(x_ik - μ_k) / (m - 1).
    Bước 3: tính trị riêng λ và vector riêng v của C (C·v = λ·v). C đối xứng nên dùng np.linalg.eigh
            (phân rã trị riêng cho ma trận đối xứng); sắp trị riêng giảm dần, giữ k vector riêng đầu làm các
            thành phần chính W (k × n). Tỷ lệ phương sai giải thích của thành phần j = λ_j / Σ λ.
    Bước 4: chiếu lên tập dữ liệu cũ:  Z = (X - μ)·Wᵀ   (m × k).
Khôi phục gần đúng (để đo phương sai giữ lại):  X̂ = Z·W + μ."""
import numpy as np
import scipy.sparse as sp
from sklearn.base import BaseEstimator, TransformerMixin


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
