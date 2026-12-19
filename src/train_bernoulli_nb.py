"""Huấn luyện Bernoulli Naive Bayes trên vector có/không có từ của tập train (review_khan cờ cần phản hồi gấp).
Toàn bộ thuật toán viết trong file này theo lý thuyết buổi 9.

Định lý Bayes, giả thiết các đặc trưng độc lập có điều kiện theo lớp:
    P(C_k | x) ∝ P(C_k) · Π_i P(x_i | C_k)

GIAI ĐOẠN 1 - TRAINING (đếm tần suất trong một lần duyệt dữ liệu, không lặp nên không có epoch)
    Bước 1: xác suất tiên nghiệm  P(C_k) = số mẫu được gán nhãn C_k / m   (m: tổng số mẫu)
    Bước 2: xác suất có điều kiện (xác suất Bernoulli) để đặc trưng x_i nhận giá trị 1 khi mẫu thuộc lớp C_k:
                P(x_i = 1 | C_k) = (N_{k,i} + α) / (N_k + 2α)
            N_{k,i}: số mẫu có đặc trưng x_i trong lớp C_k;  N_k: số mẫu thuộc lớp C_k;
            số 2 = hai trạng thái của đặc trưng (xuất hiện / không xuất hiện); α (làm trơn Laplace) để tránh
            xác suất bằng 0.  P(x_i = 0 | C_k) = 1 - P(x_i = 1 | C_k).
GIAI ĐOẠN 2 - DỰ ĐOÁN
    P(C_k | x) ∝ P(C_k) · Π_i P(x_i=1|C_k)^x_i · (1 - P(x_i=1|C_k))^(1 - x_i)
    So sánh giữa các lớp, lớp nào lớn hơn thì gán nhãn lớp đó. Tính trên log để không tràn số khi nhân
    hàng nghìn xác suất nhỏ:  log P(C_k) + Σ_i [x_i·log p_ki + (1 - x_i)·log(1 - p_ki)]."""
import numpy as np
import scipy.sparse as sp
from sklearn.base import BaseEstimator, ClassifierMixin

from src import fit, run_log, tasks

ALGO = "bernoulli_nb"
DEFAULTS = {"alpha": 1.0, "fit_prior": True, "binarize": 0.0}
CHOICES = {"alpha": [0.01, 0.1, 0.5, 1.0, 2.0], "fit_prior": [True, False]}
HELP = {"alpha": "làm trơn Laplace: P(x_i=1|C) = (N_Ci + alpha) / (N_C + 2·alpha), tránh xác suất 0",
        "fit_prior": "True: học tỷ lệ lớp từ train; False: coi các lớp đều nhau",
        "binarize": "ngưỡng đổi giá trị thành 0/1 (đầu vào đã là 0/1 nên để 0)"}


class BernoulliNaiveBayes(ClassifierMixin, BaseEstimator):
    def __init__(self, alpha=1.0, fit_prior=True, binarize=0.0):
        self.alpha = alpha
        self.fit_prior = fit_prior
        self.binarize = binarize

    def nhi_phan_hoa(self, X):
        """Đưa đầu vào về 0/1: giá trị > binarize thì là 1 (từ có xuất hiện)."""
        X = sp.csr_matrix(X, dtype=float) if sp.issparse(X) else np.asarray(X, dtype=float)
        if self.binarize is None:
            return X
        if sp.issparse(X):
            X = X.copy()
            X.data = (X.data > self.binarize).astype(float)
            X.eliminate_zeros()
            return X
        return (X > self.binarize).astype(float)

    # ---------------------------------------------------------------- Giai đoạn 1: training
    def fit(self, X, y):
        X = self.nhi_phan_hoa(X)
        y = np.asarray(y)
        m, n = X.shape
        self.classes_, labels = np.unique(y, return_inverse=True)
        K = len(self.classes_)
        alpha = max(self.alpha, 1e-10)

        # Bước 1: xác suất tiên nghiệm P(C_k) = m_k / m
        self.class_count_ = np.bincount(labels, minlength=K).astype(float)       # N_k
        if self.fit_prior:
            self.class_log_prior_ = np.log(self.class_count_ / m)
        else:
            self.class_log_prior_ = np.full(K, -np.log(K))                     # các lớp đều nhau

        # Bước 2: N_{k,i} = số mẫu lớp k có đặc trưng i; P(x_i=1|C_k) = (N_ki + α) / (N_k + 2α)
        self.feature_count_ = np.zeros((K, n))
        for k in range(K):
            self.feature_count_[k] = np.asarray(X[labels == k].sum(axis=0)).ravel()
        p = (self.feature_count_ + alpha) / (self.class_count_[:, None] + 2 * alpha)
        self.feature_log_prob_ = np.log(p)                                     # log P(x_i = 1 | C_k)
        self.feature_log_neg_prob_ = np.log(1 - p)                             # log P(x_i = 0 | C_k)
        self.n_features_in_ = n

        log = run_log.get()
        if log.active:
            log.step(f"Nhị phân hóa đầu vào (giá trị > {self.binarize} -> 1): {m:,} mẫu × {n:,} đặc trưng, "
                     f"tỷ lệ ô bằng 1 = {(X.sum() / (m * n)):.4%}")
            log.step("GIAI ĐOẠN 1 - Bước 1: xác suất tiên nghiệm P(C_k) = m_k / m"
                     + ("" if self.fit_prior else "  (fit_prior = False: dùng P(C_k) = 1/K cho mọi lớp)"))
            log.table([[str(c), int(self.class_count_[k]), self.class_count_[k] / m, float(np.exp(self.class_log_prior_[k])),
                        float(self.class_log_prior_[k])] for k, c in enumerate(self.classes_)],
                      ["lớp", "m_k", "m_k / m", "P(C_k) dùng", "log P(C_k)"])
            log.step(f"GIAI ĐOẠN 1 - Bước 2: P(x_i = 1 | C_k) = (N_ki + α) / (N_k + 2α), α = {alpha:g}")
            for k, c in enumerate(self.classes_):
                pk = p[k]
                log.line(f"  Lớp {c}: N_k = {int(self.class_count_[k]):,} mẫu, mẫu số N_k + 2α = "
                         f"{self.class_count_[k] + 2 * alpha:,.4g}; {int(np.sum(self.feature_count_[k] == 0)):,} đặc trưng "
                         f"chưa từng xuất hiện trong lớp -> P = α/(N_k + 2α) = {alpha / (self.class_count_[k] + 2 * alpha):.3e}")
                log.line(f"    P(x_i=1|C_k): {run_log.summary(pk)}")
                top = np.argsort(pk)[::-1][:10]
                log.line("    10 đặc trưng có P(x_i=1|C_k) lớn nhất: " + ", ".join(
                    f"{log.name(int(f))}: ({int(self.feature_count_[k, f])}+{alpha:g})/({int(self.class_count_[k])}+{2 * alpha:g})"
                    f"={pk[f]:.4f}" for f in top))
            chenh = self.feature_log_prob_[-1] - self.feature_log_prob_[0]
            log.step("Các đặc trưng phân biệt lớp mạnh nhất: log P(x_i=1|lớp cuối) - log P(x_i=1|lớp đầu)")
            log.line("    nghiêng về lớp " + str(self.classes_[-1]) + ": " + ", ".join(
                f"{log.name(int(f))} ({chenh[f]:+.3f})" for f in np.argsort(chenh)[::-1][:12]))
            log.line("    nghiêng về lớp " + str(self.classes_[0]) + ": " + ", ".join(
                f"{log.name(int(f))} ({chenh[f]:+.3f})" for f in np.argsort(chenh)[:12]))
            log.step("GIAI ĐOẠN 2 (dự đoán): log P(C_k|x) = log P(C_k) + Σ_i [x_i·log p_ki + (1-x_i)·log(1-p_ki)], "
                     "chọn lớp lớn nhất; xác suất = chuẩn hóa softmax các giá trị log")
        return self

    # ---------------------------------------------------------------- Giai đoạn 2: dự đoán
    def log_hau_nghiem(self, X):
        """log P(C_k) + Σ_i [x_i·log p_ki + (1 - x_i)·log(1 - p_ki)]  (chưa chuẩn hóa), kích thước (m, K).
        Viết lại: log P(C_k) + Σ_i log(1 - p_ki) + Σ_i x_i·(log p_ki - log(1 - p_ki))  để nhân ma trận."""
        X = self.nhi_phan_hoa(X)
        chenh = self.feature_log_prob_ - self.feature_log_neg_prob_
        return np.asarray(X @ chenh.T) + self.feature_log_neg_prob_.sum(axis=1) + self.class_log_prior_

    def predict_proba(self, X):
        """Chuẩn hóa để tổng xác suất các lớp bằng 1: P(C_k|x) = e^(J_k) / Σ_j e^(J_j) (trừ max để không tràn số)."""
        J = self.log_hau_nghiem(X)
        J = J - J.max(axis=1, keepdims=True)
        P = np.exp(J)
        return P / P.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[self.log_hau_nghiem(X).argmax(axis=1)]


def build(task, params=None):
    prep, p = tasks.split_params(task, ALGO, tasks.full_params(task, ALGO, DEFAULTS, params or {}))
    return tasks.pipeline(task, ALGO, BernoulliNaiveBayes(**p), prep)


def train(task, **params):
    return fit.fit_and_save(task, ALGO, build, DEFAULTS, params)


if __name__ == "__main__":
    # Gọi train qua module src.train_<thuật toán> (không phải __main__) để file .pkl ghi đúng đường dẫn
    # lớp mô hình; nếu không, validate / app sẽ không nạp lại được mô hình.
    import importlib

    from src import runs
    runs.cli(importlib.import_module(f"src.train_{ALGO}").train, ALGO, DEFAULTS)
