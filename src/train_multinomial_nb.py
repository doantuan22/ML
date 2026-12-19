"""Huấn luyện Multinomial Naive Bayes trên số lần xuất hiện từ của tập train (cam_xuc cảm xúc 3 mức).
Toàn bộ thuật toán viết trong file này theo lý thuyết buổi 10 (n: số đặc trưng, m: số mẫu).

GIAI ĐOẠN 1 - TRAIN (đếm tần suất trong một lần duyệt dữ liệu, không lặp nên không có epoch)
    Bước 1: xác suất tiên nghiệm  P(C_k) = số mẫu được gán nhãn C_k / m
    Bước 2: xác suất của đặc trưng (từ) x_i trong lớp C_k:
                P(x_i | C_k) = (N_{k,i} + α) / (N_k + α·n)
            N_{k,i}: tổng số lần x_i xuất hiện trong các mẫu của lớp C_k;  N_k = Σ_i N_{k,i};
            α: làm trơn Laplace để từ chưa gặp trong lớp không có xác suất 0.
GIAI ĐOẠN 2 - TEST
    P(C_k | x) ∝ P(C_k) · Π_i P(x_i | C_k)^(x_i)     (x_i: số lần từ i xuất hiện trong văn bản)
    Chọn lớp có giá trị lớn nhất. Tính trên log để không tràn số:  log P(C_k) + Σ_i x_i·log P(x_i | C_k)."""
import numpy as np
import scipy.sparse as sp
from sklearn.base import BaseEstimator, ClassifierMixin

from src import fit, run_log, tasks

ALGO = "multinomial_nb"
DEFAULTS = {"alpha": 1.0, "fit_prior": True}
CHOICES = {"alpha": [0.01, 0.1, 0.5, 1.0, 2.0], "fit_prior": [True, False]}
HELP = {"alpha": "làm trơn Laplace: P(x_i|C) = (N_Ci + alpha) / (N_C + alpha·n), tránh xác suất 0",
        "fit_prior": "True: học tỷ lệ lớp từ train; False: coi các lớp đều nhau (giúp lớp ít như Trung_lap)"}


class MultinomialNaiveBayes(ClassifierMixin, BaseEstimator):
    def __init__(self, alpha=1.0, fit_prior=True):
        self.alpha = alpha
        self.fit_prior = fit_prior

    @staticmethod
    def ma_tran(X):
        return sp.csr_matrix(X, dtype=float) if sp.issparse(X) else np.asarray(X, dtype=float)

    # ---------------------------------------------------------------- Giai đoạn 1: train
    def fit(self, X, y):
        X = self.ma_tran(X)
        if (X.data if sp.issparse(X) else X).min(initial=0) < 0:
            raise ValueError("Multinomial Naive Bayes cần đầu vào là số đếm không âm.")
        y = np.asarray(y)
        m, n = X.shape
        self.classes_, labels = np.unique(y, return_inverse=True)
        K = len(self.classes_)
        alpha = max(self.alpha, 1e-10)

        # Bước 1: xác suất tiên nghiệm P(C_k) = m_k / m
        self.class_count_ = np.bincount(labels, minlength=K).astype(float)
        if self.fit_prior:
            self.class_log_prior_ = np.log(self.class_count_ / m)
        else:
            self.class_log_prior_ = np.full(K, -np.log(K))                     # các lớp đều nhau

        # Bước 2: N_{k,i} = tổng số lần từ i xuất hiện trong lớp k;  P(x_i|C_k) = (N_ki + α) / (N_k + α·n)
        self.feature_count_ = np.zeros((K, n))
        for k in range(K):
            self.feature_count_[k] = np.asarray(X[labels == k].sum(axis=0)).ravel()
        N_k = self.feature_count_.sum(axis=1, keepdims=True)
        self.feature_log_prob_ = np.log((self.feature_count_ + alpha) / (N_k + alpha * n))
        self.n_features_in_ = n

        log = run_log.get()
        if log.active:
            log.step(f"Đầu vào: {m:,} văn bản × {n:,} từ (số lần xuất hiện), tổng số lần xuất hiện = {int(X.sum()):,}")
            log.step("GIAI ĐOẠN 1 - Bước 1: xác suất tiên nghiệm P(C_k) = m_k / m"
                     + ("" if self.fit_prior else "  (fit_prior = False: dùng P(C_k) = 1/K cho mọi lớp)"))
            log.table([[str(c), int(self.class_count_[k]), self.class_count_[k] / m, float(np.exp(self.class_log_prior_[k])),
                        float(self.class_log_prior_[k])] for k, c in enumerate(self.classes_)],
                      ["lớp", "m_k", "m_k / m", "P(C_k) dùng", "log P(C_k)"])
            log.step(f"GIAI ĐOẠN 1 - Bước 2: P(x_i | C_k) = (N_ki + α) / (N_k + α·n), α = {alpha:g}, n = {n:,}")
            P = np.exp(self.feature_log_prob_)
            for k, c in enumerate(self.classes_):
                Nk = float(N_k[k, 0])
                log.line(f"  Lớp {c}: N_k = Σ_i N_ki = {Nk:,.0f} lần xuất hiện, mẫu số N_k + α·n = {Nk + alpha * n:,.6g}; "
                         f"{int(np.sum(self.feature_count_[k] == 0)):,} từ chưa gặp trong lớp -> P = α/(N_k + α·n) = "
                         f"{alpha / (Nk + alpha * n):.3e}")
                log.line(f"    P(x_i|C_k): {run_log.summary(P[k])}  (tổng = {P[k].sum():.6f})")
                top = np.argsort(P[k])[::-1][:10]
                log.line("    10 từ có P(x_i|C_k) lớn nhất: " + ", ".join(
                    f"{log.name(int(f))}: ({int(self.feature_count_[k, f])}+{alpha:g})/({Nk:.0f}+{alpha * n:g})={P[k, f]:.5f}"
                    for f in top))
                rieng = self.feature_log_prob_[k] - np.delete(self.feature_log_prob_, k, axis=0).mean(axis=0)
                log.line("    10 từ đặc trưng nhất của lớp (log P lớp này - trung bình log P các lớp khác): " + ", ".join(
                    f"{log.name(int(f))} ({rieng[f]:+.3f})" for f in np.argsort(rieng)[::-1][:10]))
            log.step("GIAI ĐOẠN 2 (test): log P(C_k|x) = log P(C_k) + Σ_i x_i·log P(x_i|C_k), chọn lớp lớn nhất; "
                     "xác suất = chuẩn hóa softmax các giá trị log")
        return self

    # ---------------------------------------------------------------- Giai đoạn 2: test
    def log_hau_nghiem(self, X):
        """log P(C_k) + Σ_i x_i·log P(x_i | C_k)  (chưa chuẩn hóa), kích thước (m, K)."""
        return np.asarray(self.ma_tran(X) @ self.feature_log_prob_.T) + self.class_log_prior_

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
    return tasks.pipeline(task, ALGO, MultinomialNaiveBayes(**p), prep)


def train(task, **params):
    return fit.fit_and_save(task, ALGO, build, DEFAULTS, params)


if __name__ == "__main__":
    # Gọi train qua module src.train_<thuật toán> (không phải __main__) để file .pkl ghi đúng đường dẫn
    # lớp mô hình; nếu không, validate / app sẽ không nạp lại được mô hình.
    import importlib

    from src import runs
    runs.cli(importlib.import_module(f"src.train_{ALGO}").train, ALGO, DEFAULTS)
