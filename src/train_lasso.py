"""Huấn luyện Lasso Regression (MSE + điều chuẩn L1) trên tập train (so_sao số sao; đối chứng du_bao_phong).
Toàn bộ thuật toán viết trong file này theo lý thuyết buổi 4 (Linear Regression) + buổi 6 (Lasso thay bước 3-5):

    Bước 1: khởi tạo w = 0 (n phần tử), b = 0
    Bước 2: tính giá trị dự đoán  ŷ = X·w + b
    Bước 3: sai số  e = ŷ - y,  hàm mất mát  J = (1/2m) Σ e² + α·Σ_j |w_j|
    Bước 4: đạo hàm phần MSE  dw = (1/m) Xᵀ·e,  db = (1/m) Σ e;  đạo hàm phần L1 là α·sign(w_j)
    Bước 5: cập nhật  w = w - η·dw,  b = b - η·db, rồi áp phần L1 bằng "soft-threshold":
                w_j = sign(w_j)·max(|w_j| - η·α, 0)
            tương đương trừ η·α·sign(w_j), nhưng hệ số nào nhỏ hơn η·α thì về ĐÚNG 0 thay vì dao động quanh 0,
            nên Lasso chọn được đặc trưng (nhiều hệ số bằng 0).
    Bước 6: sau mỗi epoch tính loss, nếu early_stopping thì tính loss trên phần holdout (tách từ tập train)
            và giữ bộ (w, b) tốt nhất.

Mở rộng so với tài liệu: mini-batch (bước 2-5 chạy trên từng nhóm batch_size mẫu), momentum
(v = momentum·v - η·dw, w = w + v; momentum = 0 -> đúng bước 5).
Nhãn y được chuẩn hóa (trừ trung bình, chia độ lệch chuẩn) khi train để learning rate không phụ thuộc đơn vị
của nhãn; hệ số trả về theo đơn vị gốc. Loss ghi lại là MSE trên thang đã chuẩn hóa."""
import warnings

import numpy as np
import scipy.sparse as sp
from sklearn.base import BaseEstimator, RegressorMixin

from src import fit, run_log, tasks

ALGO = "lasso"
DEFAULTS = {"learning_rate": 0.05, "lr_schedule": "constant", "power_t": 0.5, "epochs": 200, "batch_size": 256,
            "momentum": 0.9, "early_stopping": False, "validation_fraction": 0.1, "n_iter_no_change": 5,
            "tol": 1e-3, "fit_intercept": True, "shuffle": True, "random_state": 42,
            "alpha": 1e-3}
CHOICES = {"learning_rate": [0.0001, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5],
           "lr_schedule": ["constant", "invscaling", "adaptive"], "power_t": [0.25, 0.5, 1.0],
           "epochs": [10, 20, 50, 100, 200, 500, 1000], "batch_size": [1, 32, 64, 128, 256, 512, 1024, 4096],
           "momentum": [0.0, 0.5, 0.9, 0.95, 0.99], "validation_fraction": [0.1, 0.15, 0.2],
           "n_iter_no_change": [3, 5, 10, 20], "tol": [1e-6, 1e-5, 1e-4, 1e-3],
           "alpha": [1e-6, 1e-5, 1e-4, 1e-3, 1e-2]}
HELP = {
    "learning_rate": "tốc độ học η: độ dài bước cập nhật trọng số; lớn quá -> loss dao động / phân kỳ, nhỏ quá -> hội tụ chậm",
    "lr_schedule": "constant: giữ η; invscaling: η / (epoch+1)^power_t; adaptive: chia η cho 5 khi loss ngừng giảm",
    "power_t": "số mũ giảm η khi lr_schedule = invscaling",
    "epochs": "số epoch tối đa (mỗi epoch duyệt hết dữ liệu train một lần)",
    "batch_size": "số mẫu mỗi lần cập nhật (1 = SGD thuần, lớn = ổn định hơn nhưng ít bước hơn)",
    "momentum": "quán tính: cộng dồn hướng của các bước trước (0 = gradient descent thường)",
    "early_stopping": "tách validation_fraction của tập train làm holdout, dừng khi loss holdout ngừng giảm, "
                      "giữ trọng số ở epoch tốt nhất",
    "validation_fraction": "tỷ lệ tập train tách làm holdout khi early_stopping (không đụng tập validation)",
    "n_iter_no_change": "số epoch liên tiếp loss không giảm quá tol thì dừng",
    "tol": "mức giảm loss tối thiểu để tính là còn tiến bộ",
    "fit_intercept": "có học hệ số chặn b hay không",
    "shuffle": "xáo trộn dữ liệu đầu mỗi epoch",
    "random_state": "hạt giống ngẫu nhiên (xáo trộn, tách holdout)",
    "alpha": "độ mạnh điều chuẩn α; lớn = hệ số nhỏ, ít overfit, nhiều hệ số về đúng 0",
}


class ConvergenceWarning(UserWarning):
    """Cảnh báo chưa hội tụ / phân kỳ (fit.py nhận ra qua tên lớp)."""


class LassoRegressionGD(RegressorMixin, BaseEstimator):
    def __init__(self, learning_rate=0.05, lr_schedule="constant", power_t=0.5, epochs=200, batch_size=256,
                 momentum=0.9, early_stopping=False, validation_fraction=0.1, n_iter_no_change=5, tol=1e-3,
                 fit_intercept=True, shuffle=True, random_state=42, alpha=1e-3):
        self.learning_rate = learning_rate
        self.lr_schedule = lr_schedule
        self.power_t = power_t
        self.epochs = epochs
        self.batch_size = batch_size
        self.momentum = momentum
        self.early_stopping = early_stopping
        self.validation_fraction = validation_fraction
        self.n_iter_no_change = n_iter_no_change
        self.tol = tol
        self.fit_intercept = fit_intercept
        self.shuffle = shuffle
        self.random_state = random_state
        self.alpha = alpha

    # ---------------------------------------------------------------- Bước 2: giá trị dự đoán
    def du_doan(self, X, w, b):
        return np.asarray(X @ w).ravel() + b

    # ---------------------------------------------------------------- Bước 3: sai số và MSE
    def ham_mat_mat(self, X, y, w, b):
        e = self.du_doan(X, w, b) - y
        return float(np.mean(e ** 2))

    def dieu_chuan(self, w):
        """Phần L1 của bước 3: α·‖w‖₁."""
        return self.alpha * float(np.sum(np.abs(w)))

    # ---------------------------------------------------------------- Bước 4: đạo hàm của J
    def dao_ham(self, X, y, w, b):
        e = self.du_doan(X, w, b) - y
        m = len(y)
        dw = np.asarray(X.T @ e).ravel() / m
        db = np.sum(e) / m
        return dw, db

    # ---------------------------------------------------------------- Bước 5: cập nhật tham số
    def cap_nhat(self, w, b, dw, db, vw, vb, lr):
        vw = self.momentum * vw - lr * dw
        w = w + vw
        if self.fit_intercept:
            vb = self.momentum * vb - lr * db
            b = b + vb
        # phần L1 (bước 5): soft-threshold, hệ số có |w_j| <= η·α về đúng 0
        w = np.sign(w) * np.maximum(np.abs(w) - lr * self.alpha, 0.0)
        return w, b, vw, vb

    # ---------------------------------------------------------------- Huấn luyện
    def fit(self, X, y):
        X = X.tocsr() if sp.issparse(X) else np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        self.y_mean_, self.y_scale_ = float(y.mean()), float(y.std() or 1.0)
        y = (y - self.y_mean_) / self.y_scale_                 # chuẩn hóa nhãn
        rng = np.random.default_rng(self.random_state)
        if self.early_stopping:                                 # tách ngẫu nhiên một phần train làm holdout
            perm = rng.permutation(len(y))
            k = max(1, int(round(self.validation_fraction * len(y))))
            ho, tr = np.sort(perm[:k]), np.sort(perm[k:])
            X_ho, y_ho = X[ho], y[ho]
            X, y = X[tr], y[tr]
        m, n = X.shape

        # Bước 1: khởi tạo tham số
        w, b = np.zeros(n), 0.0
        vw, vb = np.zeros(n), 0.0
        lr = self.learning_rate
        hist = {"epoch": [], "lr": [], "loss_train": [], "objective": []}
        if self.early_stopping:
            hist["loss_holdout"] = []
        best, best_w, best_b, no_improve = np.inf, w.copy(), b, 0
        self.converged_, self.diverged_, self.best_epoch_ = False, False, 0
        log = run_log.get()
        n_batch = -(-m // self.batch_size)
        batch_header = "  batch |    m_b |    B2 ŷ tb |    B3 loss |   B4 ‖dw‖ |     B4 db |  B5 ‖Δw‖ |       ‖w‖ |       b"
        if log.active:
            log.step(f"Chuẩn hóa nhãn: y' = (y - {self.y_mean_:.6g}) / {self.y_scale_:.6g} "
                     f"(hệ số sẽ được đổi về đơn vị gốc khi kết thúc)")
            if self.early_stopping:
                log.step(f"Tách holdout cho early_stopping: {m:,} mẫu để cập nhật trọng số, {len(ho):,} mẫu holdout "
                         f"({self.validation_fraction:.0%} của tập train)")
            log.step(f"Bước 1: khởi tạo w = 0 ({n:,} phần tử), b = 0; vận tốc momentum vw = 0, vb = 0")
            log.kv({"learning_rate η": self.learning_rate, "lr_schedule": self.lr_schedule, "epochs tối đa": self.epochs,
                    "batch_size": self.batch_size, "số mini-batch mỗi epoch": n_batch, "momentum": self.momentum,
                    "alpha": self.alpha, "early_stopping": self.early_stopping, "tol": self.tol,
                    "n_iter_no_change": self.n_iter_no_change, "ghi mọi batch": log.every_batch})
            log.line("Mỗi epoch: xáo trộn dữ liệu, chạy bước 2-5 trên từng mini-batch; cột của bảng batch:")
            log.line("  B2 = giá trị dự đoán trung bình của batch (bước 2), B3 = loss của batch TRƯỚC khi cập nhật (bước 3),")
            log.line("  B4 = độ lớn đạo hàm (bước 4), B5 = độ lớn bước cập nhật trọng số (bước 5), ‖·‖ = chuẩn L2 sau cập nhật.")

        for epoch in range(self.epochs):
            if self.lr_schedule == "invscaling":
                lr = self.learning_rate / (epoch + 1) ** self.power_t
            if log.active:
                log.step(f"EPOCH {epoch + 1}/{self.epochs}  (η = {lr:g}, {n_batch} mini-batch)")
                log.line("    " + batch_header)
            order = rng.permutation(m) if self.shuffle else np.arange(m)
            Xs, ys = X[order], y[order]
            for start in range(0, m, self.batch_size):
                xb, yb = Xs[start:start + self.batch_size], ys[start:start + self.batch_size]
                ghi = log.active and (log.every_batch or start == 0 or start + self.batch_size >= m)
                if ghi:
                    i = start // self.batch_size + 1
                    p_b = self.du_doan(xb, w, b)                                  # bước 2
                    loss_b = self.ham_mat_mat(xb, yb, w, b)                   # bước 3
                    w_old = w.copy()
                dw, db = self.dao_ham(xb, yb, w, b)                           # bước 2 + 3 + 4
                w, b, vw, vb = self.cap_nhat(w, b, dw, db, vw, vb, lr)       # bước 5
                if ghi:
                    log.line(f"    {i:>7} | {len(yb):>6} | {p_b.mean():>10.4f} | {loss_b:>10.6f} | "
                             f"{np.linalg.norm(dw):>9.3e} | {db:>+9.2e} | "
                             f"{np.linalg.norm(w - w_old):>9.3e} | {np.linalg.norm(w):>9.4f} | {b:>+7.4f}")

            loss = self.ham_mat_mat(X, y, w, b)                               # MSE sau mỗi epoch
            objective = 0.5 * loss + self.dieu_chuan(w)                      # J = ½·MSE + α·‖w‖₁
            hist["epoch"].append(epoch + 1)
            hist["lr"].append(float(lr))
            hist["loss_train"].append(loss)
            hist["objective"].append(float(objective))
            if not np.isfinite(objective) or objective > 1e12:
                self.diverged_ = True
                log.line(f"    Kết thúc epoch {epoch + 1}: loss = {loss:.6g}, hàm mục tiêu = {objective:.6g} -> PHÂN KỲ. "
                         f"Dừng, dùng bộ tham số của epoch tốt nhất trước đó ({self.best_epoch_}).")
                warnings.warn(f"Loss phân kỳ ở epoch {epoch + 1} (learning_rate = {lr:g} quá lớn): giảm "
                              "learning_rate.", ConvergenceWarning)
                break
            # Bước 6: so sánh loss (holdout nếu early_stopping) để giữ bộ (w, b) tốt nhất
            monitor = objective
            if self.early_stopping:
                monitor = self.ham_mat_mat(X_ho, y_ho, w, b)
                hist["loss_holdout"].append(monitor)
            if log.active:
                log.line(f"    Kết thúc epoch {epoch + 1}: loss_train (MSE) = {loss:.6f}, hàm mục tiêu = {objective:.6f}"
                         + (f", loss_holdout = {monitor:.6f}" if self.early_stopping else "")
                         + f", ‖w‖ = {np.linalg.norm(w):.4f}, số trọng số khác 0 = {np.count_nonzero(w):,}/{w.size:,}")
            ten = "loss_holdout" if self.early_stopping else "hàm mục tiêu"
            prev_best = best
            if monitor < best - self.tol:
                best, best_w, best_b, no_improve, self.best_epoch_ = monitor, w.copy(), b, 0, epoch + 1
                log.line(f"    Bước 6: {ten} = {monitor:.6f} < tốt nhất cũ {prev_best:.6f} - tol ({self.tol:g}) "
                         f"-> CẢI THIỆN, lưu bộ tham số của epoch {epoch + 1}")
            else:
                no_improve += 1
                log.line(f"    Bước 6: {ten} = {monitor:.6f} không giảm quá tol so với tốt nhất {best:.6f} "
                         f"(epoch {self.best_epoch_}) -> {no_improve}/{self.n_iter_no_change} epoch liên tiếp không cải thiện")
            if no_improve >= self.n_iter_no_change:
                if self.lr_schedule == "adaptive" and lr / 5 > 1e-6:
                    lr, no_improve = lr / 5, 0
                    log.line(f"    Quyết định: lr_schedule = adaptive -> giảm η còn {lr:g}, chạy tiếp")
                    continue
                self.converged_ = True
                log.line(f"    Quyết định: DỪNG - {self.n_iter_no_change} epoch liên tiếp không cải thiện (hội tụ)")
                break
            if epoch + 1 < self.epochs:
                log.line("    Quyết định: chưa đủ điều kiện dừng -> chạy epoch tiếp theo")
            else:
                log.line("    Quyết định: đã chạy hết số epoch tối đa -> dừng")

        if not self.converged_ and not self.diverged_:
            warnings.warn(f"Chạy hết {self.epochs} epoch mà loss vẫn còn giảm (> tol = {self.tol:g}): "
                          "tăng epochs hoặc learning_rate.", ConvergenceWarning)
        if self.early_stopping or self.diverged_:
            w, b = best_w, best_b
        # đưa hệ số về đơn vị gốc của nhãn: y = y_scale·(X·w + b) + y_mean
        self.coef_ = w * self.y_scale_
        self.intercept_ = float(b * self.y_scale_ + self.y_mean_)
        if log.active:
            state = ("PHÂN KỲ" if self.diverged_ else "hội tụ (dừng sớm)" if self.converged_
                     else "CHƯA HỘI TỤ (hết epochs mà loss vẫn giảm)")
            used = (f"bộ (w, b) của epoch tốt nhất {self.best_epoch_}" if self.early_stopping or self.diverged_
                    else f"bộ (w, b) của epoch cuối {len(hist['epoch'])}")
            log.step(f"Kết thúc huấn luyện sau {len(hist['epoch'])} epoch: {state}; dùng {used}")
            log.line(f"    Đổi hệ số về đơn vị gốc của nhãn: coef = w·{self.y_scale_:.6g}, "
                     f"intercept = b·{self.y_scale_:.6g} + {self.y_mean_:.6g} = {self.intercept_:.6g}")
            log.line("    15 trọng số có |giá trị| lớn nhất:")
            c = self.coef_
            for f in np.argsort(np.abs(c))[::-1][:15]:
                log.line(f"    {log.name(int(f)):<45} {c[f]:+.6f}")
        self.n_iter_ = len(hist["epoch"])
        self.history_ = hist
        self.n_features_in_ = n
        return self

    # ---------------------------------------------------------------- Dự đoán
    def predict(self, X):
        return np.asarray(X @ self.coef_).ravel() + self.intercept_


def build(task, params=None):
    prep, p = tasks.split_params(task, ALGO, tasks.full_params(task, ALGO, DEFAULTS, params or {}))
    return tasks.pipeline(task, ALGO, LassoRegressionGD(**p), prep)


def train(task, **params):
    return fit.fit_and_save(task, ALGO, build, DEFAULTS, params)


if __name__ == "__main__":
    # Gọi train qua module src.train_<thuật toán> (không phải __main__) để file .pkl ghi đúng đường dẫn
    # lớp mô hình; nếu không, validate / app sẽ không nạp lại được mô hình.
    import importlib

    from src import runs
    runs.cli(importlib.import_module(f"src.train_{ALGO}").train, ALGO, DEFAULTS)
