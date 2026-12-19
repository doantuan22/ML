"""Huấn luyện Logistic Regression trên tập train (xac_suat_huy xác suất hủy; đối chứng review_khan, luat_chu_de).
Toàn bộ thuật toán viết trong file này theo lý thuyết buổi 7-8 (phân loại 2 lớp, nhãn y ∈ {0, 1}):

    Bước 1: khởi tạo w = 0 (n phần tử), b = 0
    Bước 2: tính z = X·w + b, xác suất dự đoán lớp 1:  ŷ = σ(z) = 1 / (1 + e^(-z))
    Bước 3: hàm mất mát BCE  J = -(1/m) Σ [y·log(ŷ) + (1 - y)·log(1 - ŷ)]
    Bước 4: đạo hàm  dw = (1/m) Xᵀ(ŷ - y),  db = (1/m) Σ (ŷ - y)
    Bước 5: cập nhật  w = w - η·dw,  b = b - η·db
    Bước 6 (buổi 8): sau mỗi epoch tính loss, nếu early_stopping thì tính loss trên phần holdout
            (tách từ tập train) và giữ bộ (w, b) tốt nhất.

Mở rộng so với tài liệu (đều có thể tắt về đúng công thức gốc):
    - mini-batch: bước 2-5 chạy trên từng nhóm batch_size mẫu thay vì toàn bộ m mẫu
    - momentum: v = momentum·v - η·dw, w = w + v   (momentum = 0 -> đúng bước 5)
    - điều chuẩn: J + α·[(1 - l1_ratio)/2·‖w‖² + l1_ratio·‖w‖₁]   (alpha = 0 -> BCE thuần)
    - class_weight = "balanced": mẫu lớp ít được nhân trọng số m / (2·m_lớp) trong J và đạo hàm
Chỉnh được learning rate, số epoch, batch size, momentum; loss sau từng epoch được lưu để vẽ biểu đồ."""
import warnings

import numpy as np
import scipy.sparse as sp
from sklearn.base import BaseEstimator, ClassifierMixin

from src import fit, run_log, tasks

ALGO = "logistic"
DEFAULTS = {"learning_rate": 0.05, "lr_schedule": "constant", "power_t": 0.5, "epochs": 200, "batch_size": 256,
            "momentum": 0.9, "early_stopping": False, "validation_fraction": 0.1, "n_iter_no_change": 5,
            "tol": 1e-3, "fit_intercept": True, "shuffle": True, "random_state": 42,
            "alpha": 1e-4, "l1_ratio": 0.0, "class_weight": None}
CHOICES = {"learning_rate": [0.0001, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5],
           "lr_schedule": ["constant", "invscaling", "adaptive"], "power_t": [0.25, 0.5, 1.0],
           "epochs": [10, 20, 50, 100, 200, 500, 1000], "batch_size": [1, 32, 64, 128, 256, 512, 1024, 4096],
           "momentum": [0.0, 0.5, 0.9, 0.95, 0.99], "validation_fraction": [0.1, 0.15, 0.2],
           "n_iter_no_change": [3, 5, 10, 20], "tol": [1e-6, 1e-5, 1e-4, 1e-3],
           "alpha": [0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2], "l1_ratio": [0.0, 0.25, 0.5, 0.75, 1.0],
           "class_weight": [None, "balanced"]}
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
    "alpha": "độ mạnh điều chuẩn α; lớn = hệ số nhỏ, ít overfit; 0 = không điều chuẩn",
    "l1_ratio": "tỷ lệ L1 trong điều chuẩn: 0 = L2, 1 = L1 (hệ số về đúng 0), giữa = Elastic-Net",
    "class_weight": "balanced: tăng trọng số lớp ít trong loss",
}


class ConvergenceWarning(UserWarning):
    """Cảnh báo chưa hội tụ / phân kỳ (fit.py nhận ra qua tên lớp)."""


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))     # cắt z để e^(-z) không tràn số


class LogisticRegressionGD(ClassifierMixin, BaseEstimator):
    def __init__(self, learning_rate=0.05, lr_schedule="constant", power_t=0.5, epochs=200, batch_size=256,
                 momentum=0.9, early_stopping=False, validation_fraction=0.1, n_iter_no_change=5, tol=1e-3,
                 fit_intercept=True, shuffle=True, random_state=42, alpha=1e-4, l1_ratio=0.0, class_weight=None):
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
        self.l1_ratio = l1_ratio
        self.class_weight = class_weight

    # ---------------------------------------------------------------- Bước 2: xác suất dự đoán
    def du_doan(self, X, w, b):
        z = np.asarray(X @ w).ravel() + b
        return sigmoid(z)

    # ---------------------------------------------------------------- Bước 3: hàm mất mát BCE
    def ham_mat_mat(self, X, y, sw, w, b):
        p = np.clip(self.du_doan(X, w, b), 1e-15, 1 - 1e-15)
        bce = -(y * np.log(p) + (1 - y) * np.log(1 - p))
        return float(np.sum(sw * bce) / np.sum(sw))

    def dieu_chuan(self, w):
        return self.alpha * (0.5 * (1 - self.l1_ratio) * np.sum(w ** 2) + self.l1_ratio * np.sum(np.abs(w)))

    # ---------------------------------------------------------------- Bước 4: đạo hàm
    def dao_ham(self, X, y, sw, w, b):
        e = (self.du_doan(X, w, b) - y) * sw                  # ŷ - y (nhân trọng số mẫu)
        m = np.sum(sw)
        dw = np.asarray(X.T @ e).ravel() / m + self.alpha * (1 - self.l1_ratio) * w
        db = np.sum(e) / m
        return dw, db

    # ---------------------------------------------------------------- Bước 5: cập nhật tham số
    def cap_nhat(self, w, b, dw, db, vw, vb, lr):
        vw = self.momentum * vw - lr * dw
        w = w + vw
        if self.fit_intercept:
            vb = self.momentum * vb - lr * db
            b = b + vb
        if self.l1_ratio > 0:                                  # phần L1: soft-threshold, hệ số nhỏ về đúng 0
            w = np.sign(w) * np.maximum(np.abs(w) - lr * self.alpha * self.l1_ratio, 0.0)
        return w, b, vw, vb

    # ---------------------------------------------------------------- Huấn luyện
    def tach_holdout(self, y):
        """Tách validation_fraction mẫu của mỗi lớp làm holdout (giữ tỷ lệ lớp)."""
        rng = np.random.default_rng(self.random_state)
        hold = []
        for c in np.unique(y):
            idx = rng.permutation(np.flatnonzero(y == c))
            hold.append(idx[:max(1, int(round(self.validation_fraction * len(idx))))])
        hold = np.sort(np.concatenate(hold))
        return np.setdiff1d(np.arange(len(y)), hold), hold

    def fit(self, X, y):
        X = X.tocsr() if sp.issparse(X) else np.asarray(X, dtype=float)
        y_raw = np.asarray(y)
        self.classes_ = np.unique(y_raw)
        if len(self.classes_) != 2:
            raise ValueError("Logistic Regression chỉ phân 2 lớp; nhiều lớp dùng Softmax Regression.")
        y = (y_raw == self.classes_[1]).astype(float)          # lớp thứ hai -> 1, lớp đầu -> 0
        if self.class_weight == "balanced":                    # w_i = m / (2·m_lớp)
            counts = np.array([np.sum(y == 0), np.sum(y == 1)])
            sw = (len(y) / (2 * counts))[y.astype(int)]
        else:
            sw = np.ones(len(y))
        if self.early_stopping:
            tr, ho = self.tach_holdout(y)
            X_ho, y_ho, sw_ho = X[ho], y[ho], sw[ho]
            X, y, sw = X[tr], y[tr], sw[tr]
        m, n = X.shape

        # Bước 1: khởi tạo tham số
        w, b = np.zeros(n), 0.0
        vw, vb = np.zeros(n), 0.0
        rng = np.random.default_rng(self.random_state)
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
            log.step(f"Mã hóa nhãn: lớp {self.classes_[0]} -> y = 0, lớp {self.classes_[1]} -> y = 1; "
                     f"tỷ lệ y = 1 trong phần train = {y.mean():.4f}")
            log.step("Trọng số mẫu: " + (f"balanced w_i = m / (2·m_lớp): lớp 0 -> {sw[y == 0][0]:.4f}, "
                                          f"lớp 1 -> {sw[y == 1][0]:.4f}" if self.class_weight == "balanced"
                                          else "bằng 1 cho mọi mẫu"))
            if self.early_stopping:
                log.step(f"Tách holdout cho early_stopping: {m:,} mẫu để cập nhật trọng số, {len(ho):,} mẫu holdout "
                         f"({self.validation_fraction:.0%} của tập train)")
            log.step(f"Bước 1: khởi tạo w = 0 ({n:,} phần tử), b = 0; vận tốc momentum vw = 0, vb = 0")
            log.kv({"learning_rate η": self.learning_rate, "lr_schedule": self.lr_schedule, "epochs tối đa": self.epochs,
                    "batch_size": self.batch_size, "số mini-batch mỗi epoch": n_batch, "momentum": self.momentum,
                    "alpha": self.alpha, "l1_ratio": self.l1_ratio, "early_stopping": self.early_stopping, "tol": self.tol,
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
            Xs, ys, sws = X[order], y[order], sw[order]
            for start in range(0, m, self.batch_size):
                xb, yb, wb = Xs[start:start + self.batch_size], ys[start:start + self.batch_size], \
                    sws[start:start + self.batch_size]
                ghi = log.active and (log.every_batch or start == 0 or start + self.batch_size >= m)
                if ghi:
                    i = start // self.batch_size + 1
                    p_b = self.du_doan(xb, w, b)                                  # bước 2
                    loss_b = self.ham_mat_mat(xb, yb, wb, w, b)                   # bước 3
                    w_old = w.copy()
                dw, db = self.dao_ham(xb, yb, wb, w, b)                       # bước 2 + bước 4
                w, b, vw, vb = self.cap_nhat(w, b, dw, db, vw, vb, lr)       # bước 5
                if ghi:
                    log.line(f"    {i:>7} | {len(yb):>6} | {p_b.mean():>10.4f} | {loss_b:>10.6f} | "
                             f"{np.linalg.norm(dw):>9.3e} | {db:>+9.2e} | "
                             f"{np.linalg.norm(w - w_old):>9.3e} | {np.linalg.norm(w):>9.4f} | {b:>+7.4f}")

            loss = self.ham_mat_mat(X, y, sw, w, b)                           # bước 3 sau mỗi epoch
            objective = loss + self.dieu_chuan(w)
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
                monitor = self.ham_mat_mat(X_ho, y_ho, sw_ho, w, b)
                hist["loss_holdout"].append(monitor)
            if log.active:
                log.line(f"    Kết thúc epoch {epoch + 1}: loss_train (BCE) = {loss:.6f}, hàm mục tiêu = {objective:.6f}"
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
        self.coef_ = w[None, :]                                  # (1, n)
        self.intercept_ = np.array([b])
        if log.active:
            state = ("PHÂN KỲ" if self.diverged_ else "hội tụ (dừng sớm)" if self.converged_
                     else "CHƯA HỘI TỤ (hết epochs mà loss vẫn giảm)")
            used = (f"bộ (w, b) của epoch tốt nhất {self.best_epoch_}" if self.early_stopping or self.diverged_
                    else f"bộ (w, b) của epoch cuối {len(hist['epoch'])}")
            log.step(f"Kết thúc huấn luyện sau {len(hist['epoch'])} epoch: {state}; dùng {used}")
            log.line("    15 trọng số có |giá trị| lớn nhất:")
            c = self.coef_[0]
            for f in np.argsort(np.abs(c))[::-1][:15]:
                log.line(f"    {log.name(int(f)):<45} {c[f]:+.6f}")
        self.n_iter_ = len(hist["epoch"])
        self.history_ = hist
        self.n_features_in_ = n
        return self

    # ---------------------------------------------------------------- Dự đoán
    def decision_function(self, X):
        return np.asarray(X @ self.coef_[0]).ravel() + self.intercept_[0]

    def predict_proba(self, X):
        p = sigmoid(self.decision_function(X))
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]


def build(task, params=None):
    prep, p = tasks.split_params(task, ALGO, tasks.full_params(task, ALGO, DEFAULTS, params or {}))
    return tasks.pipeline(task, ALGO, LogisticRegressionGD(**p), prep)


def train(task, **params):
    return fit.fit_and_save(task, ALGO, build, DEFAULTS, params)


if __name__ == "__main__":
    # Gọi train qua module src.train_<thuật toán> (không phải __main__) để file .pkl ghi đúng đường dẫn
    # lớp mô hình; nếu không, validate / app sẽ không nạp lại được mô hình.
    import importlib

    from src import runs
    runs.cli(importlib.import_module(f"src.train_{ALGO}").train, ALGO, DEFAULTS)
