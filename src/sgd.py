"""Mô hình tuyến tính train bằng mini-batch SGD (tự viết bằng numpy) để chỉnh được learning rate, số epoch,
batch size, momentum và ghi loss sau từng epoch.
SGDClassifierEpochs: 2 lớp -> Logistic (sigmoid + cross-entropy); >2 lớp -> Softmax (softmax + cross-entropy).
SGDRegressorEpochs: hồi quy tuyến tính (MSE); alpha + l1_ratio cho Ridge (L2) / Lasso (L1, bước proximal)."""
import warnings

import numpy as np
import scipy.sparse as sp
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_sample_weight


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))


def _softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


COMMON_DEFAULTS = {"learning_rate": 0.05, "lr_schedule": "constant", "power_t": 0.5, "epochs": 200, "batch_size": 256,
                   "momentum": 0.9, "early_stopping": False, "validation_fraction": 0.1, "n_iter_no_change": 5,
                   "tol": 1e-3, "fit_intercept": True, "shuffle": True, "random_state": 42}
COMMON_CHOICES = {"learning_rate": [0.0001, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5],
                  "lr_schedule": ["constant", "invscaling", "adaptive"], "power_t": [0.25, 0.5, 1.0],
                  "epochs": [10, 20, 50, 100, 200, 500, 1000], "batch_size": [1, 32, 64, 128, 256, 512, 1024, 4096],
                  "momentum": [0.0, 0.5, 0.9, 0.95, 0.99], "validation_fraction": [0.1, 0.15, 0.2],
                  "n_iter_no_change": [3, 5, 10, 20], "tol": [1e-6, 1e-5, 1e-4, 1e-3]}
COMMON_HELP = {
    "learning_rate": "tốc độ học η: độ dài bước cập nhật trọng số; lớn quá -> loss dao động / phân kỳ, nhỏ quá -> hội tụ chậm",
    "lr_schedule": "constant: giữ η; invscaling: η / (epoch+1)^power_t; adaptive: chia η cho 5 khi loss ngừng giảm",
    "power_t": "số mũ giảm η khi lr_schedule = invscaling",
    "epochs": "số epoch tối đa (mỗi epoch duyệt hết dữ liệu train một lần)",
    "batch_size": "số mẫu mỗi lần cập nhật (1 = SGD thuần, lớn = ổn định hơn nhưng ít bước hơn)",
    "momentum": "quán tính: cộng dồn hướng của các bước trước (0 = SGD thường)",
    "early_stopping": "tách validation_fraction của tập train làm holdout, dừng khi loss holdout ngừng giảm, "
                      "giữ trọng số ở epoch tốt nhất",
    "validation_fraction": "tỷ lệ tập train tách làm holdout khi early_stopping (không đụng tập validation)",
    "n_iter_no_change": "số epoch liên tiếp loss không giảm quá tol thì dừng",
    "tol": "mức giảm loss tối thiểu để tính là còn tiến bộ",
    "fit_intercept": "có học hệ số chặn (bias) hay không",
    "shuffle": "xáo trộn dữ liệu đầu mỗi epoch",
    "random_state": "hạt giống ngẫu nhiên (xáo trộn, tách holdout)",
    "alpha": "độ mạnh điều chuẩn λ (L2 cho Ridge/Logistic, L1 cho Lasso); lớn = hệ số nhỏ, ít overfit",
    "l1_ratio": "tỷ lệ L1 trong điều chuẩn: 0 = L2, 1 = L1 (hệ số về đúng 0), giữa = Elastic-Net",
    "class_weight": "balanced: tăng trọng số lớp ít trong loss",
}


class _SGDBase(BaseEstimator):
    def __init__(self, learning_rate=0.01, lr_schedule="constant", power_t=0.5, epochs=100, batch_size=256,
                 momentum=0.9, alpha=1e-4, l1_ratio=0.0, early_stopping=False, validation_fraction=0.1,
                 n_iter_no_change=5, tol=1e-4, fit_intercept=True, shuffle=True, random_state=42):
        self.learning_rate = learning_rate
        self.lr_schedule = lr_schedule
        self.power_t = power_t
        self.epochs = epochs
        self.batch_size = batch_size
        self.momentum = momentum
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.early_stopping = early_stopping
        self.validation_fraction = validation_fraction
        self.n_iter_no_change = n_iter_no_change
        self.tol = tol
        self.fit_intercept = fit_intercept
        self.shuffle = shuffle
        self.random_state = random_state

    def _penalty(self, W):
        return self.alpha * (0.5 * (1 - self.l1_ratio) * np.sum(W ** 2) + self.l1_ratio * np.sum(np.abs(W)))

    def _lr(self, epoch, lr):
        if self.lr_schedule == "invscaling":
            return self.learning_rate / (epoch + 1) ** self.power_t
        return lr

    def _run(self, X, Y, sw, stratify=None):
        """Vòng lặp epoch chung. Y: ma trận mục tiêu (n, K) đã mã hóa; sw: trọng số mẫu."""
        X = X.tocsr() if sp.issparse(X) else np.asarray(X, dtype=float)
        rng = np.random.default_rng(self.random_state)
        if self.early_stopping:
            idx_tr, idx_ho = train_test_split(np.arange(X.shape[0]), test_size=self.validation_fraction,
                                              random_state=self.random_state, stratify=stratify)
            Xho, Yho, swho = X[idx_ho], Y[idx_ho], sw[idx_ho]
            X, Y, sw = X[idx_tr], Y[idx_tr], sw[idx_tr]
        n, d, k = X.shape[0], X.shape[1], Y.shape[1]
        W, b = np.zeros((d, k)), np.zeros(k)
        vW, vb = np.zeros_like(W), np.zeros_like(b)
        lr = self.learning_rate
        hist = {"epoch": [], "lr": [], "loss_train": [], "objective": []}
        if self.early_stopping:
            hist["loss_holdout"] = []
        best, best_W, best_b, no_improve = np.inf, W.copy(), b.copy(), 0
        self.converged_, self.diverged_, self.best_epoch_ = False, False, 0
        for epoch in range(self.epochs):
            lr = self._lr(epoch, lr)
            order = rng.permutation(n) if self.shuffle else np.arange(n)
            Xs, Ys, sws = X[order], Y[order], sw[order]
            for start in range(0, n, self.batch_size):
                xb, yb, wb = Xs[start:start + self.batch_size], Ys[start:start + self.batch_size], \
                    sws[start:start + self.batch_size]
                G = (self._output(np.asarray(xb @ W) + b) - yb) * wb[:, None]
                gW = np.asarray(xb.T @ G) / wb.sum() + self.alpha * (1 - self.l1_ratio) * W
                vW = self.momentum * vW - lr * gW
                W = W + vW
                if self.fit_intercept:
                    vb = self.momentum * vb - lr * G.sum(axis=0) / wb.sum()
                    b = b + vb
                if self.l1_ratio > 0:
                    W = np.sign(W) * np.maximum(np.abs(W) - lr * self.alpha * self.l1_ratio, 0.0)
            loss = self._loss(X, Y, sw, W, b)
            objective = self._data_scale * loss + self._penalty(W)
            hist["epoch"].append(epoch + 1)
            hist["lr"].append(float(lr))
            hist["loss_train"].append(float(loss))
            hist["objective"].append(float(objective))
            if not np.isfinite(objective) or objective > 1e12:
                self.diverged_ = True
                warnings.warn(f"Loss phân kỳ ở epoch {epoch + 1} (learning_rate = {lr:g} quá lớn): giảm "
                              "learning_rate.", ConvergenceWarning)
                break
            monitor = objective
            if self.early_stopping:
                monitor = self._loss(Xho, Yho, swho, W, b)
                hist["loss_holdout"].append(float(monitor))
            if monitor < best - self.tol:
                best, best_W, best_b, no_improve, self.best_epoch_ = monitor, W.copy(), b.copy(), 0, epoch + 1
            else:
                no_improve += 1
            if no_improve >= self.n_iter_no_change:
                if self.lr_schedule == "adaptive" and lr / 5 > 1e-6:
                    lr, no_improve = lr / 5, 0
                    continue
                self.converged_ = True
                break
        if not self.converged_ and not self.diverged_:
            warnings.warn(f"Chạy hết {self.epochs} epoch mà loss vẫn còn giảm (> tol = {self.tol:g}): "
                          "tăng epochs hoặc learning_rate.", ConvergenceWarning)
        if self.early_stopping or self.diverged_:
            W, b = best_W, best_b
        self.n_iter_ = len(hist["epoch"])
        self.history_ = hist
        self.n_features_in_ = d
        return W, b


class SGDClassifierEpochs(ClassifierMixin, _SGDBase):
    def __init__(self, learning_rate=0.01, lr_schedule="constant", power_t=0.5, epochs=100, batch_size=256,
                 momentum=0.9, alpha=1e-4, l1_ratio=0.0, early_stopping=False, validation_fraction=0.1,
                 n_iter_no_change=5, tol=1e-4, fit_intercept=True, shuffle=True, random_state=42, class_weight=None):
        super().__init__(learning_rate, lr_schedule, power_t, epochs, batch_size, momentum, alpha, l1_ratio,
                         early_stopping, validation_fraction, n_iter_no_change, tol, fit_intercept, shuffle,
                         random_state)
        self.class_weight = class_weight

    _data_scale = 1.0

    def _output(self, z):
        return _sigmoid(z) if z.shape[1] == 1 else _softmax(z)

    def _loss(self, X, Y, sw, W, b):
        P = np.clip(self._output(np.asarray(X @ W) + b), 1e-15, 1 - 1e-15)
        if Y.shape[1] == 1:
            ce = -(Y[:, 0] * np.log(P[:, 0]) + (1 - Y[:, 0]) * np.log(1 - P[:, 0]))
        else:
            ce = -np.sum(Y * np.log(P), axis=1)
        return float(np.sum(sw * ce) / np.sum(sw))

    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        idx = np.searchsorted(self.classes_, y)
        Y = idx[:, None].astype(float) if len(self.classes_) == 2 else np.eye(len(self.classes_))[idx]
        sw = compute_sample_weight(self.class_weight, y) if self.class_weight else np.ones(len(y))
        W, b = self._run(X, Y, sw, stratify=y)
        self.coef_, self.intercept_ = W.T, b
        return self

    def decision_function(self, X):
        z = np.asarray(X @ self.coef_.T) + self.intercept_
        return z[:, 0] if z.shape[1] == 1 else z

    def predict_proba(self, X):
        z = np.asarray(X @ self.coef_.T) + self.intercept_
        if z.shape[1] == 1:
            p = _sigmoid(z[:, 0])
            return np.column_stack([1 - p, p])
        return _softmax(z)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


class SGDRegressorEpochs(RegressorMixin, _SGDBase):
    """Mục tiêu được chuẩn hóa (trừ trung bình, chia độ lệch chuẩn) khi train để learning rate không phụ thuộc
    đơn vị của nhãn; hệ số trả về theo đơn vị gốc. Loss ghi lại là MSE trên thang đã chuẩn hóa;
    hàm mục tiêu tối ưu là 0,5·MSE + điều chuẩn."""
    _data_scale = 0.5

    def _output(self, z):
        return z

    def _loss(self, X, Y, sw, W, b):
        r = (np.asarray(X @ W) + b - Y)[:, 0]
        return float(np.sum(sw * r ** 2) / np.sum(sw))

    def fit(self, X, y):
        y = np.asarray(y, dtype=float)
        self.y_mean_, self.y_scale_ = float(y.mean()), float(y.std() or 1.0)
        Y = ((y - self.y_mean_) / self.y_scale_)[:, None]
        W, b = self._run(X, Y, np.ones(len(y)))
        self.coef_ = W[:, 0] * self.y_scale_
        self.intercept_ = float(b[0] * self.y_scale_ + self.y_mean_)
        return self

    def predict(self, X):
        return np.asarray(X @ self.coef_).ravel() + self.intercept_
