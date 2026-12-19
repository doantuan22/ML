"""Huấn luyện Lasso Regression trên tập train (M7 số sao và danh sách từ; chọn đặc trưng ở M4)."""
import time

from sklearn.linear_model import Lasso

from src import runs, tasks

ALGO = "lasso"
DEFAULTS = {"alpha": 0.1}
CHOICES = {"alpha": [1e-4, 3e-4, 1e-3, 3e-3, 0.01, 0.1, 1.0, 10.0]}


def build(task, alpha=0.1):
    return tasks.pipeline(task, ALGO, Lasso(alpha=alpha, max_iter=50000))


def train(task, alpha=0.1):
    X, y = tasks.load(task, "train")
    start = time.perf_counter()
    model = build(task, alpha).fit(X, y)
    return runs.save(task, ALGO, model, {"alpha": alpha}, time.perf_counter() - start, len(y))


if __name__ == "__main__":
    runs.cli(train, ALGO, DEFAULTS)
