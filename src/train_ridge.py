"""Huấn luyện Ridge Regression trên tập train (M4 dự báo theo đêm; so sánh ở M7)."""
import time

from sklearn.linear_model import Ridge

from src import runs, tasks

ALGO = "ridge"
DEFAULTS = {"alpha": 1.0}
CHOICES = {"alpha": [0.01, 0.1, 1.0, 10.0, 100.0]}


def build(task, alpha=1.0):
    return tasks.pipeline(task, ALGO, Ridge(alpha=alpha))


def train(task, alpha=1.0):
    X, y = tasks.load(task, "train")
    start = time.perf_counter()
    model = build(task, alpha).fit(X, y)
    return runs.save(task, ALGO, model, {"alpha": alpha}, time.perf_counter() - start, len(y))


if __name__ == "__main__":
    runs.cli(train, ALGO, DEFAULTS)
