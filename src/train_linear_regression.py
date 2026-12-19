"""Huấn luyện Linear Regression trên tập train (mốc của M4 dự báo theo đêm và M7 số sao)."""
import time

from sklearn.linear_model import LinearRegression

from src import runs, tasks

ALGO = "linear_regression"
DEFAULTS = {}
CHOICES = {}


def build(task):
    return tasks.pipeline(task, ALGO, LinearRegression())


def train(task):
    X, y = tasks.load(task, "train")
    start = time.perf_counter()
    model = build(task).fit(X, y)
    return runs.save(task, ALGO, model, {}, time.perf_counter() - start, len(y))


if __name__ == "__main__":
    runs.cli(train, ALGO, DEFAULTS)
