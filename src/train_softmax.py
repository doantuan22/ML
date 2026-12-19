"""Huấn luyện Softmax Regression (LogisticRegression nhiều lớp, solver lbfgs) trên tập train (M2 thời điểm hủy; đối chứng M6)."""
import time

from sklearn.linear_model import LogisticRegression

from src import runs, tasks

ALGO = "softmax"
DEFAULTS = {"C": 1.0, "class_weight": None, "changeable": False}
CHOICES = {"C": [0.001, 0.01, 0.1, 1.0, 10.0, 100.0], "class_weight": [None, "balanced"]}


def build(task, C=1.0, class_weight=None, changeable=False):
    return tasks.pipeline(task, ALGO, LogisticRegression(alpha=1 / C, class_weight=class_weight, max_iter=3000), changeable)


def train(task, C=1.0, class_weight=None, changeable=False):
    params = {"C": C, "class_weight": class_weight, "changeable": changeable}
    X, y = tasks.load(task, "train")
    start = time.perf_counter()
    model = build(task, **params).fit(X, y)
    return runs.save(task, ALGO, model, params, time.perf_counter() - start, len(y))


if __name__ == "__main__":
    runs.cli(train, ALGO, DEFAULTS)
