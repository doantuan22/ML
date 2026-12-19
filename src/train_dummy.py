"""Huấn luyện mô hình mốc trên tập train: DummyClassifier / DummyRegressor, và mốc nghiệp vụ otb_k × tỷ lệ cho M4."""
import time

from sklearn.dummy import DummyClassifier, DummyRegressor

from src import runs, tasks
from src.features import RatioBaseline

ALGO = "dummy"
DEFAULTS = {"strategy": "auto"}
CHOICES = {"strategy": ["auto", "prior", "most_frequent", "stratified", "mean", "median", "ratio"]}


def build(task, strategy="auto"):
    spec = tasks.TASKS[task]
    if strategy == "ratio":
        return RatioBaseline(col=f"otb_{spec['k']}")
    if spec["kind"] == "regression":
        return tasks.pipeline(task, ALGO, DummyRegressor(strategy="mean" if strategy == "auto" else strategy))
    return tasks.pipeline(task, ALGO, DummyClassifier(strategy="prior" if strategy == "auto" else strategy,
                                                      random_state=42))


def train(task, strategy="auto"):
    X, y = tasks.load(task, "train")
    start = time.perf_counter()
    model = build(task, strategy).fit(X, y)
    return runs.save(task, ALGO, model, {"strategy": strategy}, time.perf_counter() - start, len(y))


if __name__ == "__main__":
    runs.cli(train, ALGO, DEFAULTS)
