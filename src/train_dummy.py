"""Huấn luyện mô hình mốc trên tập train: DummyClassifier / DummyRegressor, và mốc nghiệp vụ otb_k × tỷ lệ cho M4."""
from sklearn.dummy import DummyClassifier, DummyRegressor

from src import fit, tasks
from src.features import RatioBaseline

ALGO = "dummy"
DEFAULTS = {"strategy": "auto", "quantile": 0.5}
CHOICES = {"strategy": ["auto", "prior", "most_frequent", "stratified", "uniform", "mean", "median", "quantile",
                        "ratio"]}
HELP = {"strategy": "phân loại: prior/most_frequent/stratified/uniform; hồi quy: mean/median/quantile; "
                    "M4: ratio = otb_k × tỷ lệ; auto = prior hoặc mean",
        "quantile": "phân vị dùng khi strategy = quantile"}


def build(task, params=None):
    p = tasks.full_params(task, ALGO, DEFAULTS, params or {})
    spec, strategy = tasks.TASKS[task], p["strategy"]
    if strategy == "ratio":
        return RatioBaseline(col=f"otb_{spec['k']}")
    if spec["kind"] == "regression":
        strategy = "mean" if strategy == "auto" else strategy
        return tasks.pipeline(task, ALGO, DummyRegressor(strategy=strategy, quantile=p["quantile"]
                                                         if strategy == "quantile" else None))
    return tasks.pipeline(task, ALGO, DummyClassifier(strategy="prior" if strategy == "auto" else strategy,
                                                      random_state=42))


def train(task, **params):
    return fit.fit_and_save(task, ALGO, build, DEFAULTS, params)


if __name__ == "__main__":
    from src import runs
    runs.cli(train, ALGO, DEFAULTS)
