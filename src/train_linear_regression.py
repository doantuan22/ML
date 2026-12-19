"""Huấn luyện Linear Regression (MSE, không điều chuẩn) bằng mini-batch SGD trên tập train (M4, đối chứng M7).
Chỉnh được learning rate, số epoch, batch size, momentum; loss sau từng epoch được lưu để vẽ biểu đồ."""
from src import fit, tasks
from src.sgd import COMMON_CHOICES, COMMON_DEFAULTS, COMMON_HELP, SGDRegressorEpochs

ALGO = "linear_regression"
DEFAULTS = COMMON_DEFAULTS
CHOICES = COMMON_CHOICES
HELP = COMMON_HELP


def build(task, params=None):
    prep, p = tasks.split_params(task, ALGO, tasks.full_params(task, ALGO, DEFAULTS, params or {}))
    return tasks.pipeline(task, ALGO, SGDRegressorEpochs(**p, alpha=0.0, l1_ratio=0.0), prep)


def train(task, **params):
    return fit.fit_and_save(task, ALGO, build, DEFAULTS, params)


if __name__ == "__main__":
    from src import runs
    runs.cli(train, ALGO, DEFAULTS)
