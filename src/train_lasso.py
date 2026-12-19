"""Huấn luyện Lasso Regression (MSE + điều chuẩn L1, bước proximal đưa hệ số về đúng 0) bằng mini-batch SGD trên tập train (M7 số sao; đối chứng M4).
Chỉnh được learning rate, số epoch, batch size, momentum, alpha; loss sau từng epoch được lưu."""
from src import fit, tasks
from src.sgd import COMMON_CHOICES, COMMON_DEFAULTS, COMMON_HELP, SGDRegressorEpochs

ALGO = "lasso"
DEFAULTS = COMMON_DEFAULTS | {"alpha": 1e-3}
CHOICES = COMMON_CHOICES | {"alpha": [1e-6, 1e-5, 1e-4, 1e-3, 1e-2]}
HELP = COMMON_HELP


def build(task, params=None):
    prep, p = tasks.split_params(task, ALGO, tasks.full_params(task, ALGO, DEFAULTS, params or {}))
    return tasks.pipeline(task, ALGO, SGDRegressorEpochs(**p, l1_ratio=1.0), prep)


def train(task, **params):
    return fit.fit_and_save(task, ALGO, build, DEFAULTS, params)


if __name__ == "__main__":
    from src import runs
    runs.cli(train, ALGO, DEFAULTS)
