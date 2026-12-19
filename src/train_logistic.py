"""Huấn luyện Logistic Regression bằng mini-batch SGD trên tập train (M1 xác suất hủy; đối chứng M5, M9).
Chỉnh được learning rate, số epoch, batch size, momentum; loss sau từng epoch được lưu để vẽ biểu đồ."""
from src import fit, tasks
from src.sgd import COMMON_CHOICES, COMMON_DEFAULTS, COMMON_HELP, SGDClassifierEpochs

ALGO = "logistic"
DEFAULTS = COMMON_DEFAULTS | {"alpha": 1e-4, "l1_ratio": 0.0, "class_weight": None}
CHOICES = COMMON_CHOICES | {"alpha": [0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2], "l1_ratio": [0.0, 0.25, 0.5, 0.75, 1.0],
                            "class_weight": [None, "balanced"]}
HELP = COMMON_HELP


def build(task, params=None):
    prep, p = tasks.split_params(task, ALGO, tasks.full_params(task, ALGO, DEFAULTS, params or {}))
    return tasks.pipeline(task, ALGO, SGDClassifierEpochs(**p), prep)


def train(task, **params):
    return fit.fit_and_save(task, ALGO, build, DEFAULTS, params)


if __name__ == "__main__":
    from src import runs
    runs.cli(train, ALGO, DEFAULTS)
