"""Huấn luyện Softmax Regression (softmax + cross-entropy nhiều lớp) bằng mini-batch SGD trên tập train
(M2 thời điểm hủy; đối chứng M6). Cùng siêu tham số với Logistic."""
from src import fit, tasks
from src import train_logistic as logistic
from src.sgd import SGDClassifierEpochs

ALGO = "softmax"
DEFAULTS, CHOICES, HELP = logistic.DEFAULTS, logistic.CHOICES, logistic.HELP


def build(task, params=None):
    prep, p = tasks.split_params(task, ALGO, tasks.full_params(task, ALGO, DEFAULTS, params or {}))
    return tasks.pipeline(task, ALGO, SGDClassifierEpochs(**p), prep)


def train(task, **params):
    return fit.fit_and_save(task, ALGO, build, DEFAULTS, params)


if __name__ == "__main__":
    from src import runs
    runs.cli(train, ALGO, DEFAULTS)
