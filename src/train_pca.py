"""Huấn luyện PCA (không giám sát) trên TF-IDF của review 1-2 sao trong tập train (M8 chủ đề phàn nàn).
PCA giải bằng phân rã SVD, không lặp theo epoch."""
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline

from src import fit, tasks
from src.config import N_THEMES, THEME_NAMES, THEME_SIGN
from src.features import ColumnSigner

ALGO = "pca"
DEFAULTS = {"n_components": N_THEMES, "whiten": False, "svd_solver": "auto", "random_state": 42}
CHOICES = {"n_components": [6, 7, 8, 9, 10, 12, 15],
           "svd_solver": ["auto", "full", "covariance_eigh", "arpack", "randomized"]}
HELP = {"n_components": "số chủ đề (thành phần chính) giữ lại",
        "whiten": "chuẩn hóa điểm mỗi thành phần về phương sai 1",
        "svd_solver": "cách phân rã: full chính xác; randomized nhanh, xấp xỉ",
        "random_state": "hạt giống cho solver ngẫu nhiên"}


def theme_names(n):
    return [THEME_NAMES.get(i, f"PC{i + 1}") for i in range(n)]


def build(task, params=None):
    prep, p = tasks.split_params(task, ALGO, tasks.full_params(task, ALGO, DEFAULTS, params or {}))
    return Pipeline(tasks.prep_steps(task, ALGO, prep) + [("model", PCA(**p)), ("sign", ColumnSigner(THEME_SIGN))])


def train(task, **params):
    return fit.fit_and_save(task, ALGO, build, DEFAULTS, params)


if __name__ == "__main__":
    from src import runs
    runs.cli(train, ALGO, DEFAULTS)
