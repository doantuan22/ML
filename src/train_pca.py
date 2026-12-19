"""Huấn luyện PCA (không giám sát) trên TF-IDF của review 1-2 sao trong tập train (M8 chủ đề phàn nàn)."""
import time

from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline

from src import runs, tasks
from src.config import N_THEMES, THEME_NAMES, THEME_SIGN
from src.features import ColumnSigner, theme_vectorizer

ALGO = "pca"
DEFAULTS = {"n_components": N_THEMES}
CHOICES = {"n_components": [6, 7, 8, 9, 10, 12, 15]}


def theme_names(n):
    return [THEME_NAMES.get(i, f"PC{i + 1}") for i in range(n)]


def build(task, n_components=N_THEMES):
    return Pipeline(theme_vectorizer() + [("model", PCA(n_components=n_components, random_state=42)),
                                          ("sign", ColumnSigner(THEME_SIGN))])


def train(task, n_components=N_THEMES):
    X, _ = tasks.load(task, "train")
    start = time.perf_counter()
    model = build(task, n_components).fit(X)
    return runs.save(task, ALGO, model, {"n_components": n_components}, time.perf_counter() - start, len(X))


if __name__ == "__main__":
    runs.cli(train, ALGO, DEFAULTS)
