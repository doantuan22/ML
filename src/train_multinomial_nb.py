"""Huấn luyện Multinomial Naive Bayes trên vector đếm của tập train (M6 cảm xúc 3 mức)."""
import time

from sklearn.naive_bayes import MultinomialNB

from src import runs, tasks

ALGO = "multinomial_nb"
DEFAULTS = {"alpha": 1.0, "fit_prior": True}
CHOICES = {"alpha": [0.1, 0.5, 1.0, 2.0], "fit_prior": [True, False]}


def build(task, alpha=1.0, fit_prior=True):
    return tasks.pipeline(task, ALGO, MultinomialNB(alpha=alpha, fit_prior=fit_prior))


def train(task, alpha=1.0, fit_prior=True):
    X, y = tasks.load(task, "train")
    start = time.perf_counter()
    model = build(task, alpha, fit_prior).fit(X, y)
    return runs.save(task, ALGO, model, {"alpha": alpha, "fit_prior": fit_prior}, time.perf_counter() - start,
                     len(y))


if __name__ == "__main__":
    runs.cli(train, ALGO, DEFAULTS)
