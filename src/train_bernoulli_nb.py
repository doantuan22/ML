"""Huấn luyện Bernoulli Naive Bayes trên vector 0/1 của tập train (M5 cờ cần phản hồi gấp)."""
import time

from sklearn.naive_bayes import BernoulliNB

from src import runs, tasks

ALGO = "bernoulli_nb"
DEFAULTS = {"alpha": 1.0}
CHOICES = {"alpha": [0.1, 0.5, 1.0, 2.0]}


def build(task, alpha=1.0):
    return tasks.pipeline(task, ALGO, BernoulliNB(alpha=alpha))


def train(task, alpha=1.0):
    X, y = tasks.load(task, "train")
    start = time.perf_counter()
    model = build(task, alpha).fit(X, y)
    return runs.save(task, ALGO, model, {"alpha": alpha}, time.perf_counter() - start, len(y))


if __name__ == "__main__":
    runs.cli(train, ALGO, DEFAULTS)
