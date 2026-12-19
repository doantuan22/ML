"""Huấn luyện Decision Tree trên tập train (M3 cây luật, M9 luật chủ đề; đối chứng M1, M2).
Với M3, lưu kèm bảng lá -> hành động tính trên train."""
import time

from sklearn.tree import DecisionTreeClassifier

from src import runs, tasks
from src.actions import leaf_table

ALGO = "decision_tree"
DEFAULTS = {"criterion": "gini", "max_depth": 5, "min_samples_leaf": 50, "class_weight": None, "changeable": False}
CHOICES = {"criterion": ["gini", "entropy"], "max_depth": [3, 4, 5, 6, 8, 10, None],
           "min_samples_leaf": [1, 20, 50, 100, 200], "class_weight": [None, "balanced"]}


def build(task, criterion="gini", max_depth=5, min_samples_leaf=50, class_weight=None, changeable=False):
    tree = DecisionTreeClassifier(criterion=criterion, max_depth=max_depth, min_samples_leaf=min_samples_leaf,
                                  class_weight=class_weight, random_state=42)
    return tasks.pipeline(task, ALGO, tree, changeable)


def train(task, criterion="gini", max_depth=5, min_samples_leaf=50, class_weight=None, changeable=False):
    params = {"criterion": criterion, "max_depth": max_depth, "min_samples_leaf": min_samples_leaf,
              "class_weight": class_weight, "changeable": changeable}
    X, y = tasks.load(task, "train")
    start = time.perf_counter()
    model = build(task, **params).fit(X, y)
    seconds = time.perf_counter() - start
    extra = {}
    if task == "M3":
        extra["leaf_actions"] = leaf_table(model, X, tasks.rows(task, "train")).to_dict(orient="index")
    return runs.save(task, ALGO, model, params, seconds, len(y), extra)


if __name__ == "__main__":
    runs.cli(train, ALGO, DEFAULTS)
