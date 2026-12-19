"""Huấn luyện Decision Tree trên tập train (M3 cây luật, M9 luật chủ đề; đối chứng M1, M2).
Với M3, lưu kèm bảng lá -> hành động tính trên train."""
from sklearn.tree import DecisionTreeClassifier

from src import fit, tasks
from src.actions import leaf_table

ALGO = "decision_tree"
DEFAULTS = {"criterion": "gini", "splitter": "best", "max_depth": 5, "min_samples_split": 2, "min_samples_leaf": 50,
            "min_weight_fraction_leaf": 0.0, "max_features": None, "max_leaf_nodes": None,
            "min_impurity_decrease": 0.0, "ccp_alpha": 0.0, "class_weight": None, "random_state": 42}
CHOICES = {"criterion": ["gini", "entropy", "log_loss"], "splitter": ["best", "random"],
           "max_depth": [2, 3, 4, 5, 6, 8, 10, 15, None], "min_samples_split": [2, 10, 50, 100, 400],
           "min_samples_leaf": [1, 20, 50, 100, 200, 500], "min_weight_fraction_leaf": [0.0, 0.01, 0.05],
           "max_features": [None, "sqrt", "log2", 0.5], "max_leaf_nodes": [None, 8, 16, 32, 64],
           "min_impurity_decrease": [0.0, 0.0001, 0.001, 0.01], "ccp_alpha": [0.0, 0.0001, 0.001, 0.01],
           "class_weight": [None, "balanced"]}
HELP = {"criterion": "độ đo độ lẫn để chọn điểm chia: gini hoặc entropy (log_loss giống entropy)",
        "splitter": "best: thử mọi điểm chia; random: chọn ngẫu nhiên (nhanh, đa dạng hơn)",
        "max_depth": "độ sâu tối đa; sâu hơn = khớp train hơn, dễ overfit; None = không giới hạn",
        "min_samples_split": "nút cần ít nhất bấy nhiêu mẫu mới được chia tiếp",
        "min_samples_leaf": "mỗi lá phải có ít nhất bấy nhiêu mẫu (lớn = luật ổn định hơn)",
        "min_weight_fraction_leaf": "tỷ lệ tổng trọng số tối thiểu ở mỗi lá",
        "max_features": "số đặc trưng xét ở mỗi lần chia (None = tất cả; số thực = tỷ lệ)",
        "max_leaf_nodes": "số lá tối đa (None = không giới hạn)",
        "min_impurity_decrease": "chỉ chia khi độ lẫn giảm ít nhất bấy nhiêu",
        "ccp_alpha": "cắt tỉa sau khi dựng cây (cost-complexity); lớn = cây nhỏ hơn",
        "class_weight": "balanced: tăng trọng số lớp ít",
        "random_state": "hạt giống ngẫu nhiên (giữ nguyên để chạy lại ra cùng cây)"}


def build(task, params=None):
    prep, p = tasks.split_params(task, ALGO, tasks.full_params(task, ALGO, DEFAULTS, params or {}))
    return tasks.pipeline(task, ALGO, DecisionTreeClassifier(**p), prep)


def m3_leaf_actions(model, X):
    return {"leaf_actions": leaf_table(model, X, tasks.rows("M3", "train")).to_dict(orient="index")}


def train(task, **params):
    return fit.fit_and_save(task, ALGO, build, DEFAULTS, params, m3_leaf_actions if task == "M3" else None)


if __name__ == "__main__":
    from src import runs
    runs.cli(train, ALGO, DEFAULTS)
