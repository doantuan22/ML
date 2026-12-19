"""Huấn luyện Bernoulli Naive Bayes trên vector có/không có từ của tập train (M5 cờ cần phản hồi gấp).
Naive Bayes đếm tần suất trong một lần duyệt dữ liệu, không lặp nên không có epoch."""
from sklearn.naive_bayes import BernoulliNB

from src import fit, tasks

ALGO = "bernoulli_nb"
DEFAULTS = {"alpha": 1.0, "fit_prior": True, "binarize": 0.0, "force_alpha": True}
CHOICES = {"alpha": [0.01, 0.1, 0.5, 1.0, 2.0], "fit_prior": [True, False]}
HELP = {"alpha": "làm trơn Laplace: cộng alpha vào mỗi lần đếm để từ chưa gặp không có xác suất 0",
        "fit_prior": "True: học tỷ lệ lớp từ train; False: coi các lớp đều nhau",
        "binarize": "ngưỡng đổi giá trị thành 0/1 (đầu vào đã là 0/1 nên để 0)",
        "force_alpha": "giữ đúng alpha kể cả khi rất nhỏ"}


def build(task, params=None):
    prep, p = tasks.split_params(task, ALGO, tasks.full_params(task, ALGO, DEFAULTS, params or {}))
    return tasks.pipeline(task, ALGO, BernoulliNB(**p), prep)


def train(task, **params):
    return fit.fit_and_save(task, ALGO, build, DEFAULTS, params)


if __name__ == "__main__":
    from src import runs
    runs.cli(train, ALGO, DEFAULTS)
