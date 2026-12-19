"""Huấn luyện Multinomial Naive Bayes trên số lần xuất hiện từ của tập train (M6 cảm xúc 3 mức).
Naive Bayes đếm tần suất trong một lần duyệt dữ liệu, không lặp nên không có epoch."""
from sklearn.naive_bayes import MultinomialNB

from src import fit, tasks

ALGO = "multinomial_nb"
DEFAULTS = {"alpha": 1.0, "fit_prior": True, "force_alpha": True}
CHOICES = {"alpha": [0.01, 0.1, 0.5, 1.0, 2.0], "fit_prior": [True, False]}
HELP = {"alpha": "làm trơn Laplace: cộng alpha vào mỗi lần đếm để từ chưa gặp không có xác suất 0",
        "fit_prior": "True: học tỷ lệ lớp từ train; False: coi các lớp đều nhau (giúp lớp ít như Trung_lap)",
        "force_alpha": "giữ đúng alpha kể cả khi rất nhỏ"}


def build(task, params=None):
    prep, p = tasks.split_params(task, ALGO, tasks.full_params(task, ALGO, DEFAULTS, params or {}))
    return tasks.pipeline(task, ALGO, MultinomialNB(**p), prep)


def train(task, **params):
    return fit.fit_and_save(task, ALGO, build, DEFAULTS, params)


if __name__ == "__main__":
    from src import runs
    runs.cli(train, ALGO, DEFAULTS)
