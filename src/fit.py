"""Fit một mô hình trên tập train, ghi lại thông số đầu ra của lần fit và chỉ số trên train, rồi lưu thành run.
Mỗi lần train ghi log chi tiết (src/log_run/). Chạy qua dòng lệnh / train_ui thì mọi run của một lần chạy
được gom vào MỘT file models/logs/<bài>/train__<thuật toán>__<thời điểm>.log (mỗi run là một phần)."""
import time
import warnings

import numpy as np

from src import metrics, runs, tasks
from src.log_run import lan_train


def inner(model):
    est = model.named_steps["model"] if hasattr(model, "named_steps") else model
    return getattr(est, "estimator_", est)


def fit_info(model):
    """Thông số đầu ra của lần fit: số epoch, hội tụ, kích thước mô hình, số hệ số khác 0, độ sâu cây..."""
    est, info = inner(model), {}
    steps = getattr(model, "named_steps", {})
    for name in ("vec", "tfidf"):
        if name in steps:
            info["vocab_size"] = len(steps[name].vocabulary_)
    if hasattr(est, "n_features_in_"):
        info["n_features"] = int(est.n_features_in_)
    if hasattr(est, "history_"):
        h = est.history_
        info |= {"epochs_run": len(h["epoch"]), "epochs_max": int(est.epochs), "best_epoch": int(est.best_epoch_),
                 "converged": bool(est.converged_), "diverged": bool(est.diverged_),
                 "loss_train_first": h["loss_train"][0], "loss_train_last": h["loss_train"][-1],
                 "lr_last": h["lr"][-1]}
        if "loss_holdout" in h:
            info["loss_holdout_best"] = float(min(h["loss_holdout"]))
    if hasattr(est, "coef_"):
        coef = np.asarray(est.coef_, float)
        info |= {"n_coef": int(coef.size), "n_coef_nonzero": int(np.count_nonzero(coef)),
                 "coef_abs_max": float(np.abs(coef).max()) if coef.size else 0.0,
                 "coef_l2_norm": float(np.linalg.norm(coef))}
    if hasattr(est, "get_depth"):
        info |= {"depth": int(est.get_depth()), "n_leaves": int(est.get_n_leaves()),
                 "node_count": int(est.node_count_)}
    if hasattr(est, "trees_"):
        info["n_trees"] = len(est.trees_)
    if hasattr(est, "explained_variance_ratio_"):
        ratio = est.explained_variance_ratio_
        info |= {"n_components": int(est.n_components_), "explained_variance_ratio_total": float(ratio.sum()),
                 "explained_variance_ratio": [round(float(r), 4) for r in ratio]}
    if hasattr(est, "ratio_"):
        info["ratio"] = float(est.ratio_)
    return info


def _messages(caught):
    keep = [w for w in caught if not issubclass(w.category, (DeprecationWarning, FutureWarning))]
    return sorted({f"{w.category.__name__}: {str(w.message).splitlines()[0][:300]}" for w in keep})


def fit_and_save(task, algo, build, defaults, params, extra_fn=None):
    params = tasks.full_params(task, algo, defaults, params)
    run_id = runs.new_run_id(algo)
    with lan_train.mo(runs.log_path(task, run_id, "train"), task, algo, run_id) as log:
        lan_train.ghi_thong_tin(log, task, algo, run_id, runs.dependency(task), params, defaults)
        with log.block("Đọc tập train (các dòng có split = 'train' của bảng dữ liệu đã làm sạch)"):
            X, y = tasks.load(task, "train")
            log.line(f"X: {lan_train.describe_data(X)}")
            log.line(f"y: {lan_train.describe_labels(task, y)}")
        model = build(task, params)
        lan_train.ghi_mo_hinh(log, model)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            start = time.perf_counter()
            lan_train.fit_tung_buoc(log, model, X, y)           # = model.fit(X, y), có ghi kết quả từng bước
            seconds = time.perf_counter() - start
            with log.block("Chấm chỉ số trên chính tập train"):
                train_metrics = metrics.score(task, model, X, y)
        info = fit_info(model)
        history = getattr(inner(model), "history_", None)
        msgs = _messages(caught)
        if any(m.startswith("ConvergenceWarning") for m in msgs):
            info["converged"] = False
        extra = extra_fn(model, X) if extra_fn else None
        lan_train.ghi_ket_qua(log, task, algo, model, seconds, len(X), info, history, train_metrics, extra, msgs)
        log.section("8. LƯU KẾT QUẢ")
        run_id = runs.save(task, algo, model, params, seconds, len(X), extra, fit=info, train=train_metrics,
                           warnings=msgs, history=history, run_id=run_id,
                           logs={"train": str(log.path)})
        lan_train.ghi_noi_luu(log, runs.runs_dir(task), run_id)
    return run_id
