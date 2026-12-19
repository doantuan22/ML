"""Fit một mô hình trên tập train, ghi lại thông số đầu ra của lần fit và chỉ số trên train, rồi lưu thành run."""
import time
import warnings

import numpy as np

from src import metrics, runs, tasks


def inner(model):
    est = model.named_steps["model"] if hasattr(model, "named_steps") else model
    return getattr(est, "estimator_", est)


def fit_info(model):
    """Thông số đầu ra của lần fit: số vòng lặp, hội tụ, kích thước mô hình, số hệ số khác 0..."""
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
    n_iter = None if hasattr(est, "history_") else getattr(est, "n_iter_", None)
    if n_iter is not None:
        info["n_iter"] = int(np.max(n_iter))
        if getattr(est, "max_iter", None):
            info["max_iter"] = int(est.max_iter)
            info["converged"] = bool(info["n_iter"] < est.max_iter)
    if hasattr(est, "dual_gap_"):
        info["dual_gap"] = float(np.max(est.dual_gap_))
    if hasattr(est, "coef_"):
        coef = np.asarray(est.coef_, float)
        info |= {"n_coef": int(coef.size), "n_coef_nonzero": int(np.count_nonzero(coef)),
                 "coef_abs_max": float(np.abs(coef).max()) if coef.size else 0.0,
                 "coef_l2_norm": float(np.linalg.norm(coef))}
    if hasattr(est, "get_depth"):
        info |= {"depth": int(est.get_depth()), "n_leaves": int(est.get_n_leaves()),
                 "node_count": int(est.tree_.node_count)}
    if hasattr(est, "class_count_"):
        info["class_count"] = {str(c): int(n) for c, n in zip(est.classes_, est.class_count_)}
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
    X, y = tasks.load(task, "train")
    model = build(task, params)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        start = time.perf_counter()
        model.fit(X, y)
        seconds = time.perf_counter() - start
        train_metrics = metrics.score(task, model, X, y)
    info = fit_info(model)
    history = getattr(inner(model), "history_", None)
    msgs = _messages(caught)
    if any(m.startswith("ConvergenceWarning") for m in msgs):
        info["converged"] = False
    extra = extra_fn(model, X) if extra_fn else None
    return runs.save(task, algo, model, params, seconds, len(X), extra, fit=info, train=train_metrics,
                     warnings=msgs, history=history)
