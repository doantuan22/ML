"""Fit một mô hình trên tập train, ghi lại thông số đầu ra của lần fit và chỉ số trên train, rồi lưu thành run.
Mỗi lần train ghi log chi tiết (src/run_log.py). Chạy qua dòng lệnh / train_ui thì mọi run của một lần chạy
được gom vào MỘT file models/logs/<bài>/train__<thuật toán>__<thời điểm>.log (mỗi run là một phần)."""
import time
import warnings

import numpy as np
import scipy.sparse as sp

from src import metrics, run_log, runs, tasks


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


def describe_data(X):
    """Mô tả ngắn một ma trận / bảng đầu vào cho log."""
    if sp.issparse(X):
        return f"ma trận thưa {X.shape[0]:,} × {X.shape[1]:,}, {X.nnz:,} phần tử khác 0 " \
               f"(mật độ {X.nnz / max(1, X.shape[0] * X.shape[1]):.4%})"
    if hasattr(X, "columns"):
        return f"bảng {X.shape[0]:,} dòng × {X.shape[1]} cột: {', '.join(map(str, X.columns[:25]))}" + \
               (" ..." if X.shape[1] > 25 else "")
    if hasattr(X, "shape") and len(X.shape) == 2:
        return f"ma trận đặc {X.shape[0]:,} × {X.shape[1]:,}"
    return f"{len(X):,} văn bản (độ dài tb {np.mean([len(str(t)) for t in X]):.0f} ký tự)"


def describe_labels(task, y):
    if y is None:
        return "không có nhãn (học không giám sát)"
    if tasks.TASKS[task]["kind"] == "regression":
        y = np.asarray(y, dtype=float)
        return f"hồi quy: min={y.min():.4g}, max={y.max():.4g}, tb={y.mean():.4g}, độ lệch chuẩn={y.std():.4g}"
    values, counts = np.unique(np.asarray(y), return_counts=True)
    return ", ".join(f"{v}: {c:,} ({c / counts.sum():.2%})" for v, c in zip(values, counts))


def _feature_names(step, previous):
    try:
        return list(step.get_feature_names_out())
    except Exception:
        return previous


def fit_logged(model, X, y, log):
    """Fit Pipeline từng bước để ghi log kết quả mỗi bước tiền xử lý; bước cuối (mô hình) tự ghi các bước bên trong."""
    if not hasattr(model, "steps"):
        log.feature_names = list(X.columns) if hasattr(X, "columns") else None
        with log.block(f"Huấn luyện mô hình {type(model).__name__} trên {describe_data(X)}"):
            model.fit(X, y)
        return
    Xt = X
    names = list(X.columns) if hasattr(X, "columns") else None
    for name, step in model.steps[:-1]:
        is_model = name == "model"
        title = (f"Huấn luyện mô hình {type(step).__name__} (bước '{name}' của Pipeline)" if is_model else
                 f"Tiền xử lý '{name}': {type(step).__name__} - fit trên train rồi biến đổi")
        log.feature_names = names
        with log.block(title):
            log.line(f"đầu vào: {describe_data(Xt)}")
            t = time.perf_counter()
            Xt = step.fit_transform(Xt, y)
            log.line(f"đầu ra : {describe_data(Xt)}  ({time.perf_counter() - t:.3f}s)")
            if hasattr(step, "vocabulary_"):
                log.line(f"từ điển: {len(step.vocabulary_):,} từ/cụm từ")
            names = _feature_names(step, names) if not is_model else None
            if names is not None and not is_model:
                log.line(f"tên đặc trưng ({len(names)}): {', '.join(map(str, names[:30]))}"
                         + (" ..." if len(names) > 30 else ""))
    name, last = model.steps[-1]
    log.feature_names = names
    title = (f"Huấn luyện mô hình {type(last).__name__}" if name == "model" else
             f"Bước cuối '{name}': {type(last).__name__}")
    with log.block(title + f" trên {describe_data(Xt)}"):
        last.fit(Xt, y)


def fit_and_save(task, algo, build, defaults, params, extra_fn=None):
    from src import interpret
    params = tasks.full_params(task, algo, defaults, params)
    run_id = runs.new_run_id(algo)
    log_path = runs.log_path(task, run_id, "train")
    spec = tasks.TASKS[task]
    with run_log.start(log_path, f"NHẬT KÝ TRAIN  |  bài {task} ({spec['name']})  |  thuật toán {algo}  |  "
                                 f"run {run_id}") as log:
        log.section("1. THÔNG TIN LẦN CHẠY")
        log.kv({"bài": f"{task} - {spec['name']}", "loại bài": spec["kind"], "nhãn": spec["label"],
                "chỉ số chính": spec["metric"] + (" (càng cao càng tốt)" if tasks.higher_is_better(task)
                                                  else " (càng thấp càng tốt)"),
                "thuật toán": f"{algo} (src/train_{algo}.py)", "run_id": run_id,
                "phụ thuộc": runs.dependency(task) or "không"})
        log.section("2. THAM SỐ (* = khác mặc định)")
        prep_defaults = {k: v[0] for k, v in tasks.prep_params(task, algo).items()}
        all_defaults = prep_defaults | dict(defaults)
        log.kv({("[tiền xử lý] " if k in prep_defaults else "") + k + (" *" if all_defaults.get(k) != v else ""): v
                for k, v in params.items()})

        log.section("3. CÁC BƯỚC CHẠY")
        with log.block("Đọc tập train (các dòng có split = 'train' của bảng dữ liệu đã làm sạch)"):
            X, y = tasks.load(task, "train")
            log.line(f"X: {describe_data(X)}")
            log.line(f"y: {describe_labels(task, y)}")
        model = build(task, params)
        log.step("Dựng mô hình: " + (" -> ".join(f"{n} ({type(s).__name__})" for n, s in model.steps)
                                     if hasattr(model, "steps") else type(model).__name__))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            start = time.perf_counter()
            fit_logged(model, X, y, log)
            seconds = time.perf_counter() - start
            with log.block("Chấm chỉ số trên chính tập train"):
                train_metrics = metrics.score(task, model, X, y)
        info = fit_info(model)
        history = getattr(inner(model), "history_", None)
        msgs = _messages(caught)
        if any(m.startswith("ConvergenceWarning") for m in msgs):
            info["converged"] = False
        extra = extra_fn(model, X) if extra_fn else None
        if extra:
            log.step("Tính thông tin bổ sung: " + ", ".join(extra))

        log.section("4. KẾT QUẢ HUẤN LUYỆN")
        log.kv({"thời gian fit": f"{seconds:.3f}s", "số mẫu train": len(X)} | info)
        if history:
            log.line("")
            log.line("Bảng loss theo epoch:")
            cols = ["epoch", "lr", "loss_train", "objective"] + (["loss_holdout"] if "loss_holdout" in history else [])
            rows = [[history[c][i] if i < len(history[c]) else "" for c in cols] for i in range(len(history["epoch"]))]
            log.table(rows, cols, digits=6)
        log.section("5. CHỈ SỐ TRÊN TẬP TRAIN")
        log.metrics(train_metrics)
        log.section("6. DIỄN GIẢI MÔ HÌNH")
        try:
            log.line(interpret.describe(task, algo, model) or "(không có diễn giải cho thuật toán này)")
        except Exception as e:
            log.line(f"không diễn giải được: {e}")
        if extra and "leaf_actions" in extra:
            log.line("")
            log.line("Bảng lá -> hành động (tính trên train):")
            la = extra["leaf_actions"]
            cols = list(next(iter(la.values())))
            log.table([[str(k)] + [v[c] for c in cols] for k, v in la.items()], ["lá"] + cols, digits=4)
        log.section("7. CẢNH BÁO")
        log.line("\n".join(msgs) if msgs else "không có")
        log.section("8. LƯU KẾT QUẢ")
        run_id = runs.save(task, algo, model, params, seconds, len(X), extra, fit=info, train=train_metrics,
                           warnings=msgs, history=history, run_id=run_id,
                           logs={"train": str(log.path)})
        log.kv({"mô hình": runs.runs_dir(task) / f"{run_id}.pkl", "thông tin run": runs.runs_dir(task) / f"{run_id}.json"})
    return run_id
