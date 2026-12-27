"""Khung nhật ký của một lần train (src/fit.py): thông tin, tham số, tiền xử lý từng bước, kết quả, nơi lưu.
describe_data, describe_labels dùng chung với nhật ký validation và test."""
import time

import numpy as np
import scipy.sparse as sp

from src import tasks
from src.log_run import nhat_ky


def mo(path, task, algo, run_id):
    """Mở nhật ký của một lần train (dùng với with)."""
    return nhat_ky.start(path, f"NHẬT KÝ TRAIN  |  bài {task} ({tasks.TASKS[task]['name']})  |  thuật toán {algo}  |  "
                               f"run {run_id}")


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


def fit_tung_buoc(log, model, X, y):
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


def ghi_thong_tin(log, task, algo, run_id, phu_thuoc, params, defaults):
    """Mục 1-2: thông tin lần chạy và tham số; mở đầu mục 3."""
    spec = tasks.TASKS[task]
    log.section("1. THÔNG TIN LẦN CHẠY")
    log.kv({"bài": f"{task} - {spec['name']}", "loại bài": spec["kind"], "nhãn": spec["label"],
            "chỉ số chính": spec["metric"] + (" (càng cao càng tốt)" if tasks.higher_is_better(task)
                                              else " (càng thấp càng tốt)"),
            "thuật toán": f"{algo} (src/train_{algo}.py)", "run_id": run_id, "phụ thuộc": phu_thuoc or "không"})
    log.section("2. THAM SỐ (* = khác mặc định)")
    prep_defaults = {k: v[0] for k, v in tasks.prep_params(task, algo).items()}
    all_defaults = prep_defaults | dict(defaults)
    log.kv({("[tiền xử lý] " if k in prep_defaults else "") + k + (" *" if all_defaults.get(k) != v else ""): v
            for k, v in params.items()})
    log.section("3. CÁC BƯỚC CHẠY")


def ghi_mo_hinh(log, model):
    log.step("Dựng mô hình: " + (" -> ".join(f"{n} ({type(s).__name__})" for n, s in model.steps)
                                 if hasattr(model, "steps") else type(model).__name__))


def ghi_ket_qua(log, task, algo, model, seconds, n_train, info, history, train_metrics, extra, msgs):
    """Mục 4-7: kết quả huấn luyện, chỉ số trên train, diễn giải mô hình, cảnh báo."""
    from src import interpret
    if extra:
        log.step("Tính thông tin bổ sung: " + ", ".join(extra))
    log.section("4. KẾT QUẢ HUẤN LUYỆN")
    log.kv({"thời gian fit": f"{seconds:.3f}s", "số mẫu train": n_train} | info)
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


def ghi_noi_luu(log, thu_muc, run_id):
    log.kv({"mô hình": thu_muc / f"{run_id}.pkl", "thông tin run": thu_muc / f"{run_id}.json"})
