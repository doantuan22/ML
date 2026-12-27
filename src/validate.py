"""Chạy các run đã train trên tập validation, ghi điểm vào run và tổng hợp vào docs/validation_summary.md.
Chạy: python -m src.validate [--task xac_suat_huy] [--run <run_id>] [--redo]"""
import argparse
from datetime import datetime

import pandas as pd

import numpy as np

from src import config, metrics, log_run, runs, tasks


def log_predictions(log, task, model, X, y, n=15):
    """Ghi n mẫu đầu: nhãn thật, dự đoán, xác suất (để minh họa trong báo cáo)."""
    kind = tasks.TASKS[task]["kind"]
    Xs = X.iloc[:n] if hasattr(X, "iloc") else X[:n]
    if kind == "pca":
        Z = model.transform(Xs)
        log.table([[i] + list(np.round(z, 4)) for i, z in enumerate(Z)], ["mẫu"] + [f"PC{j + 1}" for j in range(Z.shape[1])])
        return
    if kind == "regression":
        pred = model.predict(Xs)
        log.table([[i, float(t), float(p), float(p - t)] for i, (t, p) in enumerate(zip(y[:n], pred))],
                  ["mẫu", "thật", "dự đoán", "sai số"])
        return
    proba = model.predict_proba(Xs)
    classes = list(model.classes_)
    pred = np.asarray(classes)[proba.argmax(axis=1)]
    log.table([[i, str(t), str(p), "đúng" if t == p else "SAI"] + [float(x) for x in pr]
               for i, (t, p, pr) in enumerate(zip(y[:n], pred, proba))],
              ["mẫu", "thật", "dự đoán (ngưỡng 0,5 / lớn nhất)", "kết quả"] + [f"P({c})" for c in classes], digits=4)


def validate(task, run_id):
    meta = runs.load_meta(task, run_id)
    path = runs.log_path(task, run_id, "validation")
    spec = tasks.TASKS[task]
    with log_run.start(path, f"NHẬT KÝ VALIDATION  |  bài {task} ({spec['name']})  |  run {run_id}") as log:
        log.section("1. THÔNG TIN")
        log.kv({"bài": f"{task} - {spec['name']}", "thuật toán": meta["algo"], "run_id": run_id,
                "train lúc": meta["created"], "log train": (meta.get("logs") or {}).get("train", "không có"),
                "chỉ số chính": spec["metric"]})
        log.line("Tham số của run:")
        log.kv(meta["params"])
        log.section("2. CÁC BƯỚC CHẠY")
        with log.block("Đọc tập validation (các dòng có split = 'val'; không dùng khi train)"):
            X, y = tasks.load(task, "val")
            from src.log_run.lan_train import describe_data, describe_labels
            log.line(f"X: {describe_data(X)}")
            log.line(f"y: {describe_labels(task, y)}")
        with log.block("Nạp mô hình đã train"):
            model = runs.load_model(task, run_id)
            log.line(f"{runs.runs_dir(task) / (run_id + '.pkl')}: " + (" -> ".join(
                f"{n} ({type(st).__name__})" for n, st in model.steps) if hasattr(model, "steps") else type(model).__name__))
        if hasattr(model, "steps"):
            with log.block("Biến đổi validation qua các bước tiền xử lý đã fit trên train (không fit lại)"):
                Xt = X
                for name, st in model.steps[:-1]:
                    Xt = st.transform(Xt)
                    log.line(f"sau '{name}': {describe_data(Xt)}")
        with log.block("Dự đoán 15 mẫu đầu của tập validation"):
            log_predictions(log, task, model, X, y)
        with log.block("Tính chỉ số trên toàn bộ tập validation"):
            m = metrics.score(task, model, X, y)
        log.section("3. CHỈ SỐ TRÊN TẬP VALIDATION")
        log.metrics(m)
        log.section("4. SO SÁNH TRAIN - VALIDATION")
        train = meta.get("train") or {}
        keys = [k for k, v in m.items() if isinstance(v, (int, float)) and not isinstance(v, bool) and k in train
                and k not in ("n", "threshold")]
        log.table([[k + (" ★" if k == spec["metric"] else ""), train[k], m[k], train[k] - m[k]] for k in keys],
                  ["chỉ số", "train", "validation", "chênh (train - val)"], digits=5)
        if spec["metric"] in train:
            t, v = train[spec["metric"]], m[spec["metric"]]
            gap = (t - v) if tasks.higher_is_better(task) else ((v - t) / v if v else 0.0)
            limit = 0.05 if tasks.higher_is_better(task) else 0.2
            log.line(f"Nhận xét: chênh lệch chỉ số chính = {gap:.4f} "
                     + ("> ngưỡng " + str(limit) + " -> có dấu hiệu OVERFIT" if gap > limit
                        else "<= ngưỡng " + str(limit) + " -> không thấy dấu hiệu overfit"))
        runs.update_meta(task, run_id, val=m, validated=f"{datetime.now():%Y-%m-%d %H:%M:%S}",
                         logs={**(meta.get("logs") or {}), "validation": str(log.path)})
        log.step(f"Ghi điểm validation vào {runs.runs_dir(task) / (run_id + '.json')}")
    return m


def leaderboard(task):
    rows = []
    for m in runs.list_runs(task):
        if "val" not in m:
            continue
        rows.append({"run_id": m["run_id"], "algo": m["algo"],
                     "params": ", ".join(f"{k}={v}" for k, v in m["params"].items()),
                     **{k: v for k, v in m["val"].items() if isinstance(v, (int, float)) and k not in ("n", "threshold")}})
    if not rows:
        return pd.DataFrame()
    metric = tasks.TASKS[task]["metric"]
    return pd.DataFrame(rows).sort_values(metric, ascending=not tasks.higher_is_better(task)).reset_index(drop=True)


def write_summary():
    from src.report_utils import md_table
    parts = ["# Kết quả trên tập validation (sinh tự động, không sửa tay)",
             "Mỗi dòng là một run (một lần train với một bộ tham số). Xếp theo chỉ số chính của bài."]
    for task, spec in tasks.TASKS.items():
        lb = leaderboard(task)
        if lb.empty:
            continue
        parts += [f"\n## {task}. {spec['name']} (chỉ số chính: {spec['metric']})",
                  md_table(lb.drop(columns="run_id").set_index("algo"), "{:.4f}")]
    path = (config.MODEL_DIR if tasks.is_smoke() else config.DOCS_DIR) / "validation_summary.md"
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")
    return path


def validate_many(task, run_ids, on_done=None):
    """Chấm validation nhiều run; tất cả ghi vào MỘT file log: models/logs/<bài>/validation__<thời điểm>.log."""
    if not run_ids:
        return
    path = log_run.log_dir(task) / f"validation__{log_run.stamp()}.log"
    with log_run.session(path, f"NHẬT KÝ VALIDATION  |  bài {task}  |  {len(run_ids)} run"):
        for r in run_ids:
            v = validate(task, r)
            if on_done:
                on_done(r, v)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=list(tasks.TASKS))
    p.add_argument("--run")
    p.add_argument("--redo", action="store_true", help="chấm lại cả các run đã có điểm validation")
    args = p.parse_args()
    for task in [args.task] if args.task else tasks.TASKS:
        todo = [m["run_id"] for m in runs.list_runs(task)
                if not ((args.run and m["run_id"] != args.run) or ("val" in m and not args.redo and not args.run))]
        validate_many(task, todo,
                      lambda r, v: print(f"{task} {r}: {tasks.TASKS[task]['metric']} = {v[tasks.TASKS[task]['metric']]:.4f}"))
    print(f"Đã ghi {write_summary()}")


if __name__ == "__main__":
    main()
