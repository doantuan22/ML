"""Chốt run đã chọn làm mô hình cuối của một bài (models/final/<bài>__<tên>.pkl).
Với mô hình chính: hiệu chỉnh xác suất xac_suat_huy, ngưỡng rủi ro xac_suat_huy, ngưỡng khẩn review_khan đều chọn trên validation.
Chạy: python -m src.finalize --task xac_suat_huy --run <run_id> [--name logistic]   hoặc   python -m src.finalize --best [--task xac_suat_huy]"""
import argparse

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator

from src import runs, tasks
from src.config import (CAPACITY_QUANTILE, HIGH_RISK_PRECISION, LOW_RISK_CANCEL_RATE, MAIN_ALGO, URGENT_RECALL,
                        USE_CHANGEABLE)


def threshold_for_precision(y, p, target):
    order = np.argsort(-p)
    prec = np.cumsum(np.asarray(y)[order]) / np.arange(1, len(y) + 1)
    ok = np.flatnonzero(prec >= target)
    return float(p[order][ok.max()]) if len(ok) else None


def threshold_low_rate(y, p, max_rate):
    order = np.argsort(p)
    rate = np.cumsum(np.asarray(y)[order]) / np.arange(1, len(y) + 1)
    ok = np.flatnonzero(rate <= max_rate)
    return float(p[order][ok.max()]) if len(ok) else None


def threshold_for_recall(y, p, target):
    pos = np.sort(p[np.asarray(y) == 1])[::-1]
    k = int(np.ceil(target * len(pos)))
    return float(pos[k - 1]) if k > 0 else 1.0


def finalize(task, run_id, name=None):
    meta, model = runs.load_meta(task, run_id), runs.load_model(task, run_id)
    name = name or meta["algo"]
    info = {"source_run": run_id, "algo": meta["algo"], "params": meta["params"], "val": meta.get("val")}
    is_main = name == MAIN_ALGO[task]

    if task == "xac_suat_huy" and is_main:
        X, y = tasks.load(task, "val")
        if meta["params"].get("class_weight") == "balanced":
            model = CalibratedClassifierCV(FrozenEstimator(model), method="sigmoid").fit(X, y)
            info["calibrated"] = True
        p = model.predict_proba(X)[:, 1]
        info["risk_thresholds"] = {"low": threshold_low_rate(y, p, LOW_RISK_CANCEL_RATE),
                                   "high": threshold_for_precision(y, p, HIGH_RISK_PRECISION)}
    if task == "review_khan" and meta["algo"] != "dummy":
        X, y = tasks.load(task, "val")
        info["threshold"] = threshold_for_recall(y, model.predict_proba(X)[:, 1], URGENT_RECALL)
    if task == "luat_rui_ro_huy":
        info["leaf_actions"] = meta["extra"]["leaf_actions"]
    if task.startswith("du_bao_phong"):
        train = tasks.rows(task, "train")
        info["capacity"] = train.groupby("hotel").occupied_rooms.quantile(CAPACITY_QUANTILE).to_dict()
        info["mae"] = (meta.get("val") or {}).get("mae")
        info["mae_source"] = "val"

    runs.save_final(task, name, model, info)
    if task == "xac_suat_huy" and is_main:
        tasks.clear_nightly_cache()
    return name


def best_runs(task):
    """Run có điểm validation tốt nhất cho mỗi thuật toán (xac_suat_huy/thoi_diem_huy: tách riêng bản có/không có cột có thể đổi)."""
    metric, best = tasks.TASKS[task]["metric"], {}
    sign = 1 if tasks.higher_is_better(task) else -1
    for m in runs.list_runs(task):
        if "val" not in m:
            continue
        name = m["algo"]
        if m["params"].get("changeable", USE_CHANGEABLE) != USE_CHANGEABLE:
            name += "_alt"
        if name not in best or sign * m["val"][metric] > sign * best[name]["val"][metric]:
            best[name] = m
    return {n: m["run_id"] for n, m in best.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=list(tasks.TASKS))
    p.add_argument("--run")
    p.add_argument("--name")
    p.add_argument("--best", action="store_true", help="chốt run tốt nhất của mỗi thuật toán")
    args = p.parse_args()
    if args.best:
        for task in [args.task] if args.task else tasks.TASKS:
            for name, run_id in best_runs(task).items():
                print(f"{task}: chốt {finalize(task, run_id, name)} <- {run_id}")
    else:
        if not (args.task and args.run):
            p.error("cần --task và --run, hoặc --best")
        print(f"{args.task}: chốt {finalize(args.task, args.run, args.name)} <- {args.run}")


if __name__ == "__main__":
    main()
