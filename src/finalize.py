"""Chốt run đã chọn làm mô hình cuối của một bài (models/final/<bài>__<tên>.pkl).
Với mô hình chính: hiệu chỉnh xác suất xac_suat_huy và thoi_diem_huy, ngưỡng rủi ro xac_suat_huy, ngưỡng khẩn review_khan,
biên an toàn du_bao_phong đều chọn trên validation.
Chạy: python -m src.finalize --task xac_suat_huy --run <run_id> [--name logistic]   hoặc   python -m src.finalize --best [--task xac_suat_huy]"""
import argparse

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator

from src import log_run, metrics, runs, tasks
from src.actions import apply_rules
from src.calibrate import CalibratedKeepLabel
from src.config import (CAPACITY_QUANTILE, HIGH_RISK_PRECISION, LOW_RISK_CANCEL_RATE, MAIN_ALGO, MARGIN_QUANTILE,
                        TIMING_CLASSES, URGENT_RECALL, USE_CHANGEABLE)


def _group_end(p_sorted):
    """True ở phần tử cuối của mỗi nhóm xác suất bằng nhau. Cây cho mọi mẫu cùng lá một xác suất, nên ngưỡng chỉ được
    đặt ở cuối nhóm; đặt giữa nhóm thì cả nhóm vẫn lọt vào và mục tiêu không còn đúng."""
    return np.r_[p_sorted[1:] != p_sorted[:-1], True]


def threshold_for_precision(y, p, target):
    order = np.argsort(-p)
    prec = np.cumsum(np.asarray(y)[order]) / np.arange(1, len(y) + 1)
    ok = np.flatnonzero((prec >= target) & _group_end(p[order]))
    return float(p[order][ok.max()]) if len(ok) else None


def threshold_low_rate(y, p, max_rate):
    order = np.argsort(p)
    rate = np.cumsum(np.asarray(y)[order]) / np.arange(1, len(y) + 1)
    ok = np.flatnonzero((rate <= max_rate) & _group_end(p[order]))
    return float(p[order][ok.max()]) if len(ok) else None


def threshold_for_recall(y, p, target):
    pos = np.sort(p[np.asarray(y) == 1])[::-1]
    k = int(np.ceil(target * len(pos)))
    return float(pos[k - 1]) if k > 0 else 1.0


def under_forecast_margin(y, pred, q=MARGIN_QUANTILE):
    """Số phòng đủ che q số đêm đoán thiếu (thực tế > dự báo): phân vị q của phần thiếu, chỉ tính trên các đêm đó."""
    short = np.asarray(y, float) - np.asarray(pred, float)
    short = short[short > 0]
    return float(np.quantile(short, q)) if len(short) else 0.0


def finalize(task, run_id, name=None):
    meta, model = runs.load_meta(task, run_id), runs.load_model(task, run_id)
    name = name or meta["algo"]
    info = {"source_run": run_id, "algo": meta["algo"], "params": meta["params"], "val": meta.get("val")}
    is_main = name == MAIN_ALGO[task]
    path = log_run.log_dir(task) / f"finalize__{name}__{log_run.stamp()}.log"
    with log_run.start(path, f"NHẬT KÝ CHỐT MÔ HÌNH  |  bài {task}  |  tên {name}  |  run nguồn {run_id}") as log:
        log.section("1. THÔNG TIN")
        log.kv({"bài": f"{task} - {tasks.TASKS[task]['name']}", "tên khi chốt": name,
                "vai trò": "mô hình CHÍNH (ứng dụng và test dùng)" if is_main else "mô hình đối chứng",
                "run nguồn": run_id, "thuật toán": meta["algo"], "log train": (meta.get("logs") or {}).get("train"),
                "log validation": (meta.get("logs") or {}).get("validation")})
        log.line("Tham số:")
        log.kv(meta["params"])
        log.metrics(meta.get("val") or {}, "Chỉ số validation của run nguồn:")
        log.section("2. CÁC BƯỚC CHẠY")

        if task == "xac_suat_huy" and is_main:
            with log.block("Đọc tập validation để hiệu chỉnh xác suất và chọn ngưỡng rủi ro"):
                X, y = tasks.load(task, "val")
                log.line(f"{len(y):,} đơn, tỷ lệ hủy = {np.mean(y):.4f}")
            if meta["params"].get("class_weight") == "balanced":
                with log.block("Hiệu chỉnh xác suất (sigmoid / Platt) vì class_weight = balanced làm lệch xác suất"):
                    p_raw = model.predict_proba(X)[:, 1]
                    model = CalibratedClassifierCV(FrozenEstimator(model), method="sigmoid").fit(X, y)
                    info["calibrated"] = True
                    p_cal = model.predict_proba(X)[:, 1]
                    log.line(f"P(hủy) trung bình: trước {p_raw.mean():.4f} -> sau {p_cal.mean():.4f} "
                             f"(tỷ lệ hủy thật {np.mean(y):.4f})")
            else:
                log.step("Không hiệu chỉnh xác suất (class_weight không phải balanced)")
            p = model.predict_proba(X)[:, 1]
            with log.block("Chọn ngưỡng rủi ro trên validation"):
                info["risk_thresholds"] = {"low": threshold_low_rate(y, p, LOW_RISK_CANCEL_RATE),
                                           "high": threshold_for_precision(y, p, HIGH_RISK_PRECISION)}
                log.line(f"ngưỡng THẤP: P(hủy) lớn nhất mà tỷ lệ hủy thật của nhóm dưới ngưỡng <= {LOW_RISK_CANCEL_RATE}"
                         f" -> {info['risk_thresholds']['low']}")
                log.line(f"ngưỡng CAO: P(hủy) nhỏ nhất mà precision của nhóm trên ngưỡng >= {HIGH_RISK_PRECISION}"
                         f" -> {info['risk_thresholds']['high']}")
        if task == "thoi_diem_huy" and is_main and meta["params"].get("class_weight") == "balanced":
            with log.block("Hiệu chỉnh xác suất (sigmoid) trên validation vì class_weight = balanced; nhãn vẫn lấy từ xác suất thô"):
                X, y = tasks.load(task, "val")
                raw = metrics.ordered_proba(model, X, TIMING_CLASSES).mean(axis=0)
                model = CalibratedKeepLabel(FrozenEstimator(model), method="sigmoid").fit(X, y)
                info["calibrated"] = True
                cal = metrics.ordered_proba(model, X, TIMING_CLASSES).mean(axis=0)
                log.table([[c, float(np.mean(y == c)), float(a), float(b)] for c, a, b in zip(TIMING_CLASSES, raw, cal)],
                          ["lớp", "tỷ lệ thật", "P trung bình trước", "P trung bình sau"], digits=4)
        if task == "review_khan" and meta["algo"] != "dummy":
            with log.block(f"Chọn ngưỡng khẩn trên validation: xác suất lớn nhất mà recall lớp khẩn >= {URGENT_RECALL}"):
                X, y = tasks.load(task, "val")
                pv = model.predict_proba(X)[:, 1]
                info["threshold"] = threshold_for_recall(y, pv, URGENT_RECALL)
                pred = pv >= info["threshold"]
                log.line(f"ngưỡng = {info['threshold']:.6g}; tại ngưỡng này trên validation: recall = "
                         f"{pred[np.asarray(y) == 1].mean():.4f}, precision = {np.asarray(y)[pred].mean():.4f}, "
                         f"tỷ lệ bị gắn cờ = {pred.mean():.4f}")
        if task == "luat_rui_ro_huy":
            leaves = pd.DataFrame.from_dict(meta["extra"]["leaf_actions"], orient="index")
            info["leaf_actions"] = apply_rules(leaves).to_dict(orient="index")
            log.step(f"Bảng lá -> hành động ({len(leaves)} lá): thống kê lá tính trên train lúc train, mức rủi ro và hành động "
                     f"gán theo ngưỡng hiện tại (Thấp <= {LOW_RISK_CANCEL_RATE}, Cao >= {HIGH_RISK_PRECISION})")
        if task.startswith("du_bao_phong"):
            with log.block(f"Tính sức chứa mỗi khách sạn = phân vị {CAPACITY_QUANTILE} số phòng có khách trên train"):
                train = tasks.rows(task, "train")
                info["capacity"] = train.groupby("hotel").occupied_rooms.quantile(CAPACITY_QUANTILE).to_dict()
                info["mae"] = (meta.get("val") or {}).get("mae")
                info["mae_source"] = "val"
                log.kv(info["capacity"])
                log.line(f"MAE validation = {info['mae']}")
            with log.block(f"Tính biên an toàn khi nhận thêm đơn: đủ che {MARGIN_QUANTILE:.0%} số đêm đoán thiếu trên validation"):
                X, y = tasks.load(task, "val")
                pred = model.predict(X)
                info["margin"] = under_forecast_margin(y, pred)
                log.line(f"{int((y > pred).sum())}/{len(y)} đêm đoán thiếu; biên an toàn = {info['margin']:.4f} phòng")

        runs.save_final(task, name, model, info | {"log": str(log.path)})
        log.step(f"Lưu mô hình đã chốt: {runs.final_dir() / f'{task}__{name}.pkl'}")
        if task == "xac_suat_huy" and is_main:
            tasks.clear_nightly_cache()
            log.step("Xóa bảng theo đêm đã lưu đệm (du_bao_phong sẽ tính lại exp_cancel_k bằng mô hình vừa chốt)")
    return name


def best_runs(task):
    """Run có điểm validation tốt nhất cho mỗi thuật toán (xac_suat_huy/thoi_diem_huy: tách riêng bản có/không có cột có thể đổi)."""
    metric, best = tasks.TASKS[task]["metric"], {}
    sign = 1 if tasks.higher_is_better(task) else -1
    for m in runs.list_runs(task):
        if "val" not in m or m["algo"] not in tasks.TASKS[task]["algos"]:     # bỏ run của thuật toán đã loại
            continue
        name = m["algo"]
        if m["params"].get("changeable", USE_CHANGEABLE) != USE_CHANGEABLE:
            name += "_alt"
        if name not in best or sign * m["val"][metric] > sign * best[name]["val"][metric]:
            best[name] = m
    return {n: m["run_id"] for n, m in best.items()}


def finalize_best(task):
    """Chốt run tốt nhất của mỗi thuật toán; tất cả ghi vào MỘT file log: models/logs/<bài>/finalize__<thời điểm>.log."""
    best = best_runs(task)
    if not best:
        return []
    path = log_run.log_dir(task) / f"finalize__{log_run.stamp()}.log"
    with log_run.session(path, f"NHẬT KÝ CHỐT MÔ HÌNH  |  bài {task}  |  {len(best)} mô hình"):
        return [(finalize(task, run_id, name), run_id) for name, run_id in best.items()]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=list(tasks.TASKS))
    p.add_argument("--run")
    p.add_argument("--name")
    p.add_argument("--best", action="store_true", help="chốt run tốt nhất của mỗi thuật toán")
    args = p.parse_args()
    if args.best:
        for task in [args.task] if args.task else tasks.TASKS:
            for name, run_id in finalize_best(task):
                print(f"{task}: chốt {name} <- {run_id}")
    else:
        if not (args.task and args.run):
            p.error("cần --task và --run, hoặc --best")
        print(f"{args.task}: chốt {finalize(args.task, args.run, args.name)} <- {args.run}")


if __name__ == "__main__":
    main()
