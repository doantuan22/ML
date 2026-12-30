"""Chấm MỘT LẦN 5 model đã chốt (models/final) trên tập test, sau khi đã chọn xong mọi thứ trên validation.
Kết quả: docs/results_summary.md, models/final/test_metrics.json. Chạy: python -m src.test [--force]"""
import argparse
import json
from datetime import datetime

import pandas as pd

from src import config, log_run, metrics, runs, tasks
from src.config import CANCEL_THRESHOLD, MAIN_ALGO, TIMING_CLASSES
from src.report_utils import md_table


def evaluate(task):
    """(chỉ số chuẩn, chỉ số theo đúng cách ứng dụng ra kết luận hoặc None) trên tập test."""
    X, y = tasks.load(task, "test")
    model, meta = runs.load_final(task, MAIN_ALGO[task]), runs.load_final_meta(task, MAIN_ALGO[task])
    app = None
    if task == "xac_suat_huy":
        app = metrics.binary_metrics(y, model.predict_proba(X)[:, 1], CANCEL_THRESHOLD)
    elif task == "thoi_diem_huy":
        app = metrics.multiclass_metrics(y, metrics.ordered_proba(model, X, TIMING_CLASSES), TIMING_CLASSES)
    elif task == "review_khan":
        app = metrics.binary_metrics(y, model.predict_proba(X)[:, 1], meta["threshold"])
    return metrics.score(task, model, X, y), app


def write_report(results):
    parts = ["# Kết quả trên tập test (sinh tự động, không sửa tay)", f"Chạy lúc {datetime.now():%Y-%m-%d %H:%M}."]
    for task, r in results.items():
        spec, rows = tasks.TASKS[task], {"test": r["test"]}
        if r["ung_dung"]:
            rows["test, theo kết luận của ứng dụng"] = r["ung_dung"]
        rows["validation"] = r["val"]
        table = pd.DataFrame({k: {m: v for m, v in d.items() if isinstance(v, (int, float))} for k, d in rows.items()})
        parts += [f"\n## Task {spec['so']}. {spec['name']} (chỉ số chính: {spec['metric']})",
                  md_table(table.T.rename_axis("tập"), "{:.4f}")]
    path = (config.MODEL_DIR if tasks.is_smoke() else config.DOCS_DIR) / "results_summary.md"
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--force", action="store_true", help="chạy lại dù tập test đã được dùng")
    args = p.parse_args()
    mark = runs.final_dir() / "test_done.json"
    if mark.exists() and not args.force:
        print(f"Tập test đã được dùng lúc {json.loads(mark.read_text())['time']}. Thêm --force nếu thật sự cần chạy lại.")
        return
    missing = [t for t, a in MAIN_ALGO.items() if not runs.has_final(t, a)]
    if missing:
        print("Chưa chốt model của: " + ", ".join(missing))
        return
    results = {}
    with log_run.start(log_run.log_dir("test") / f"test__{log_run.stamp()}.log", "NHẬT KÝ TEST  |  5 model đã chốt") as log:
        for task, algo in MAIN_ALGO.items():
            log.section(f"TASK {tasks.TASKS[task]['so']}: {task} ({algo})")
            test, app = evaluate(task)
            log.metrics(test, "Chỉ số trên tập test:")
            if app:
                log.metrics(app, "Chỉ số theo kết luận của ứng dụng:")
            results[task] = {"algo": algo, "val": runs.load_final_meta(task, algo)["val"], "test": test, "ung_dung": app}
    (runs.final_dir() / "test_metrics.json").write_text(
        json.dumps(runs.jsonable(results), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Đã ghi {write_report(results)}")
    mark.write_text(json.dumps({"time": f"{datetime.now():%Y-%m-%d %H:%M:%S}"}), encoding="utf-8")


if __name__ == "__main__":
    main()
