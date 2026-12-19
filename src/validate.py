"""Chạy các run đã train trên tập validation, ghi điểm vào run và tổng hợp vào docs/validation_summary.md.
Chạy: python -m src.validate [--task xac_suat_huy] [--run <run_id>] [--redo]"""
import argparse
from datetime import datetime

import pandas as pd

from src import config, metrics, runs, tasks


def validate(task, run_id):
    X, y = tasks.load(task, "val")
    m = metrics.score(task, runs.load_model(task, run_id), X, y)
    runs.update_meta(task, run_id, val=m, validated=f"{datetime.now():%Y-%m-%d %H:%M:%S}")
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


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=list(tasks.TASKS))
    p.add_argument("--run")
    p.add_argument("--redo", action="store_true", help="chấm lại cả các run đã có điểm validation")
    args = p.parse_args()
    for task in [args.task] if args.task else tasks.TASKS:
        for m in runs.list_runs(task):
            if (args.run and m["run_id"] != args.run) or ("val" in m and not args.redo and not args.run):
                continue
            v = validate(task, m["run_id"])
            print(f"{task} {m['run_id']}: {tasks.TASKS[task]['metric']} = {v[tasks.TASKS[task]['metric']]:.4f}")
    print(f"Đã ghi {write_summary()}")


if __name__ == "__main__":
    main()
