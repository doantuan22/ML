"""Lưu trữ mô hình: mỗi lần train là một run (models/runs/<bài>/<run>.pkl + .json); mô hình đã chốt ở models/final/."""
import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import itertools

import joblib
import numpy as np

from src import config


def runs_dir(task):
    return Path(config.MODEL_DIR) / "runs" / task


def final_dir():
    return Path(config.MODEL_DIR) / "final"


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


def _write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(jsonable(obj), ensure_ascii=False, indent=2), encoding="utf-8")


# Bài phụ thuộc mô hình chính của bài khác: khóa là tiền tố tên bài (du_bao_phong_k7, _k14, _k30 dùng chung một khóa).
DEPENDS_ON = {"du_bao_phong": "xac_suat_huy", "luat_chu_de": "chu_de_phan_nan"}


def depends_on(task):
    """Tên bài mà `task` cần mô hình chính đã chốt (None nếu không phụ thuộc bài nào)."""
    return next((dep for prefix, dep in DEPENDS_ON.items() if task.startswith(prefix)), None)


def dependency(task):
    """Run nguồn của mô hình chính mà bài này dựa vào (du_bao_phong dùng P(hủy) của xac_suat_huy,
    luat_chu_de dùng điểm chủ đề của chu_de_phan_nan)."""
    dep = depends_on(task)
    if dep is None or not has_final(dep, config.MAIN_ALGO[dep]):
        return None
    return {"task": dep, "run": load_final_meta(dep, config.MAIN_ALGO[dep])["source_run"]}


def new_run_id(algo):
    return f"{algo}_{datetime.now():%Y%m%d-%H%M%S-%f}"


def log_path(task, run_id, stage):
    """File log của một run ở một giai đoạn (train / validation)."""
    return Path(config.LOG_DIR) / task / f"{run_id}__{stage}.log"


def save(task, algo, model, params, seconds, n_train, extra=None, fit=None, train=None, warnings=None, history=None,
         run_id=None, logs=None):
    run_id = run_id or new_run_id(algo)
    d = runs_dir(task)
    d.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, d / f"{run_id}.pkl")
    _write_json(d / f"{run_id}.json", {"run_id": run_id, "task": task, "algo": algo, "params": params,
                                        "created": f"{datetime.now():%Y-%m-%d %H:%M:%S}",
                                        "train_seconds": seconds, "n_train": n_train, "fit": fit or {},
                                        "train": train or {}, "warnings": warnings or [], "history": history, "extra": extra or {},
                                        "logs": logs or {},
                                        "depends_on": dependency(task)})
    return run_id


def load_model(task, run_id):
    return joblib.load(runs_dir(task) / f"{run_id}.pkl")


def load_meta(task, run_id):
    return json.loads((runs_dir(task) / f"{run_id}.json").read_text(encoding="utf-8"))


def update_meta(task, run_id, **fields):
    meta = load_meta(task, run_id)
    meta.update(fields)
    _write_json(runs_dir(task) / f"{run_id}.json", meta)


def list_runs(task):
    d = runs_dir(task)
    if not d.exists():
        return []
    return sorted((json.loads(f.read_text(encoding="utf-8")) for f in d.glob("*.json")),
                  key=lambda m: m["created"])


def delete_run(task, run_id):
    for ext in ("pkl", "json"):
        (runs_dir(task) / f"{run_id}.{ext}").unlink(missing_ok=True)
    for stage in ("train", "validation"):
        log_path(task, run_id, stage).unlink(missing_ok=True)


def save_final(task, name, model, meta):
    final_dir().mkdir(parents=True, exist_ok=True)
    joblib.dump(model, final_dir() / f"{task}__{name}.pkl")
    _write_json(final_dir() / f"{task}__{name}.json", meta)


def load_final(task, name):
    return joblib.load(final_dir() / f"{task}__{name}.pkl")


def load_final_meta(task, name):
    return json.loads((final_dir() / f"{task}__{name}.json").read_text(encoding="utf-8"))


def update_final_meta(task, name, **fields):
    meta = load_final_meta(task, name)
    meta.update(fields)
    _write_json(final_dir() / f"{task}__{name}.json", meta)


def has_final(task, name):
    return (final_dir() / f"{task}__{name}.pkl").exists()


def list_final(task=None):
    if not final_dir().exists():
        return []
    out = []
    for f in sorted(final_dir().glob("*.pkl")):
        t, name = f.stem.split("__", 1)
        if task is None or t == task:
            out.append((t, name))
    return out


def _parse_value(text):
    if text in ("None", "none"):
        return None
    if text in ("True", "true"):
        return True
    if text in ("False", "false"):
        return False
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    return text


def param_grid(grid):
    """Mọi tổ hợp của lưới {tham số: [giá trị, ...]} (tích Descartes), tên tham số xếp theo thứ tự chữ cái."""
    keys = sorted(grid)
    return [dict(zip(keys, values)) for values in itertools.product(*(grid[k] for k in keys))]


def cli(train_fn, algo, defaults):
    """python -m src.train_<thuật toán> --task xac_suat_huy [--<tham số> <giá trị> ...] [--grid]"""
    from src.tasks import TASKS, prep_params
    task_names = [t for t, spec in TASKS.items() if algo in spec["algos"]]
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--task", choices=task_names)
    task = pre.parse_known_args()[0].task
    p = argparse.ArgumentParser(description=train_fn.__module__)
    p.add_argument("--task", required=True, choices=task_names)
    p.add_argument("--grid", action="store_true", help="train mọi bộ tham số trong lưới của config.py")
    prep = {k: v[0] for k, v in prep_params(task, algo).items()} if task else {}
    for k, v in (prep | dict(defaults)).items():
        p.add_argument(f"--{k}", type=_parse_value, default=v)
    args = vars(p.parse_args())
    task, use_grid = args.pop("task"), args.pop("grid")
    combos = param_grid(config.grid_for(algo, task)) if use_grid else [{}]
    from src import run_log
    path = run_log.log_dir(task) / f"train__{algo}__{run_log.stamp()}.log"
    with run_log.session(path, f"NHẬT KÝ TRAIN  |  bài {task}  |  thuật toán {algo}  |  "
                               + (f"lưới {len(combos)} bộ tham số" if use_grid else "1 bộ tham số")) as log:
        for combo in combos:
            t = time.perf_counter()
            run_id = train_fn(task, **{**args, **combo})
            meta = load_meta(task, run_id)
            print(f"{task} {run_id} ({time.perf_counter() - t:.1f}s) fit={meta['fit']}"
                  + (f" CẢNH BÁO: {meta['warnings']}" if meta["warnings"] else ""))
    print(f"Log: {log.path}")
