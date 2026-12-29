"""Dò cấu hình: train từng bộ tham số trên train, chấm trên train và validation, không lưu mô hình, không dùng tập test.
Chạy: python -m src.do_cau_hinh <bài> <nhãn lượt dò> '[{"alpha": 1e-5}, ...]'   (mỗi phần tử ghi đè tham số của bản final)
Kết quả nối vào data/cache/do_cau_hinh/<bài>.jsonl. Mô hình được chọn phải train lại bằng src.train_<thuật toán>."""
import sys, json, time, importlib, os
sys.stdout.reconfigure(encoding="utf-8")
import warnings; warnings.filterwarnings("ignore")
import numpy as np
from src import tasks, metrics, log_run, runs, config
from src.config import MAIN_ALGO
task, tag, combos = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
algo = MAIN_ALGO[task]; mod = importlib.import_module(f"src.train_{algo}")
base = runs.load_final_meta(task, algo)["params"]
Xtr, ytr = tasks.load(task, "train"); Xva, yva = tasks.load(task, "val")
KEY = {"binary": ["accuracy", "f1", "roc_auc", "pr_auc", "log_loss"], "multiclass": ["accuracy", "f1_macro", "log_loss"], "regression": ["mae", "rmse", "r2"]}[tasks.TASKS[task]["kind"]]
cache = {}
OUT = config.ROOT / "data" / "cache" / "do_cau_hinh"
OUT.mkdir(parents=True, exist_ok=True)
for ov in combos:
    p = tasks.full_params(task, algo, mod.DEFAULTS, base | ov); t = time.time()
    m = mod.build(task, p); prep = json.dumps(tasks.split_params(task, algo, p)[0], sort_keys=True)
    if prep not in cache:
        cache.clear(); v = m.steps[0][1]; cache[prep] = (v.fit_transform(Xtr, ytr), v.transform(Xva))
    A, B = cache[prep]; est = m.steps[-1][1]
    with log_run.tat(): est.fit(A, ytr)
    a, b = metrics.score(task, est, A, ytr), metrics.score(task, est, B, yva)
    r = {"tag": tag, "ov": ov, "s": round(time.time() - t), "train": {k: a[k] for k in KEY}, "val": {k: b[k] for k in KEY}}
    inner = getattr(est, "estimator_", est)
    if hasattr(inner, "n_iter_"): r["ep"] = inner.n_iter_; r["conv"] = inner.converged_
    with open(OUT / f"{task}.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(r) + "\n")
    print(json.dumps(ov), f"{r['s']}s ep={r.get('ep')} | " + " ".join(f"{k} {a[k]:.4f}/{b[k]:.4f}" for k in KEY), flush=True)
