"""Sinh các biểu đồ số liệu cho Chương 4 vào bao_cao/viet_lai/nguon/hinh/.
Đọc số trực tiếp từ models/final/*.json và models/runs/**/*.json."""
import json
import sys
from functools import lru_cache
from pathlib import Path

sys.dont_write_bytecode = True

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[3]
FINAL_DIR = ROOT / "models" / "final"
RUNS_DIR = ROOT / "models" / "runs"
OUT_DIR = Path(__file__).resolve().parent / "hinh"
W = 16 / 2.54  # 16 cm đúng chiều rộng vùng nội dung A4

BLUE = "#0072B2"
SKY = "#56B4E9"
ORANGE = "#E69F00"
GREEN = "#009E73"
VERM = "#D55E00"
YELLOW = "#F0E442"
GRAY = "#7F7F7F"

plt.rcParams.update({
    "font.family": "Times New Roman",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "axes.linewidth": 0.8,
    "figure.dpi": 220,
    "savefig.dpi": 220,
})

TASK_META = {
    "xac_suat_huy": {"name": "Mô hình xác suất hủy", "metric": "f1", "label": "F1", "nd": 4},
    "thoi_diem_huy": {"name": "Mô hình thời điểm hủy", "metric": "f1_macro", "label": "macro-F1", "nd": 4},
    "luat_rui_ro_huy": {"name": "Cây luật rủi ro", "metric": "f1", "label": "F1", "nd": 4},
    "du_bao_phong_k7": {"name": "Dự báo phòng, mốc 7 ngày", "metric": "mae", "label": "MAE", "nd": 2},
    "du_bao_phong_k14": {"name": "Dự báo phòng, mốc 14 ngày", "metric": "mae", "label": "MAE", "nd": 2},
    "du_bao_phong_k30": {"name": "Dự báo phòng, mốc 30 ngày", "metric": "mae", "label": "MAE", "nd": 2},
    "review_khan": {"name": "Mô hình đánh giá khẩn", "metric": "pr_auc", "label": "PR-AUC", "nd": 4},
    "cam_xuc": {"name": "Mô hình cảm xúc", "metric": "f1_macro", "label": "macro-F1", "nd": 4},
    "so_sao": {"name": "Mô hình số sao", "metric": "mae", "label": "MAE", "nd": 4},
}


def vi(x, nd=2):
    s = f"{x:,.{nd}f}"
    s = s.replace(",", "\x00").replace(".", ",").replace("\x00", ".")
    return s.replace("-", "−")


def vpct(x):
    return vi(x * 100, 1) + "%"


def comma_axis(ax, axis="x", nd=2):
    fmt = FuncFormatter(lambda v, _: vi(v, nd))
    (ax.xaxis if axis == "x" else ax.yaxis).set_major_formatter(fmt)


def fmt_param(v):
    if v is None:
        return "None"
    if isinstance(v, bool):
        return "True" if v else "False"
    if isinstance(v, float):
        s = f"{v:.7f}".rstrip("0").rstrip(".")
        return s.replace(".", ",")
    return str(v)


@lru_cache(maxsize=None)
def load_final(task):
    path = next(FINAL_DIR.glob(f"{task}__*.json"))
    return json.loads(path.read_text(encoding="utf-8"))


def load_run(task, run_id):
    path = RUNS_DIR / task / f"{run_id}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def load_runs(task):
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted((RUNS_DIR / task).glob("*.json"))]


def save(fig, name):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    engine = fig.get_layout_engine()
    if engine is not None and hasattr(engine, "set"):
        engine.set(rect=(0.012, 0.012, 0.976, 0.976))
    path = OUT_DIR / f"{name}.png"
    fig.savefig(path, dpi=220)
    plt.close(fig)
    print(path)


def main_metric(task):
    meta = TASK_META[task]
    f = load_final(task)
    run = load_run(task, f["source_run"])
    return float(run["train"][meta["metric"]]), float(f["val"][meta["metric"]])


def dummy_metric(task):
    meta = TASK_META[task]
    files = sorted((RUNS_DIR / task).glob("dummy_*.json"))
    d = json.loads(files[-1].read_text(encoding="utf-8"))
    return float(d["val"][meta["metric"]])


def draw_pair_bars(ax, tasks, labels, nd, xlim_max, top_vals, bot_vals, top_col, bot_col,
                   top_lbl, bot_lbl, xticks=None, xnd=1):
    ys = np.arange(len(tasks))[::-1]
    h = 0.36
    for y, tv, bv in zip(ys, top_vals, bot_vals):
        ax.barh(y + h / 2, tv, height=h, color=top_col, label=top_lbl)
        ax.barh(y - h / 2, bv, height=h, color=bot_col, label=bot_lbl)
        ax.text(tv + xlim_max * 0.012, y + h / 2, vi(tv, nd), va="center", ha="left", fontsize=9)
        ax.text(bv + xlim_max * 0.012, y - h / 2, vi(bv, nd), va="center", ha="left", fontsize=9)
    ax.set_yticks(ys, labels)
    ax.set_xlim(0, xlim_max)
    if xticks is not None:
        ax.set_xticks(xticks)
    ax.set_ylim(-0.6, len(tasks) - 0.4)
    comma_axis(ax, "x", xnd)


def chart_ket_qua_train_val():
    score_tasks = ["xac_suat_huy", "thoi_diem_huy", "luat_rui_ro_huy", "review_khan", "cam_xuc"]
    room_tasks = ["du_bao_phong_k7", "du_bao_phong_k14", "du_bao_phong_k30"]
    star_tasks = ["so_sao"]

    s_tr, s_va = zip(*(main_metric(t) for t in score_tasks))
    r_tr, r_va = zip(*(main_metric(t) for t in room_tasks))
    e_tr, e_va = zip(*(main_metric(t) for t in star_tasks))

    fig = plt.figure(figsize=(W, 4.8), layout="constrained")
    gs = fig.add_gridspec(2, 2, height_ratios=[5, 3])
    ax_s = fig.add_subplot(gs[0, :])
    ax_r = fig.add_subplot(gs[1, 0])
    ax_e = fig.add_subplot(gs[1, 1])

    score_labels = [f"{TASK_META[t]['name']} ({TASK_META[t]['label']})" for t in score_tasks]
    room_labels = [f"Mốc {t.rsplit('k', 1)[1]} ngày" for t in room_tasks]
    draw_pair_bars(ax_s, score_tasks, score_labels, 4, 1.15, s_tr, s_va, SKY, BLUE,
                   "Train", "Validation", xticks=[0, 0.2, 0.4, 0.6, 0.8, 1.0], xnd=1)
    ax_s.set_title("Chỉ số phân loại (cao hơn tốt hơn)", fontsize=10)
    ax_s.set_xlabel("Giá trị")

    draw_pair_bars(ax_r, room_tasks, room_labels, 2, max(r_tr + r_va) * 1.28, r_tr, r_va,
                   SKY, BLUE, "Train", "Validation", xnd=1)
    ax_r.set_title("MAE phòng (thấp hơn tốt hơn)", fontsize=10)
    ax_r.set_xlabel("MAE (phòng)")

    draw_pair_bars(ax_e, star_tasks, ["Mô hình số sao"], 4, max(e_tr + e_va) * 1.42, e_tr, e_va,
                   SKY, BLUE, "Train", "Validation", xnd=2)
    ax_e.set_title("MAE sao (thấp hơn tốt hơn)", fontsize=10)
    ax_e.set_xlabel("MAE (sao)")

    handles = [Patch(facecolor=SKY, label="Train"), Patch(facecolor=BLUE, label="Validation")]
    fig.legend(handles=handles, loc="outside upper center", ncol=2, frameon=False)
    save(fig, "ket_qua_train_val")


def chart_so_voi_dummy():
    score_tasks = ["xac_suat_huy", "thoi_diem_huy", "review_khan", "cam_xuc"]
    room_tasks = ["du_bao_phong_k7", "du_bao_phong_k14", "du_bao_phong_k30"]
    star_tasks = ["so_sao"]

    s_mo = [float(load_final(t)["val"][TASK_META[t]["metric"]]) for t in score_tasks]
    s_du = [dummy_metric(t) for t in score_tasks]
    r_mo = [float(load_final(t)["val"][TASK_META[t]["metric"]]) for t in room_tasks]
    r_du = [dummy_metric(t) for t in room_tasks]
    e_mo = [float(load_final(t)["val"][TASK_META[t]["metric"]]) for t in star_tasks]
    e_du = [dummy_metric(t) for t in star_tasks]

    fig = plt.figure(figsize=(W, 4.6), layout="constrained")
    gs = fig.add_gridspec(2, 2, height_ratios=[4, 3])
    ax_s = fig.add_subplot(gs[0, :])
    ax_r = fig.add_subplot(gs[1, 0])
    ax_e = fig.add_subplot(gs[1, 1])

    score_labels = [f"{TASK_META[t]['name']} ({TASK_META[t]['label']})" for t in score_tasks]
    room_labels = [f"Mốc {t.rsplit('k', 1)[1]} ngày" for t in room_tasks]
    draw_pair_bars(ax_s, score_tasks, score_labels, 4, max(1.05, max(s_mo + s_du) * 1.22),
                   s_mo, s_du, BLUE, "#B0B0B0", "Mô hình đã chốt", "Dummy",
                   xticks=[0, 0.2, 0.4, 0.6, 0.8, 1.0], xnd=1)
    ax_s.set_title("Điểm phân loại trên validation (cao hơn tốt hơn)", fontsize=10)
    ax_s.set_xlabel("Giá trị")

    draw_pair_bars(ax_r, room_tasks, room_labels, 2, max(r_mo + r_du) * 1.26,
                   r_mo, r_du, BLUE, "#B0B0B0", "Mô hình đã chốt", "Dummy", xnd=1)
    ax_r.set_title("MAE phòng (thấp hơn tốt hơn)", fontsize=10)
    ax_r.set_xlabel("MAE (phòng)")

    draw_pair_bars(ax_e, star_tasks, ["Mô hình số sao"], 4, max(e_mo + e_du) * 1.40,
                   e_mo, e_du, BLUE, "#B0B0B0", "Mô hình đã chốt", "Dummy", xnd=2)
    ax_e.set_title("MAE sao (thấp hơn tốt hơn)", fontsize=10)
    ax_e.set_xlabel("MAE (sao)")

    handles = [Patch(facecolor=BLUE, label="Mô hình đã chốt"), Patch(facecolor="#B0B0B0", label="Dummy")]
    fig.legend(handles=handles, loc="outside upper center", ncol=2, frameon=False)
    save(fig, "so_voi_dummy")


def _draw_cm(ax, cm, labels, title):
    share = cm / cm.sum(axis=1, keepdims=True)
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for r in range(cm.shape[0]):
        for c in range(cm.shape[1]):
            ax.text(c, r, f"{vi(cm[r, c], 0)}\n{vpct(share[r, c])}", ha="center", va="center",
                    fontsize=9, color="white" if share[r, c] > 0.55 else "black")
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xticks(np.arange(-0.5, len(labels), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(labels), 1), minor=True)
    ax.grid(which="minor", color="white", lw=1.6)
    ax.set_xlabel("Dự đoán")
    ax.set_ylabel("Thực tế")
    ax.set_title(title, fontsize=10)
    ax.tick_params(length=0, which="both")


def chart_ma_tran_nhi_phan():
    specs = [("xac_suat_huy", {0: "Không hủy", 1: "Hủy"}),
             ("luat_rui_ro_huy", {0: "Không hủy", 1: "Hủy"}),
             ("review_khan", {0: "Không khẩn", 1: "Khẩn"})]
    fig = plt.figure(figsize=(W, 4.4), layout="constrained")
    gs = fig.add_gridspec(2, 4)
    positions = [gs[0, 0:2], gs[0, 2:4], gs[1, 1:3]]
    for pos, (task, class_vn) in zip(positions, specs):
        ax = fig.add_subplot(pos)
        val = load_final(task)["val"]
        cm = np.asarray(val["confusion"], dtype=float)
        labels = [class_vn[int(x)] for x in val["labels"]]
        thr = float(val.get("threshold", 0.5))
        _draw_cm(ax, cm, labels, f"{TASK_META[task]['name']}\nngưỡng {vi(thr, 1)}")
    fig.supxlabel("Mỗi ô ghi số lượng và tỷ lệ trên tổng hàng thực tế.", fontsize=9)
    save(fig, "ma_tran_nhi_phan")


def chart_ma_tran_ba_lop():
    specs = [("thoi_diem_huy",
              {"Som": "Sớm", "Vua": "Vừa", "Sat_ngay": "Sát ngày"},
              "nhãn = lớp có xác suất thô lớn nhất"),
             ("cam_xuc",
              {"Tieu_cuc": "Tiêu cực", "Trung_lap": "Trung lập", "Tich_cuc": "Tích cực"},
              "nhãn = lớp có xác suất lớn nhất")]
    fig, axes = plt.subplots(1, 2, figsize=(W, 3.5), layout="constrained")
    for ax, (task, class_vn, subtitle) in zip(axes, specs):
        val = load_final(task)["val"]
        cm = np.asarray(val["confusion"], dtype=float)
        labels = [class_vn[x] for x in val["labels"]]
        _draw_cm(ax, cm, labels, f"{TASK_META[task]['name']}\n{subtitle}")
    fig.supxlabel("Mỗi ô ghi số lượng và tỷ lệ trên tổng hàng thực tế.", fontsize=9)
    save(fig, "ma_tran_ba_lop")


def config_label(task, r, is_chosen):
    p = r["params"]
    if is_chosen:
        tag = "Cấu hình chốt"
    else:
        tag = ""
    if task == "xac_suat_huy":
        if is_chosen:
            return "Chốt: entropy, leaf=7, soft, 144 cột"
        mf = fmt_param(p["max_features"])
        return f"gini, mf={mf}, leaf={p['min_samples_leaf']}, hard, 94 cột"
    if task == "thoi_diem_huy":
        if is_chosen:
            return "Chốt: depth=12, cw=balanced, 69 cột"
        if p.get("them_dai_ly"):
            return "depth=12, thêm đại lý (100 cột)"
        d = fmt_param(p["max_depth"])
        cw = fmt_param(p["class_weight"])
        return f"depth={d}, cw={cw}, 69 cột"
    if task == "review_khan":
        if is_chosen:
            return "Chốt: cw=None, alpha=1e-5, 10.000 cột"
        cw = fmt_param(p["class_weight"])
        a = f"{p['alpha']:.0e}".replace("e-0", "e-")
        if p.get("them_khen_che"):
            return f"cw={cw}, alpha={a}, +khen chê (10.004 cột)"
        return f"cw={cw}, alpha={a}, 10.000 cột"
    if task == "cam_xuc":
        if is_chosen:
            return "Chốt: cw=balanced, alpha=2e-5, 20.007 cột"
        cw = fmt_param(p["class_weight"])
        a = f"{p['alpha']:.0e}".replace("e-0", "e-")
        ncols = "20.007 cột" if p["max_features"] == 20000 else "10.000 cột"
        return f"cw={cw}, alpha={a}, {ncols}"
    raise KeyError(task)


def distinct_configs(task):
    f = load_final(task)
    chosen = f["source_run"]
    metric = TASK_META[task]["metric"]
    runs = [r for r in load_runs(task) if not r["run_id"].startswith("dummy_")]
    groups = {}
    for r in runs:
        key = tuple(sorted(r["params"].items(), key=lambda kv: kv[0]))
        groups.setdefault(key, []).append(r)
    rows = []
    for rs in groups.values():
        r = next((x for x in rs if x["run_id"] == chosen), rs[0])
        is_chosen = r["run_id"] == chosen
        rows.append({
            "chosen": is_chosen,
            "label": config_label(task, r, is_chosen),
            "score": float(r["val"][metric]),
        })
    rows.sort(key=lambda x: x["score"], reverse=True)
    return rows


def chart_do_nhay_cau_hinh():
    tasks = ["xac_suat_huy", "thoi_diem_huy", "review_khan", "cam_xuc"]
    data = {t: distinct_configs(t) for t in tasks}
    ratios = [len(data[t]) for t in tasks]
    fig = plt.figure(figsize=(W, 5.5), layout="constrained")
    gs = fig.add_gridspec(4, 1, height_ratios=ratios)
    for i, task in enumerate(tasks):
        ax = fig.add_subplot(gs[i, 0])
        rows = data[task]
        n = len(rows)
        ys = np.arange(n)[::-1]
        scores = [r["score"] for r in rows]
        colors = [VERM if r["chosen"] else BLUE for r in rows]
        labels = [r["label"] for r in rows]
        ax.hlines(ys, 0, 1, transform=ax.get_yaxis_transform(), color="#DDDDDD", lw=0.7, zorder=1)
        ax.scatter(scores, ys, s=36, color=colors, zorder=3)
        for y, v in zip(ys, scores):
            ax.text(v, y, "   " + vi(v, 4), ha="left", va="center", fontsize=9, zorder=4)
        vmin, vmax = min(scores), max(scores)
        rng = max(vmax - vmin, 0.01)
        ax.set_xlim(vmin - 0.10 * rng, vmax + 0.25 * rng)
        ax.set_yticks(ys, labels)
        ax.set_ylim(-0.65, n - 0.35)
        ax.set_title(f"{TASK_META[task]['name']} — {TASK_META[task]['label']} (cao hơn tốt hơn)", fontsize=10)
        if i == len(tasks) - 1:
            ax.set_xlabel("Điểm validation (trục không bắt đầu từ 0)")
        comma_axis(ax, "x", 3)
    fig.supxlabel("mf = max_features; depth = max_depth; leaf = min_samples_leaf; cw = class_weight.\n"
                  "Cấu hình chốt tô màu cam; các cấu hình đọc từ models/final và models/runs.", fontsize=9)
    save(fig, "do_nhay_cau_hinh")


def chart_alpha_ridge():
    ks = [7, 14, 30]
    cols = {7: BLUE, 14: ORANGE, 30: GREEN}
    fig, ax = plt.subplots(figsize=(W, 3.9), layout="constrained")
    handles, labels = [], []
    chosen_handle = None
    for k in ks:
        task = f"du_bao_phong_k{k}"
        f = load_final(task)
        chosen_id = f["source_run"]
        runs = [r for r in load_runs(task) if r["algo"] == "ridge"]
        # Tách riêng các lần chạy trên bộ 27 đặc trưng (batch=256) khỏi lần chạy chốt trên 33 đặc trưng (batch=128)
        old_lr01 = sorted([r for r in runs if r["run_id"] != chosen_id and abs(r["params"]["learning_rate"] - 0.01) < 1e-12],
                          key=lambda r: r["params"]["alpha"])
        old_lr001 = sorted([r for r in runs if r["run_id"] != chosen_id and abs(r["params"]["learning_rate"] - 0.001) < 1e-12],
                           key=lambda r: r["params"]["alpha"])
        h, = ax.plot([r["params"]["alpha"] for r in old_lr01], [r["val"]["mae"] for r in old_lr01],
                     marker="o", ms=5.5, color=cols[k], lw=1.4)
        handles.append(h)
        labels.append(f"Mốc {k} ngày, 27 cột, lr = 0,01")
        if old_lr001:
            h2, = ax.plot([r["params"]["alpha"] for r in old_lr001], [r["val"]["mae"] for r in old_lr001],
                          linestyle="none", marker="D", ms=7.5, mfc="white", mec=cols[k], mew=1.5, zorder=6)
            handles.append(h2)
            labels.append(f"Mốc {k} ngày, 27 cột, lr = 0,001")
        h3, = ax.plot([f["params"]["alpha"]], [f["val"]["mae"]], linestyle="none", marker="*",
                      ms=12, mfc=cols[k], mec="black", mew=0.8, zorder=7)
        if chosen_handle is None:
            chosen_handle = h3
    star_legend = Line2D([0], [0], linestyle="none", marker="*", ms=11, mfc="white", mec="black", mew=0.9)
    handles.append(star_legend)
    labels.append("Cấu hình chốt (33 cột, batch 128; màu theo mốc)")
    ax.set_xscale("log")
    ax.set_xticks([1e-3, 1e-2, 3e-2, 1e-1, 3e-1])
    ax.set_xticklabels(["0,001", "0,01", "0,03", "0,1", "0,3"])
    ax.set_xlabel("alpha (thang log)")
    ax.set_ylabel("MAE validation (phòng)")
    comma_axis(ax, "y", 1)
    fig.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False)
    save(fig, "alpha_ridge")


CHARTS = {
    "ket_qua_train_val": chart_ket_qua_train_val,
    "so_voi_dummy": chart_so_voi_dummy,
    "ma_tran_nhi_phan": chart_ma_tran_nhi_phan,
    "ma_tran_ba_lop": chart_ma_tran_ba_lop,
    "do_nhay_cau_hinh": chart_do_nhay_cau_hinh,
    "alpha_ridge": chart_alpha_ridge,
}


def main(argv):
    names = [a[:-4] if a.endswith(".png") else a for a in argv] or list(CHARTS)
    unknown = [n for n in names if n not in CHARTS]
    if unknown:
        print(f"Không rõ tên biểu đồ: {', '.join(unknown)}", file=sys.stderr)
        print("Các tên hợp lệ: " + ", ".join(CHARTS), file=sys.stderr)
        return 1
    for name in names:
        CHARTS[name]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
