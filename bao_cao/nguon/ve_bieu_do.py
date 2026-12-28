import json
import sys
from functools import lru_cache
from pathlib import Path

sys.dont_write_bytecode = True

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
FINAL_DIR = ROOT / "models" / "final"
RUNS_DIR = ROOT / "models" / "runs"
OUT_DIR = Path(__file__).resolve().parent / "hinh"
W = 16 / 2.54

BLUE = "#0072B2"
SKY = "#56B4E9"
ORANGE = "#E69F00"
GREEN = "#009E73"
VERM = "#D55E00"
PURPLE = "#CC79A7"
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
    "xac_suat_huy": {"name": "Mô hình xác suất hủy", "metric": "f1", "label": "F1", "unit": "score", "nd": 4},
    "thoi_diem_huy": {"name": "Mô hình thời điểm hủy", "metric": "f1_macro", "label": "macro-F1", "unit": "score", "nd": 4},
    "luat_rui_ro_huy": {"name": "Cây luật rủi ro", "metric": "f1", "label": "F1", "unit": "score", "nd": 4},
    "du_bao_phong_k7": {"name": "Dự báo phòng, mốc 7 ngày", "metric": "mae", "label": "MAE", "unit": "rooms", "nd": 2},
    "du_bao_phong_k14": {"name": "Dự báo phòng, mốc 14 ngày", "metric": "mae", "label": "MAE", "unit": "rooms", "nd": 2},
    "du_bao_phong_k30": {"name": "Dự báo phòng, mốc 30 ngày", "metric": "mae", "label": "MAE", "unit": "rooms", "nd": 2},
    "review_khan": {"name": "Mô hình đánh giá khẩn", "metric": "pr_auc", "label": "PR-AUC", "unit": "score", "nd": 4},
    "cam_xuc": {"name": "Mô hình cảm xúc", "metric": "f1_macro", "label": "macro-F1", "unit": "score", "nd": 4},
    "so_sao": {"name": "Mô hình số sao", "metric": "mae", "label": "MAE", "unit": "stars", "nd": 3},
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


@lru_cache(maxsize=None)
def load_model(task):
    return joblib.load(next(FINAL_DIR.glob(f"{task}__*.pkl")))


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


def chart_hieu_chinh():
    f = load_final("xac_suat_huy")
    cal = load_model("xac_suat_huy").calibrated_classifiers_[0].calibrators[0]
    a, b = float(cal.a_), float(cal.b_)
    low = float(f["risk_thresholds"]["low"])
    high = float(f["risk_thresholds"]["high"])
    p = np.linspace(1e-3, 1 - 1e-3, 800)
    z = np.log(p / (1 - p))
    y = 1.0 / (1.0 + np.exp(a * z + b))

    fig, ax = plt.subplots(figsize=(W, 4.1), layout="constrained")
    ax.axhspan(0, low, color=GREEN, alpha=0.16, lw=0)
    ax.axhspan(low, high, color=YELLOW, alpha=0.24, lw=0)
    ax.axhspan(high, 1, color=VERM, alpha=0.13, lw=0)
    ax.plot([0, 1], [0, 1], color=GRAY, ls=":", lw=1.2, label="Tham chiếu y = x")
    ax.plot(p, y, color=BLUE, lw=2.0,
            label=f"Sigmoid Calibration (a = {vi(a, 4)}; b = {vi(b, 4)})")
    ax.axhline(low, color=GREEN, ls="--", lw=1.1, label=f"Ngưỡng thấp = {vi(low, 4)}")
    ax.axhline(high, color=VERM, ls="--", lw=1.1, label=f"Ngưỡng cao = {vi(high, 4)}")
    for yy, txt, col, x, ha in [(low / 2, "Vùng rủi ro thấp", "#00664B", 0.98, "right"),
                                ((low + high) / 2, "Vùng rủi ro trung bình", "#7A6300", 0.02, "left"),
                                ((high + 1) / 2, "Vùng rủi ro cao", "#A84200", 0.02, "left")]:
        ax.text(x, yy, txt, ha=ha, va="center", fontsize=9, color=col)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1])
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1])
    comma_axis(ax, "x", 1)
    comma_axis(ax, "y", 1)
    ax.set_xlabel("Tỷ lệ phiếu bầu thô của rừng")
    ax.set_ylabel("P(hủy) sau hiệu chỉnh")
    handles, labels = ax.get_legend_handles_labels()
    order = [2, 0, 3, 1]
    fig.legend([handles[i] for i in order], [labels[i] for i in order],
               loc="outside lower center", ncol=2, frameon=False)
    save(fig, "hieu_chinh")


WEEKDAY_VN = {"Monday": "Thứ Hai", "Tuesday": "Thứ Ba", "Wednesday": "Thứ Tư",
              "Thursday": "Thứ Năm", "Friday": "Thứ Sáu", "Saturday": "Thứ Bảy", "Sunday": "Chủ nhật"}
MONTHS_EN = ["January", "February", "March", "April", "May", "June", "July",
             "August", "September", "October", "November", "December"]
DAYS_EN = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def ridge_label(fn, k):
    if fn.startswith("otb_"):
        d = int(fn[4:]) - k
        txt = "Phòng giữ tại mốc k ngày" if d == 0 else f"Phòng giữ tại mốc k + {d} ngày"
        return (0, d, txt)
    if fn.startswith("exp_cancel_"):
        return (1, 0, "Hủy dự kiến tại mốc k ngày")
    if fn == "is_weekend":
        return (2, 0, "Lịch: đêm cuối tuần")
    if fn == "year":
        return (2, 1, "Lịch: năm")
    if fn.startswith("day_of_week_"):
        day = fn[len("day_of_week_"):]
        return (2, 10 + DAYS_EN.index(day), f"Lịch: {WEEKDAY_VN[day]}")
    if fn.startswith("month_"):
        mon = fn[len("month_"):]
        i = MONTHS_EN.index(mon)
        return (2, 20 + i, f"Lịch: Tháng {i + 1}")
    if fn.startswith("hotel_"):
        hotel = fn[len("hotel_"):]
        vn = {"City Hotel": "City", "Resort Hotel": "Resort"}.get(hotel, hotel)
        return (3, 0 if hotel == "City Hotel" else 1, f"Khách sạn {vn}")
    raise KeyError(fn)


def chart_he_so_ridge():
    ks = [7, 14, 30]
    coefs = {}
    for k in ks:
        task = f"du_bao_phong_k{k}"
        model = load_model(task)
        names = list(model.named_steps["prep"].get_feature_names_out())
        coef = np.asarray(model.named_steps["model"].coef_, dtype=float)
        k_model = int(names[0].split("_")[1])
        coefs[k] = {ridge_label(fn, k_model): float(c) for fn, c in zip(names, coef)}
    keys = sorted(coefs[ks[0]].keys())
    for k in ks[1:]:
        assert sorted(coefs[k].keys()) == keys
    labels = [key[2] for key in keys]
    n = len(keys)
    ys = np.arange(n)[::-1]

    fig, ax = plt.subplots(figsize=(W, 7.6), layout="constrained")
    cols = {7: BLUE, 14: ORANGE, 30: GREEN}
    height = 0.27
    offsets = {7: -0.28, 14: 0.0, 30: 0.28}
    for k in ks:
        vals = [coefs[k][key] for key in keys]
        ax.barh(ys + offsets[k], vals, height=height, color=cols[k],
                label=f"Ridge mốc {k} ngày")
    ax.axvline(0, color="black", lw=0.8)
    for i in range(1, n):
        if keys[i][0] != keys[i - 1][0]:
            ax.axhline(ys[i] + 0.5, color="#BBBBBB", ls="--", lw=0.7)
    ax.set_yticks(ys, labels)
    ax.set_ylim(-0.7, n - 0.3)
    ax.set_xlabel("Hệ số (phòng); biến số tính cho 1 độ lệch chuẩn")
    comma_axis(ax, "x", 0)
    fig.legend(loc="outside upper center", ncol=3, frameon=False)
    save(fig, "he_so_ridge")


def chart_tu_khoa_logistic():
    model = load_model("review_khan")
    names = np.asarray(model.named_steps["vec"].get_feature_names_out(), dtype=object)
    coef = np.asarray(model.named_steps["model"].coef_, dtype=float).ravel()
    order = np.argsort(coef)
    pos_idx = order[-15:][::-1]
    neg_idx = order[:15][::-1]
    idx = np.concatenate([pos_idx, neg_idx])
    terms = names[idx]
    vals = coef[idx]
    n = len(vals)
    ys = np.arange(n)[::-1]
    colors = [VERM if v > 0 else BLUE for v in vals]

    fig, ax = plt.subplots(figsize=(W, 6.4), layout="constrained")
    ax.barh(ys, vals, height=0.72, color=colors)
    ax.axvline(0, color="black", lw=0.8)
    pad = 0.16
    for y, v in zip(ys, vals):
        if v > 0:
            ax.text(v + pad * 0.35, y, vi(v, 2), ha="left", va="center", fontsize=9)
        else:
            ax.text(v - pad * 0.35, y, vi(v, 2), ha="right", va="center", fontsize=9)
    lo, hi = float(vals.min()), float(vals.max())
    rng = hi - lo
    ax.set_xlim(lo - 0.10 * rng, hi + 0.10 * rng)
    ax.set_yticks(ys, list(terms))
    ax.set_ylim(-0.7, n - 0.3)
    ax.set_xlabel("Hệ số Logistic")
    comma_axis(ax, "x", 1)
    handles = [Patch(facecolor=VERM, label="Hệ số dương (nghiêng lớp khẩn)"),
               Patch(facecolor=BLUE, label="Hệ số âm (nghiêng lớp không khẩn)")]
    fig.legend(handles=handles, loc="outside upper center", ncol=2, frameon=False)
    save(fig, "tu_khoa_logistic")


def chart_duong_cong_huan_luyen():
    specs = [("du_bao_phong_k7", "Ridge, mốc 7 ngày"),
             ("review_khan", "Logistic, đánh giá khẩn"),
             ("cam_xuc", "Softmax, cảm xúc"),
             ("so_sao", "Lasso, số sao")]
    fig, axes = plt.subplots(2, 2, figsize=(W, 6.6), layout="constrained")
    for ax, (task, title) in zip(axes.ravel(), specs):
        est = load_model(task).named_steps["model"]
        if hasattr(est, "estimator_"):
            est = est.estimator_
        h = est.history_
        ep = np.asarray(h["epoch"])
        lr = np.asarray(h["lr"])
        obj = np.asarray(h["objective"])
        drops = np.where(np.diff(lr) != 0)[0] + 1
        ax.plot(ep, obj, color=BLUE, lw=1.4)
        for e in ep[drops]:
            ax.axvline(e, color=GRAY, ls="--", lw=0.8)
        ax.axvline(ep[-1], color="#444444", ls="-", lw=0.9)
        ax.plot([ep[-1]], [obj[-1]], marker="o", ms=5, color="#333333", mec="white", mew=0.6, zorder=5)
        ax.set_xlim(0, ep[-1] * 1.06)
        note = f"{len(drops)} lần giảm learning rate" if len(drops) else "learning rate không đổi"
        ax.set_title(f"{title}\n{note}", fontsize=10)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Hàm mục tiêu")
        comma_axis(ax, "y", 3)
    handles = [Line2D([0], [0], color=BLUE, lw=1.4, label="Hàm mục tiêu"),
               Line2D([0], [0], color=GRAY, ls="--", lw=0.8, label="Epoch giảm learning rate"),
               Line2D([0], [0], color="#444444", lw=0.9, marker="o", ms=5, mfc="#333333", mec="white",
                      label="Epoch cuối")]
    fig.legend(handles=handles, loc="outside upper center", ncol=3, frameon=False)
    save(fig, "duong_cong_huan_luyen")


def main_metric(task):
    meta = TASK_META[task]
    f = load_final(task)
    run = load_run(task, f["source_run"])
    return float(run["train"][meta["metric"]]), float(f["val"][meta["metric"]])


def draw_train_val(ax, tasks, labels, nd, xlim_max, xticks=None, xnd=1):
    ys = np.arange(len(tasks))[::-1]
    h = 0.36
    for y, task in zip(ys, tasks):
        tr, va = main_metric(task)
        ax.barh(y + h / 2, tr, height=h, color=SKY, label="Train")
        ax.barh(y - h / 2, va, height=h, color=BLUE, label="Validation")
        ax.text(tr + xlim_max * 0.012, y + h / 2, vi(tr, nd), va="center", ha="left", fontsize=9)
        ax.text(va + xlim_max * 0.012, y - h / 2, vi(va, nd), va="center", ha="left", fontsize=9)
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
    max_room = max(max(main_metric(t)) for t in room_tasks)
    max_star = max(max(main_metric(t)) for t in star_tasks)

    fig = plt.figure(figsize=(W, 6.0), layout="constrained")
    gs = fig.add_gridspec(2, 2, height_ratios=[5, 3])
    ax_s = fig.add_subplot(gs[0, :])
    ax_r = fig.add_subplot(gs[1, 0])
    ax_e = fig.add_subplot(gs[1, 1])

    score_labels = [f"{TASK_META[t]['name']} ({TASK_META[t]['label']})" for t in score_tasks]
    room_labels = [f"Mốc {t.rsplit('k', 1)[1]} ngày" for t in room_tasks]
    draw_train_val(ax_s, score_tasks, score_labels, 4, 1.15, xticks=[0, 0.2, 0.4, 0.6, 0.8, 1.0], xnd=1)
    ax_s.set_title("Chỉ số phân loại: cao hơn tốt hơn", fontsize=10)
    ax_s.set_xlabel("Giá trị")
    draw_train_val(ax_r, room_tasks, room_labels, 2, max_room * 1.28, xnd=1)
    ax_r.set_title("MAE phòng: thấp hơn tốt hơn", fontsize=10)
    ax_r.set_xlabel("MAE (phòng)")
    draw_train_val(ax_e, star_tasks, ["Mô hình số sao"], 3, max_star * 1.35, xnd=2)
    ax_e.set_title("MAE sao: thấp hơn tốt hơn", fontsize=10)
    ax_e.set_xlabel("MAE (sao)")
    handles = [Patch(facecolor=SKY, label="Train"), Patch(facecolor=BLUE, label="Validation")]
    fig.legend(handles=handles, loc="outside upper center", ncol=2, frameon=False)
    save(fig, "ket_qua_train_val")


def chart_ma_tran_nhi_phan():
    specs = [("xac_suat_huy", {0: "Không hủy", 1: "Hủy"}),
             ("luat_rui_ro_huy", {0: "Không hủy", 1: "Hủy"}),
             ("review_khan", {0: "Không khẩn", 1: "Khẩn"})]
    fig = plt.figure(figsize=(W, 5.0), layout="constrained")
    gs = fig.add_gridspec(2, 4)
    positions = [gs[0, 0:2], gs[0, 2:4], gs[1, 1:3]]
    for pos, (task, class_vn) in zip(positions, specs):
        ax = fig.add_subplot(pos)
        f = load_final(task)
        val = f["val"]
        cm = np.asarray(val["confusion"], dtype=float)
        labels = [class_vn[int(x)] for x in val["labels"]]
        share = cm / cm.sum(axis=1, keepdims=True)
        thr = float(val.get("threshold", 0.5))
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
        ax.set_title(f"{TASK_META[task]['name']}\nngưỡng {vi(thr, 1)}", fontsize=10)
        ax.tick_params(length=0, which="both")
    fig.supxlabel("Mỗi ô ghi số lượng và tỷ lệ trên tổng hàng thực tế.", fontsize=9)
    save(fig, "ma_tran_nhi_phan")


def chart_ma_tran_ba_lop():
    specs = [("thoi_diem_huy",
              {"Som": "Sớm", "Vua": "Vừa", "Sat_ngay": "Sát ngày"},
              "nhãn = lớp có xác suất thô lớn nhất"),
             ("cam_xuc",
              {"Tieu_cuc": "Tiêu cực", "Trung_lap": "Trung lập", "Tich_cuc": "Tích cực"},
              "nhãn = lớp có xác suất lớn nhất")]
    fig, axes = plt.subplots(1, 2, figsize=(W, 4.0), layout="constrained")
    for ax, (task, class_vn, subtitle) in zip(axes, specs):
        val = load_final(task)["val"]
        cm = np.asarray(val["confusion"], dtype=float)
        labels = [class_vn[x] for x in val["labels"]]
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
        ax.set_title(f"{TASK_META[task]['name']}\n{subtitle}", fontsize=10)
        ax.tick_params(length=0, which="both")
    fig.supxlabel("Mỗi ô ghi số lượng và tỷ lệ trên tổng hàng thực tế.", fontsize=9)
    save(fig, "ma_tran_ba_lop")


def dummy_metric(task):
    meta = TASK_META[task]
    files = sorted((RUNS_DIR / task).glob("dummy_*.json"))
    d = json.loads(files[-1].read_text(encoding="utf-8"))
    return float(d["val"][meta["metric"]])


def draw_dummy(ax, tasks, labels, nd, xlim_max, xticks=None, xnd=1):
    ys = np.arange(len(tasks))[::-1]
    h = 0.36
    for y, task in zip(ys, tasks):
        model_v = float(load_final(task)["val"][TASK_META[task]["metric"]])
        dummy_v = dummy_metric(task)
        ax.barh(y + h / 2, model_v, height=h, color=BLUE, label="Mô hình đã chốt")
        ax.barh(y - h / 2, dummy_v, height=h, color="#B0B0B0", label="Dummy")
        ax.text(model_v + xlim_max * 0.012, y + h / 2, vi(model_v, nd), va="center", ha="left", fontsize=9)
        ax.text(dummy_v + xlim_max * 0.012, y - h / 2, vi(dummy_v, nd), va="center", ha="left", fontsize=9)
    ax.set_yticks(ys, labels)
    ax.set_xlim(0, xlim_max)
    if xticks is not None:
        ax.set_xticks(xticks)
    ax.set_ylim(-0.6, len(tasks) - 0.4)
    comma_axis(ax, "x", xnd)


def chart_so_voi_dummy():
    score_tasks = ["xac_suat_huy", "thoi_diem_huy", "review_khan", "cam_xuc"]
    room_tasks = ["du_bao_phong_k7", "du_bao_phong_k14", "du_bao_phong_k30"]
    star_tasks = ["so_sao"]
    max_score = max(float(load_final(t)["val"][TASK_META[t]["metric"]]) for t in score_tasks)
    max_score = max(max_score, max(dummy_metric(t) for t in score_tasks))
    max_room = max(max(float(load_final(t)["val"][TASK_META[t]["metric"]]), dummy_metric(t)) for t in room_tasks)
    max_star = max(max(float(load_final(t)["val"][TASK_META[t]["metric"]]), dummy_metric(t)) for t in star_tasks)

    fig = plt.figure(figsize=(W, 5.7), layout="constrained")
    gs = fig.add_gridspec(2, 2, height_ratios=[4, 3])
    ax_s = fig.add_subplot(gs[0, :])
    ax_r = fig.add_subplot(gs[1, 0])
    ax_e = fig.add_subplot(gs[1, 1])
    score_labels = [f"{TASK_META[t]['name']} ({TASK_META[t]['label']})" for t in score_tasks]
    room_labels = [f"Mốc {t.rsplit('k', 1)[1]} ngày" for t in room_tasks]
    draw_dummy(ax_s, score_tasks, score_labels, 4, max(1.05, max_score * 1.22),
               xticks=[0, 0.2, 0.4, 0.6, 0.8, 1.0], xnd=1)
    ax_s.set_title("Điểm phân loại: cao hơn tốt hơn", fontsize=10)
    ax_s.set_xlabel("Giá trị")
    draw_dummy(ax_r, room_tasks, room_labels, 2, max_room * 1.28, xnd=1)
    ax_r.set_title("MAE phòng: thấp hơn tốt hơn", fontsize=10)
    ax_r.set_xlabel("MAE (phòng)")
    draw_dummy(ax_e, star_tasks, ["Mô hình số sao"], 3, max_star * 1.35, xnd=2)
    ax_e.set_title("MAE sao: thấp hơn tốt hơn", fontsize=10)
    ax_e.set_xlabel("MAE (sao)")
    handles = [Patch(facecolor=BLUE, label="Mô hình đã chốt"), Patch(facecolor="#B0B0B0", label="Dummy")]
    fig.legend(handles=handles, loc="outside upper center", ncol=2, frameon=False)
    save(fig, "so_voi_dummy")


def distinct_configs(task):
    f = load_final(task)
    chosen = f["source_run"]
    chosen_params = f["params"]
    metric = TASK_META[task]["metric"]
    runs = [load_run(task, p.stem) for p in sorted((RUNS_DIR / task).glob("*.json"))
            if not p.stem.startswith("dummy_")]
    groups = {}
    for r in runs:
        key = tuple(sorted(r["params"].items(), key=lambda kv: kv[0]))
        groups.setdefault(key, []).append(r)
    rows = []
    for rs in groups.values():
        r = next((x for x in rs if x["run_id"] == chosen), rs[0])
        is_chosen = r["run_id"] == chosen
        diff = [k for k in r["params"] if chosen_params.get(k) != r["params"][k]]
        order = ["learning_rate", "alpha", "max_features", "max_depth", "min_samples_leaf", "class_weight"]
        diff = sorted(diff, key=lambda k: (order.index(k) if k in order else 99, k))
        rows.append({
            "chosen": is_chosen,
            "diff": diff,
            "params": r["params"],
            "score": float(r["val"][metric]),
        })
    rows.sort(key=lambda x: x["score"], reverse=True)
    return rows


PARAM_SHORT = {"learning_rate": "lr", "alpha": "alpha", "max_features": "mf",
               "max_depth": "depth", "min_samples_leaf": "leaf", "class_weight": "cw"}


def chart_do_nhay_cau_hinh():
    tasks = ["xac_suat_huy", "thoi_diem_huy", "review_khan", "cam_xuc"]
    data = {t: distinct_configs(t) for t in tasks}
    ratios = [len(data[t]) for t in tasks]
    fig = plt.figure(figsize=(W, 7.6), layout="constrained")
    gs = fig.add_gridspec(4, 1, height_ratios=ratios)
    for i, task in enumerate(tasks):
        ax = fig.add_subplot(gs[i, 0])
        rows = data[task]
        n = len(rows)
        ys = np.arange(n)[::-1]
        scores = [r["score"] for r in rows]
        colors = [VERM if r["chosen"] else BLUE for r in rows]
        labels = []
        for r in rows:
            if r["chosen"]:
                labels.append("Cấu hình chốt")
            else:
                labels.append(", ".join(f"{PARAM_SHORT.get(k, k)}={fmt_param(r['params'][k])}"
                                        for k in r["diff"]))
        # chấm thay cho cột: trục không bắt đầu từ 0 nên độ dài cột sẽ gây hiểu sai
        ax.hlines(ys, 0, 1, transform=ax.get_yaxis_transform(), color="#DDDDDD", lw=0.7, zorder=1)
        ax.scatter(scores, ys, s=34, color=colors, zorder=3)
        for y, v in zip(ys, scores):
            ax.text(v, y, "   " + vi(v, 4), ha="left", va="center", fontsize=9, zorder=4,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.4, alpha=0.0))
        vmin, vmax = min(scores), max(scores)
        rng = max(vmax - vmin, 0.01)
        ax.set_xlim(vmin - 0.10 * rng, vmax + 0.25 * rng)
        ax.set_yticks(ys, labels)
        ax.set_ylim(-0.65, n - 0.35)
        ax.set_title(f"{TASK_META[task]['name']} — {TASK_META[task]['label']} (cao hơn tốt hơn)", fontsize=10)
        if i == len(tasks) - 1:
            ax.set_xlabel("Điểm validation (trục không bắt đầu từ 0)")
        comma_axis(ax, "x", 3)
    fig.supxlabel("mf = max_features; depth = max_depth; leaf = min_samples_leaf;\n"
                  "lr = learning_rate; cw = class_weight.\n"
                  "Cấu hình chốt tô màu cam; nhãn chỉ ghi tham số khác cấu hình chốt.", fontsize=9)
    save(fig, "do_nhay_cau_hinh")


def chart_alpha_ridge():
    ks = [7, 14, 30]
    cols = {7: BLUE, 14: ORANGE, 30: GREEN}
    fig, ax = plt.subplots(figsize=(W, 4.9), layout="constrained")
    handles = []
    labels = []
    chosen_handle = None
    for k in ks:
        task = f"du_bao_phong_k{k}"
        runs = [r for r in load_runs(task) if r["algo"] == "ridge"]
        lr01 = sorted([r for r in runs if abs(r["params"]["learning_rate"] - 0.01) < 1e-12],
                      key=lambda r: r["params"]["alpha"])
        lr001 = sorted([r for r in runs if abs(r["params"]["learning_rate"] - 0.001) < 1e-12],
                       key=lambda r: r["params"]["alpha"])
        h, = ax.plot([r["params"]["alpha"] for r in lr01], [r["val"]["mae"] for r in lr01],
                     marker="o", ms=5.5, color=cols[k], lw=1.4)
        handles.append(h)
        labels.append(f"Ridge mốc {k} ngày, lr = 0,01")
        f = load_final(task)
        h3, = ax.plot([f["params"]["alpha"]], [f["val"]["mae"]], linestyle="none", marker="*",
                      ms=12, mfc=YELLOW, mec="black", mew=0.8, zorder=5)
        if chosen_handle is None:
            chosen_handle = h3
        if lr001:
            h2, = ax.plot([r["params"]["alpha"] for r in lr001], [r["val"]["mae"] for r in lr001],
                          linestyle="none", marker="D", ms=8.5, mfc="white", mec=cols[k], mew=1.6, zorder=7)
            handles.append(h2)
            labels.append(f"Ridge mốc {k} ngày, lr = 0,001")
    handles.append(chosen_handle)
    labels.append("Cấu hình chốt")
    ax.set_xscale("log")
    ax.set_xticks([1e-4, 1e-3, 1e-2, 1e-1])
    ax.set_xticklabels([vi(1e-4, 4), vi(1e-3, 3), vi(1e-2, 2), vi(1e-1, 1)])
    ax.set_xlabel("alpha (thang log)")
    ax.set_ylabel("MAE validation (phòng)")
    comma_axis(ax, "y", 1)
    fig.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False)
    save(fig, "alpha_ridge")


CHARTS = {
    "hieu_chinh": chart_hieu_chinh,
    "he_so_ridge": chart_he_so_ridge,
    "tu_khoa_logistic": chart_tu_khoa_logistic,
    "duong_cong_huan_luyen": chart_duong_cong_huan_luyen,
    "ket_qua_train_val": chart_ket_qua_train_val,
    "ma_tran_nhi_phan": chart_ma_tran_nhi_phan,
    "ma_tran_ba_lop": chart_ma_tran_ba_lop,
    "so_voi_dummy": chart_so_voi_dummy,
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
