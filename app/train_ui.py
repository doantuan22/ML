"""Giao diện desktop (Tkinter) để train và validation: chỉnh mọi tham số, train trên tập train, chấm validation, chốt.
Không có nút chạy tập test (chạy riêng một lần: python -m src.test). Chạy: python app/train_ui.py"""
import ast
import importlib
import json
import queue
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ui_common import Tooltip, enable_dpi, make_tree, plain  # noqa: E402

from src import config, interpret, log_run, runs, tasks, validate  # noqa: E402
from src.finalize import finalize, finalize_best  # noqa: E402

METRIC_HELP = {
    "f1": "F1 lớp dương (Hủy / Khẩn): trung bình điều hòa precision và recall",
    "f1_macro": "trung bình F1 của các lớp, mỗi lớp nặng như nhau",
    "f1_weighted": "trung bình F1 theo số mẫu mỗi lớp",
    "precision": "trong các mẫu đoán dương, bao nhiêu là dương thật",
    "recall": "trong các mẫu dương thật, bắt được bao nhiêu",
    "specificity": "trong các mẫu âm thật, đoán đúng bao nhiêu",
    "precision_macro": "trung bình precision các lớp", "recall_macro": "trung bình recall các lớp",
    "accuracy": "tỷ lệ đoán đúng (dễ đánh lừa khi lớp lệch)",
    "balanced_accuracy": "trung bình recall các lớp (không bị lớp đông lấn át)",
    "roc_auc": "khả năng xếp mẫu dương trên mẫu âm, không phụ thuộc ngưỡng (0,5 = đoán bừa)",
    "pr_auc": "diện tích dưới đường precision-recall, hợp khi lớp dương ít",
    "brier": "sai số bình phương của xác suất (thấp = xác suất sát thực tế)",
    "log_loss": "phạt xác suất tự tin mà sai (thấp = tốt)",
    "positive_rate": "tỷ lệ dương thật trong dữ liệu", "predicted_positive_rate": "tỷ lệ mô hình đoán dương",
    "mae": "sai số tuyệt đối trung bình (cùng đơn vị với nhãn)", "rmse": "căn sai số bình phương, phạt lỗi lớn hơn",
    "r2": "tỷ lệ phương sai giải thích được (1 = hoàn hảo, 0 = bằng đoán trung bình)",
    "median_ae": "trung vị sai số tuyệt đối", "max_error": "sai số lớn nhất",
    "bias": "sai lệch trung bình (dự đoán − thật); dương = đoán cao",
    "explained_variance": "tỷ lệ phương sai TF-IDF giữ lại khi chiếu lên các thành phần",
    "reconstruction_mse": "sai số tái tạo trung bình", "n": "số mẫu", "threshold": "ngưỡng xác suất để đoán dương",
}
LOWER_BETTER = {"brier", "log_loss", "mae", "rmse", "median_ae", "max_error", "reconstruction_mse"}
SKIP_GAP = {"n", "threshold", "positive_rate", "predicted_positive_rate", "n_components", "bias"}

# ---------------------------------------------------------------- Tham số của các mô hình tự viết
# Tham số có trong các bước của tài liệu (buổi 3-12); các tham số còn lại của file train là phần mở rộng.
CORE_PARAMS = {
    "logistic": ["learning_rate", "epochs"],
    "softmax": ["learning_rate", "epochs"],
    "ridge": ["learning_rate", "epochs", "alpha"],
    "lasso": ["learning_rate", "epochs", "alpha"],
    "decision_tree": ["criterion", "max_depth", "min_samples_split", "min_samples_leaf"],
    "random_forest": ["n_estimators", "max_features", "criterion", "max_depth", "min_samples_leaf"],
    "pca": ["n_components"],
    "dummy": ["strategy", "quantile"],
}
# Tham số chỉ có tác dụng khi tham số khác ở một giá trị nhất định: tên -> (tham số điều khiển, điều kiện, giải thích)
DEPENDS = {
    "agent_max_categories": ("them_dai_ly", lambda v: v is True, "chỉ dùng khi bật them_dai_ly"),
    "power_t": ("lr_schedule", lambda v: v == "invscaling", "chỉ dùng khi lr_schedule = invscaling"),
    "validation_fraction": ("early_stopping", lambda v: v is True, "chỉ dùng khi early_stopping bật"),
    "l1_ratio": ("alpha", lambda v: isinstance(v, (int, float)) and v > 0, "chỉ dùng khi alpha > 0"),
    "quantile": ("strategy", lambda v: v == "quantile", "chỉ dùng khi strategy = quantile"),
}
# Tham số chỉ nhận đúng các giá trị trong danh sách (ô chọn không cho gõ tự do)
ENUM_PARAMS = {"lr_schedule", "criterion", "class_weight", "strategy", "voting"}
# strategy của mô hình mốc phụ thuộc loại bài
DUMMY_STRATEGIES = {"binary": ["auto", "prior", "most_frequent", "stratified", "uniform"],
                    "multiclass": ["auto", "prior", "most_frequent", "stratified", "uniform"],
                    "regression": ["auto", "mean", "median", "quantile"]}


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _max_features_ok(v):
    return v is None or v in ("sqrt", "log2") or (_is_int(v) and v >= 1) or (isinstance(v, float) and 0 < v <= 1)


# Kiểm tra giá trị: tên -> (hàm kiểm tra, mô tả miền hợp lệ)
RULES = {
    "learning_rate": (lambda v: _is_num(v) and v > 0, "số > 0"),
    "epochs": (lambda v: _is_int(v) and v >= 1, "số nguyên >= 1"),
    "batch_size": (lambda v: _is_int(v) and v >= 1, "số nguyên >= 1"),
    "momentum": (lambda v: _is_num(v) and 0 <= v < 1, "số trong [0, 1)"),
    "power_t": (lambda v: _is_num(v) and v > 0, "số > 0"),
    "validation_fraction": (lambda v: _is_num(v) and 0 < v < 1, "số trong (0, 1)"),
    "n_iter_no_change": (lambda v: _is_int(v) and v >= 1, "số nguyên >= 1"),
    "tol": (lambda v: _is_num(v) and v >= 0, "số >= 0"),
    "alpha": (lambda v: _is_num(v) and v >= 0, "số >= 0"),
    "l1_ratio": (lambda v: _is_num(v) and 0 <= v <= 1, "số trong [0, 1]"),
    "random_state": (lambda v: v is None or _is_int(v), "số nguyên hoặc None"),
    "max_depth": (lambda v: v is None or (_is_int(v) and v >= 1), "số nguyên >= 1 hoặc None (không giới hạn)"),
    "min_samples_split": (lambda v: _is_int(v) and v >= 2, "số nguyên >= 2"),
    "min_samples_leaf": (lambda v: _is_int(v) and v >= 1, "số nguyên >= 1"),
    "min_impurity_decrease": (lambda v: _is_num(v) and v >= 0, "số >= 0"),
    "max_features": (_max_features_ok, "None, 'sqrt', 'log2', số nguyên >= 1 hoặc tỷ lệ trong (0, 1]"),
    "n_estimators": (lambda v: _is_int(v) and v >= 1, "số nguyên >= 1"),
    "n_components": (lambda v: _is_int(v) and v >= 1, "số nguyên >= 1"),
    "quantile": (lambda v: _is_num(v) and 0 <= v <= 1, "số trong [0, 1]"),
    "min_df": (lambda v: _is_int(v) and v >= 1, "số nguyên >= 1"),
    "ngram_max": (lambda v: _is_int(v) and v >= 1, "số nguyên >= 1"),
    "agent_max_categories": (lambda v: _is_int(v) and v >= 2, "số nguyên >= 2"),
    "country_max_categories": (lambda v: _is_int(v) and v >= 2, "số nguyên >= 2"),
    "iqr_k": (lambda v: _is_num(v) and v > 0, "số > 0"),
}


def check_value(name, value, choices=None):
    """Lỗi (chuỗi) nếu giá trị không hợp lệ, None nếu hợp lệ."""
    if name in ENUM_PARAMS and choices and value not in choices:
        return f"{name} phải là một trong {choices} (đang là {value!r})"
    rule = RULES.get(name)
    if rule and not rule[0](value):
        return f"{name} phải là {rule[1]} (đang là {value!r})"
    return None


def module(algo):
    return importlib.import_module(f"src.train_{algo}")


def fmt(v):
    if isinstance(v, bool):
        return "có" if v else "KHÔNG"
    return f"{v:.4f}" if isinstance(v, float) else ("" if v is None else str(v))


def params_text(params):
    return ", ".join(f"{k}={v}" for k, v in params.items())


def numeric(d):
    return {k: v for k, v in (d or {}).items() if isinstance(v, (int, float)) and not isinstance(v, bool)}


def metric_help(k):
    if k in METRIC_HELP:
        return METRIC_HELP[k]
    for prefix in ("f1_", "precision_", "recall_"):
        if k.startswith(prefix):
            return f"{prefix[:-1]} của lớp {k[len(prefix):]}"
    return ""


def overfit_note(task, train, val):
    metric = tasks.TASKS[task]["metric"]
    if metric not in train or metric not in val:
        return ""
    t, v = train[metric], val[metric]
    if tasks.higher_is_better(task):
        gap = t - v
        flag = gap > 0.05
    else:
        gap = (v - t) / v if v else 0.0
        flag = gap > 0.2
    if flag:
        return f"=> {metric} trên train tốt hơn hẳn validation (chênh {gap:.3f}): dấu hiệu OVERFIT, thử điều chuẩn mạnh hơn / mô hình đơn giản hơn."
    if tasks.higher_is_better(task) and t < 0.6 and abs(t - v) < 0.02:
        return "=> train và validation đều thấp, gần nhau: có thể UNDERFIT, thử mô hình phức tạp hơn / điều chuẩn yếu hơn."
    return "=> train và validation gần nhau: không thấy dấu hiệu overfit."


def overview(task, meta):
    mod = module(meta["algo"])
    defaults = {k: v[0] for k, v in tasks.prep_params(task, meta["algo"]).items()} | mod.DEFAULTS
    out = [f"RUN {meta['run_id']}   ({meta['created']})", ""]
    out.append("THÔNG SỐ ĐẦU VÀO  (* = khác mặc định)")
    w = max([len(k) for k in meta["params"]] + [10])
    for k, v in meta["params"].items():
        out.append(f"  {k.ljust(w)}  {str(v):<14}{' *' if defaults.get(k, v) != v else ''}")
    out += ["", "KẾT QUẢ HUẤN LUYỆN (đầu ra của lần fit)",
            f"  {'train_seconds'.ljust(w)}  {meta['train_seconds']:.2f} s",
            f"  {'n_train'.ljust(w)}  {meta['n_train']:,} mẫu"]
    fit = meta.get("fit") or {}
    if "epochs_run" in fit:
        state = ("PHÂN KỲ, giảm learning_rate" if fit.get("diverged") else
                 "đã hội tụ (dừng sớm)" if fit.get("converged") else "CHƯA HỘI TỤ, tăng epochs hoặc learning_rate")
        out += [f"  {'epochs'.ljust(w)}  đã chạy {fit['epochs_run']} / tối đa {fit['epochs_max']} epoch  -> {state}",
                f"  {'best_epoch'.ljust(w)}  {fit['best_epoch']}",
                f"  {'loss_train'.ljust(w)}  epoch đầu {fit['loss_train_first']:.4f} -> epoch cuối {fit['loss_train_last']:.4f}"
                + (f"   (loss holdout tốt nhất {fit['loss_holdout_best']:.4f})" if "loss_holdout_best" in fit else ""),
                f"  {'lr_last'.ljust(w)}  {fit['lr_last']:g}"]
    elif meta["algo"] in ("decision_tree", "random_forest", "pca", "dummy"):
        how = {"decision_tree": "dựng cây tham lam theo Gain, dừng theo điều kiện dừng (không có epoch)",
               "random_forest": "dựng nhiều cây độc lập trên các mẫu bootstrap rồi bỏ phiếu (không có epoch)",
               "pca": "tính trực tiếp trị riêng / vector riêng của ma trận hiệp phương sai (không có epoch)",
               "dummy": "chỉ thống kê nhãn trên train (không học từ đặc trưng)"}[meta["algo"]]
        out.append(f"  {'cách học'.ljust(w)}  {how}")
    for k, v in fit.items():
        if k in ("converged", "epochs_run", "epochs_max", "best_epoch", "diverged",
                 "loss_train_first", "loss_train_last", "lr_last", "loss_holdout_best"):
            continue
        out.append(f"  {k.ljust(w)}  {json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else fmt(v)}")
    train, val = numeric(meta.get("train")), numeric(meta.get("val"))
    metric = tasks.TASKS[task]["metric"]
    out += ["", "CHỈ SỐ  (★ = chỉ số chính dùng để xếp hạng; chênh = train − validation)"]
    keys = [metric] + [k for k in list(train) + [k for k in val if k not in train] if k != metric]
    kw = max([len(k) for k in keys] + [8])
    out.append(f"  {'chỉ số'.ljust(kw + 2)}  {'train':>10}  {'validation':>10}  {'chênh':>9}   ý nghĩa")
    for k in keys:
        t, v = train.get(k), val.get(k)
        gap = f"{t - v:+.4f}" if t is not None and v is not None and k not in SKIP_GAP else ""
        arrow = " (↓ tốt)" if k in LOWER_BETTER else ""
        out.append(f"  {(k + (' ★' if k == metric else '')).ljust(kw + 2)}  {fmt(t):>10}  "
                   f"{fmt(v) if v is not None else 'chưa chấm':>10}  {gap:>9}   {metric_help(k)}{arrow}")
    if fit.get("diverged"):
        out += ["", "=> Loss PHÂN KỲ: learning_rate quá lớn (hoặc momentum quá cao). Giảm learning_rate rồi train lại."]
    elif fit.get("converged") is False:
        out += ["", "=> Mô hình CHƯA HỘI TỤ: chạy hết epochs mà loss vẫn còn giảm, chỉ số chưa phản ánh đúng khả năng "
                    "của mô hình. Tăng epochs hoặc learning_rate (hoặc tăng tol) rồi train lại trước khi so sánh."]
    elif val:
        out += ["", overfit_note(task, train, val)]
    if meta.get("warnings"):
        out += ["", "CẢNH BÁO KHI TRAIN"] + [f"  ! {m}" for m in meta["warnings"]]
    return "\n".join(out)


def confusion_text(meta):
    out = []
    for split in ("train", "val"):
        m = meta.get(split) or {}
        if "confusion" not in m:
            continue
        labels, cm = [str(x) for x in m["labels"]], m["confusion"]
        w = max(len(x) for x in labels + ["thật \\ đoán"]) + 2
        out += [f"{'TRAIN' if split == 'train' else 'VALIDATION'}  (hàng = nhãn thật, cột = nhãn đoán)",
                "thật \\ đoán".ljust(w) + "".join(x.rjust(12) for x in labels) + "     | % theo hàng"]
        for lab, row in zip(labels, cm):
            total = sum(row) or 1
            out.append(lab.ljust(w) + "".join(f"{c:>12,}" for c in row) + "     | "
                       + "  ".join(f"{c / total:6.1%}" for c in row))
        out.append("")
    return "\n".join(out) or "Không có ma trận nhầm lẫn (bài hồi quy / PCA, hoặc run chưa được chấm)."


class TrainApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Train và validation" + (f"  [smoke: {config.MODEL_DIR}]" if tasks.is_smoke() else ""))
        self.geometry("1500x940")
        self.jobs = queue.Queue()
        self.busy = False
        self.param_vars, self.param_choices, self.param_widgets = {}, {}, {}
        self.action_buttons = []
        self._build()
        self.on_task()
        self._poll_id = self.after(100, self.poll)

    def _build(self):
        top = ttk.Frame(self, padding=8)
        top.pack(fill="x")
        ttk.Label(top, text="Bài").pack(side="left")
        self.task_box = ttk.Combobox(top, state="readonly", width=42,
                                     values=[f"{t}. {s['name']}" for t, s in tasks.TASKS.items()])
        self.task_box.current(0)
        self.task_box.bind("<<ComboboxSelected>>", lambda e: self.on_task())
        self.task_box.pack(side="left", padx=(4, 16))
        ttk.Label(top, text="Thuật toán").pack(side="left")
        self.algo_var = tk.StringVar()
        self.algo_box = ttk.Combobox(top, textvariable=self.algo_var, state="readonly", width=22)
        self.algo_box.bind("<<ComboboxSelected>>", lambda e: self.on_algo())
        self.algo_box.pack(side="left", padx=(4, 16))
        self.metric_label = ttk.Label(top)
        self.metric_label.pack(side="left")

        self.dep_label = tk.Label(self, anchor="w", fg="#b00020", justify="left")
        self.dep_label.pack(fill="x", padx=8)
        self.algo_doc = ttk.Label(self, foreground="#555", padding=(8, 0))
        self.algo_doc.pack(fill="x")

        params = ttk.Frame(self, padding=(8, 2))
        params.pack(fill="x")
        self.prep_frame = ttk.LabelFrame(params, text="Tiền xử lý", padding=6)
        self.prep_frame.pack(side="left", fill="y", padx=(0, 8))
        self.core_frame = ttk.LabelFrame(params, text="Tham số theo tài liệu", padding=6)
        self.core_frame.pack(side="left", fill="y", padx=(0, 8))
        self.ext_frame = ttk.LabelFrame(params, text="Tham số mở rộng (tùy chọn)", padding=6)
        self.ext_frame.pack(side="left", fill="both", expand=True)
        self.hint = ttk.Label(self, foreground="#555", padding=(8, 2),
                              text="Rê chuột lên tên tham số để xem giải thích và miền giá trị hợp lệ. Ô xám là tham số "
                                   "không có tác dụng với lựa chọn hiện tại. Các bước của thuật toán: tab "
                                   "\"Thuật toán: các bước\".")
        self.hint.pack(fill="x")

        bar = ttk.Frame(self, padding=(8, 2))
        bar.pack(fill="x")
        for text, cmd in [("Train", lambda: self.train(False)), ("Train + Validation", lambda: self.train(True)),
                          ("Chạy cả lưới + Validation", self.train_grid)]:
            b = ttk.Button(bar, text=text, command=cmd)
            b.pack(side="left", padx=(0, 6))
            self.action_buttons.append(b)
        ttk.Button(bar, text="Khôi phục mặc định", command=self.on_algo).pack(side="left", padx=(0, 12))
        ttk.Label(bar, text="Lưới:").pack(side="left")
        self.grid_var = tk.StringVar()
        grid_entry = ttk.Entry(bar, textvariable=self.grid_var, width=70)
        grid_entry.pack(side="left", padx=4)
        Tooltip(grid_entry, "Dạng dict Python: {'tên tham số': [giá trị 1, giá trị 2, ...]}. Tham số không có "
                            "trong lưới lấy giá trị đang đặt ở trên. Mặc định lấy từ config.GRIDS.")
        self.grid_count = ttk.Label(bar, foreground="#555")
        self.grid_count.pack(side="left")
        self.grid_var.trace_add("write", lambda *a: self.update_grid_count())
        self.progress = ttk.Progressbar(bar, mode="indeterminate", length=160)
        self.progress.pack(side="right")

        self.status = tk.StringVar(value="Sẵn sàng")
        ttk.Label(self, textvariable=self.status, anchor="w", relief="sunken", padding=4).pack(side="bottom", fill="x")

        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True, padx=8, pady=6)
        nb.add(self._build_runs_tab(nb), text="Run của bài (train + validation)")
        nb.add(self._build_final_tab(nb), text="Mô hình đã chốt")
        frame, self.theory_text = self._text(nb)
        nb.add(frame, text="Thuật toán: các bước")

    def _text(self, parent):
        frame = ttk.Frame(parent)
        text = tk.Text(frame, font=("Consolas", 9), wrap="none")
        ys = ttk.Scrollbar(frame, orient="vertical", command=text.yview)
        xs = ttk.Scrollbar(frame, orient="horizontal", command=text.xview)
        text.configure(yscrollcommand=ys.set, xscrollcommand=xs.set)
        ys.pack(side="right", fill="y")
        xs.pack(side="bottom", fill="x")
        text.pack(fill="both", expand=True)
        return frame, text

    def _build_runs_tab(self, nb):
        tab = ttk.Frame(nb)
        pane = ttk.PanedWindow(tab, orient="vertical")
        pane.pack(fill="both", expand=True)

        upper = ttk.Frame(pane)
        btns = ttk.Frame(upper, padding=(0, 4))
        btns.pack(side="bottom", fill="x")
        frame, self.runs_tree = make_tree(upper, ["run_id"], height=9)
        frame.pack(fill="both", expand=True)
        self.runs_tree.bind("<<TreeviewSelect>>", lambda e: self.show_run())
        for text, cmd in [("Chấm validation các run chưa chấm", self.validate_pending),
                          ("Chốt run tốt nhất của mỗi thuật toán", self.finalize_best),
                          ("Ghi docs/validation_summary.md", self.write_summary)]:
            b = ttk.Button(btns, text=text, command=cmd)
            b.pack(side="left", padx=(0, 6))
            self.action_buttons.append(b)
        pane.add(upper, weight=2)

        lower = ttk.Frame(pane)
        row = ttk.Frame(lower, padding=(0, 4))
        row.pack(fill="x")
        ttk.Label(row, text="Run đang chọn - tên khi chốt").pack(side="left")
        self.name_var = tk.StringVar()
        name_entry = ttk.Entry(row, textvariable=self.name_var, width=24)
        name_entry.pack(side="left", padx=4)
        Tooltip(name_entry, "Tên trùng thuật toán chính của bài (ví dụ 'logistic' cho xac_suat_huy) là mô hình chính mà ứng "
                            "dụng và test dùng; tên khác là mô hình đối chứng.")
        for text, cmd in [("Chốt mô hình", self.finalize_selected), ("Xóa run", self.delete_selected),
                          ("Nạp thông số của run này lên trên", self.load_params)]:
            b = ttk.Button(row, text=text, command=cmd)
            b.pack(side="left", padx=(4, 0))
            self.action_buttons.append(b)
        detail = ttk.Notebook(lower)
        detail.pack(fill="both", expand=True)
        for attr, title in [("overview_text", "Tổng quan: thông số, kết quả train, chỉ số"),
                            ("confusion_text", "Ma trận nhầm lẫn"), ("desc_text", "Diễn giải mô hình"),
                            ("raw_text", "Dữ liệu gốc (JSON)")]:
            frame, text = self._text(detail)
            setattr(self, attr, text)
            detail.add(frame, text=title)
            if attr == "overview_text":
                detail.add(self._build_loss_tab(detail), text="Biểu đồ loss theo epoch")
        pane.add(lower, weight=3)
        return tab

    def _build_loss_tab(self, parent):
        frame = ttk.Frame(parent)
        self.loss_fig = Figure(figsize=(9, 3.6), dpi=90)
        self.loss_canvas = FigureCanvasTkAgg(self.loss_fig, master=frame)
        NavigationToolbar2Tk(self.loss_canvas, frame).update()
        self.loss_canvas.get_tk_widget().pack(fill="both", expand=True)
        return frame

    def draw_loss(self, meta):
        fig = self.loss_fig
        fig.clear()
        h = (meta or {}).get("history")
        if not h:
            fig.text(0.5, 0.5, "Run này không train theo epoch (Decision Tree, Random Forest, PCA, Dummy)"
                     if meta else "Chọn một run", ha="center", va="center")
            self.loss_canvas.draw_idle()
            return
        ax = fig.add_subplot(1, 2, 1)
        ax.plot(h["epoch"], h["loss_train"], label="loss train")
        if "loss_holdout" in h:
            ax.plot(h["epoch"][:len(h["loss_holdout"])], h["loss_holdout"], label="loss holdout (tách từ train)")
        ax.plot(h["epoch"], h["objective"], ":", color="gray", label="hàm mục tiêu (có điều chuẩn)")
        best = (meta.get("fit") or {}).get("best_epoch")
        if best:
            ax.axvline(best, color="green", ls="--", lw=0.8, label=f"epoch tốt nhất ({best})")
        ax.set(xlabel="epoch", ylabel="loss", title="Loss theo epoch")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        ax2 = fig.add_subplot(1, 2, 2)
        ax2.plot(h["epoch"], h["lr"], color="tab:orange")
        ax2.set(xlabel="epoch", ylabel="learning rate", title="Learning rate theo epoch")
        ax2.grid(alpha=0.3)
        fig.tight_layout()
        self.loss_canvas.draw_idle()

    def _build_final_tab(self, nb):
        tab = ttk.Frame(nb, padding=4)
        cols = ["bai", "ten", "chinh", "run", "params", "val_chi_so_chinh"]
        frame, self.final_tree = make_tree(tab, cols, height=20)
        for c, w in zip(cols, [80, 160, 60, 260, 700, 130]):
            self.final_tree.heading(c, text=c)
            self.final_tree.column(c, width=w, anchor="w")
        frame.pack(fill="both", expand=True)
        self.missing_label = ttk.Label(tab, padding=(0, 6))
        self.missing_label.pack(fill="x")
        return tab

    @property
    def task(self):
        return self.task_box.get().split(".")[0]

    def on_task(self):
        spec = tasks.TASKS[self.task]
        main = config.MAIN_ALGO[self.task]
        self.algo_box["values"] = spec["algos"]
        self.algo_var.set(main if main in spec["algos"] else spec["algos"][0])
        better = "càng cao càng tốt" if tasks.higher_is_better(self.task) else "càng thấp càng tốt"
        self.metric_label.config(text=f"Chỉ số chính: {spec['metric']} ({better}); thuật toán chính: {main}")
        self.on_algo()
        self.refresh()

    def _param_widgets(self, frame, spec, per_row):
        """spec: {tên: (mặc định, danh sách gợi ý, giải thích)}. Tham số trong ENUM_PARAMS chỉ chọn trong danh sách."""
        for w in frame.winfo_children():
            w.destroy()
        for i, (name, (default, choices, helptext)) in enumerate(spec.items()):
            r, c = i // per_row, (i % per_row) * 2
            label = ttk.Label(frame, text=name + " ⓘ")
            label.grid(row=r, column=c, sticky="e", padx=(8, 4), pady=2)
            tip = [helptext] if helptext else []
            if name in RULES:
                tip.append(f"Giá trị hợp lệ: {RULES[name][1]}")
            if name in DEPENDS:
                tip.append(f"Lưu ý: {DEPENDS[name][2]}")
            tip.append(f"Mặc định: {default}")
            Tooltip(label, "\n".join(tip))
            if isinstance(default, bool):
                var = tk.BooleanVar(value=default)
                w = ttk.Checkbutton(frame, variable=var)
            else:
                var = tk.StringVar(value=str(default))
                if choices:
                    values = list(dict.fromkeys(list(choices) + ([] if name in ENUM_PARAMS else [default])))
                    w = ttk.Combobox(frame, textvariable=var, width=13, values=[str(x) for x in values],
                                     state="readonly" if name in ENUM_PARAMS else "normal")
                else:
                    w = ttk.Entry(frame, textvariable=var, width=15)
            w.grid(row=r, column=c + 1, sticky="w")
            self.param_vars[name] = (var, default)
            self.param_choices[name] = list(choices) if choices else None
            self.param_widgets[name] = (label, w)
        if not spec:
            ttk.Label(frame, text="(không có)", foreground="#777").grid(row=0, column=0, sticky="w")

    def _value(self, name):
        val = self.param_vars[name][0].get()
        return runs._parse_value(val.strip()) if isinstance(val, str) else val

    def _wire_dependencies(self):
        """Làm xám tham số không có tác dụng với lựa chọn hiện tại (ví dụ power_t khi lr_schedule khác invscaling)."""
        for name, (ctrl, cond, _) in DEPENDS.items():
            if name not in self.param_vars or ctrl not in self.param_vars:
                continue

            def update(*_, name=name, ctrl=ctrl, cond=cond):
                active = cond(self._value(ctrl))
                label, w = self.param_widgets[name]
                label.config(foreground="" if active else "#999")
                if isinstance(w, ttk.Combobox):
                    w.config(state=("readonly" if name in ENUM_PARAMS else "normal") if active else "disabled")
                else:
                    w.config(state="normal" if active else "disabled")

            self.param_vars[ctrl][0].trace_add("write", update)
            update()

    def on_algo(self):
        algo, task = self.algo_var.get(), self.task
        mod = module(algo)
        self.param_vars, self.param_choices, self.param_widgets = {}, {}, {}
        doc = (mod.__doc__ or "").strip()
        self.algo_doc.config(text=doc.splitlines()[0] if doc else "")
        self.theory_text.delete("1.0", "end")
        self.theory_text.insert("1.0", f"src/train_{algo}.py\n\n{doc}")
        self._param_widgets(self.prep_frame, tasks.prep_params(task, algo), 1)
        help_ = getattr(mod, "HELP", {})
        choices = dict(mod.CHOICES)
        if algo == "dummy":
            kind = tasks.TASKS[task]["kind"]
            choices["strategy"] = DUMMY_STRATEGIES[kind] + (["ratio"] if task.startswith("du_bao_phong") else [])
        spec = {k: (v, choices.get(k), help_.get(k, "")) for k, v in mod.DEFAULTS.items()}
        core = [k for k in CORE_PARAMS.get(algo, []) if k in spec]
        self._param_widgets(self.core_frame, {k: spec[k] for k in core}, 1)
        self._param_widgets(self.ext_frame, {k: v for k, v in spec.items() if k not in core}, 3)
        self._wire_dependencies()
        self.grid_var.set(repr(config.grid_for(algo, task)))

    def parse_grid(self):
        grid = ast.literal_eval(self.grid_var.get().strip() or "{}")
        if not isinstance(grid, dict) or not all(isinstance(v, list) and v for v in grid.values()):
            raise ValueError("Lưới phải là dict {'tham số': [giá trị, ...]} (mỗi danh sách có ít nhất 1 giá trị)")
        unknown = set(grid) - set(self.param_vars)
        if unknown:
            raise ValueError(f"Lưới có tham số không thuộc thuật toán này: {sorted(unknown)}")
        for k, values in grid.items():
            for v in values:
                err = check_value(k, v, self.param_choices.get(k))
                if err:
                    raise ValueError(f"Lưới: {err}")
        return grid

    def update_grid_count(self):
        try:
            self.grid_count.config(text=f"{len(runs.param_grid(self.parse_grid()))} bộ", foreground="#555")
        except Exception as e:
            self.grid_count.config(text=str(e)[:90], foreground="#b00020")

    def params(self):
        """Đọc giá trị các ô, kiểm tra miền hợp lệ; báo mọi lỗi một lần."""
        out, errors = {}, []
        for k in self.param_vars:
            out[k] = self._value(k)
            err = check_value(k, out[k], self.param_choices.get(k))
            if err:
                errors.append(err)
        if errors:
            raise ValueError("\n".join(errors))
        return out

    def load_params(self):
        run_id = self.selected_run()
        if not run_id:
            return
        meta = runs.load_meta(self.task, run_id)
        if meta["algo"] != self.algo_var.get():
            self.algo_var.set(meta["algo"])
            self.on_algo()
        for k, v in meta["params"].items():
            if k in self.param_vars:
                self.param_vars[k][0].set(v if isinstance(v, bool) else str(v))
        self.status.set(f"Đã nạp thông số của {run_id}")

    def dependency(self):
        task = self.task
        dep = runs.depends_on(task)
        if dep is None:
            return True, ""
        if not runs.has_final(dep, config.MAIN_ALGO[dep]):
            return False, (f"{task} cần mô hình chính {dep} ({config.MAIN_ALGO[dep]}) đã chốt. "
                           f"Hãy train, validate và chốt {dep} trước.")
        current = runs.dependency(task)
        stale = [m for m in runs.list_runs(task) if m.get("depends_on") != current]
        if stale:
            return True, (f"Cảnh báo: {len(stale)} run của {task} được train với bản {dep} cũ "
                          f"(trước lần chốt {dep} hiện tại). Nên train lại trước khi chốt.")
        return True, ""

    def run_bg(self, label, fn):
        if self.busy:
            return
        self.busy = True
        self.set_buttons("disabled")
        self.status.set(label + "...")
        self.progress.start(12)

        def work():
            try:
                self.jobs.put(("done", fn()))
            except Exception as e:
                self.jobs.put(("error", f"{type(e).__name__}: {e}"))

        threading.Thread(target=work, daemon=True).start()

    def say(self, text):
        self.jobs.put(("msg", text))

    def poll(self):
        try:
            while True:
                kind, val = self.jobs.get_nowait()
                if kind == "msg":
                    self.status.set(val)
                    continue
                self.busy = False
                self.progress.stop()
                self.progress["value"] = 0
                self.set_buttons("normal")
                select = None
                if kind == "error":
                    self.status.set("Lỗi: " + val)
                    messagebox.showerror("Lỗi", val)
                else:
                    msg, select = val if isinstance(val, tuple) else (val, None)
                    self.status.set(msg or "Xong")
                self.refresh(select)
        except queue.Empty:
            pass
        self._poll_id = self.after(100, self.poll)

    def destroy(self):
        self.after_cancel(self._poll_id)
        super().destroy()

    def set_buttons(self, state):
        for b in self.action_buttons:
            b.config(state=state)
        if state == "normal":
            self.refresh_states()

    def refresh_states(self):
        ok, msg = self.dependency()
        self.dep_label.config(text=msg, fg="#b00020" if not ok else "#b26a00")
        for b in self.action_buttons[:3]:
            b.config(state="normal" if ok and not self.busy else "disabled")

    def train_one(self, task, algo, params, do_validate):
        t = time.perf_counter()
        run_id = module(algo).train(task, **params)
        meta = runs.load_meta(task, run_id)
        metric = tasks.TASKS[task]["metric"]
        msg = f"Đã train {run_id} ({time.perf_counter() - t:.1f}s). Train {metric} = {meta['train'].get(metric, 0):.4f}"
        if do_validate:
            msg += f", validation {metric} = {validate.validate(task, run_id)[metric]:.4f}"
        fit_ = meta["fit"]
        if "epochs_run" in fit_:
            msg += f", {fit_['epochs_run']} epoch" + (" (PHÂN KỲ)" if fit_.get("diverged") else
                                                       "" if fit_.get("converged") else " (CHƯA HỘI TỤ)")
        return msg, run_id

    def checked(self, fn):
        try:
            return fn()
        except (ValueError, SyntaxError) as e:
            messagebox.showerror("Thông số sai", str(e))
            return None

    def train(self, do_validate):
        task, algo, params = self.task, self.algo_var.get(), self.checked(self.params)
        if params is None:
            return
        def work():
            path = log_run.log_dir(task) / f"train__{algo}__{log_run.stamp()}.log"
            with log_run.session(path, f"NHẬT KÝ TRAIN{' + VALIDATION' if do_validate else ''}  |  bài {task}  |  "
                                       f"thuật toán {algo}  |  1 bộ tham số"):
                return self.train_one(task, algo, params, do_validate)

        self.run_bg(f"Đang train {task} {algo}", work)

    def train_grid(self):
        task, algo = self.task, self.algo_var.get()
        params, grid = self.checked(self.params), self.checked(self.parse_grid)
        if params is None or grid is None:
            return
        combos = runs.param_grid(grid)

        def work():
            path = log_run.log_dir(task) / f"train__{algo}__{log_run.stamp()}.log"
            with log_run.session(path, f"NHẬT KÝ TRAIN + VALIDATION  |  bài {task}  |  thuật toán {algo}  |  "
                                       f"lưới {len(combos)} bộ tham số"):
                for i, combo in enumerate(combos):
                    self.say(f"Lưới {i + 1}/{len(combos)}: {combo}")
                    self.train_one(task, algo, {**params, **combo}, True)
            best = validate.leaderboard(task).run_id.iloc[0]
            return f"Đã train và chấm {len(combos)} bộ thông số của {algo}; đang chọn run tốt nhất của bài", best

        self.run_bg("Đang chạy lưới", work)

    def validate_pending(self):
        task = self.task
        pending = [m["run_id"] for m in runs.list_runs(task) if "val" not in m]

        def work():
            validate.validate_many(task, pending)
            return f"Đã chấm {len(pending)} run"

        self.run_bg("Đang chấm validation", work)

    def finalize_best(self):
        task = self.task
        if not self.dependency()[0]:
            return
        self.run_bg("Đang chốt", lambda: "Đã chốt: " + ("; ".join(
            f"{n} <- {r}" for n, r in finalize_best(task)) or "chưa có run nào được chấm"))

    def write_summary(self):
        self.run_bg("Đang ghi", lambda: f"Đã ghi {validate.write_summary()}")

    def selected_run(self):
        sel = self.runs_tree.selection()
        return sel[0] if sel else None

    def finalize_selected(self):
        task, run_id, name = self.task, self.selected_run(), self.name_var.get().strip()
        if not run_id or not name:
            messagebox.showinfo("Chốt mô hình", "Hãy chọn một run trong bảng và nhập tên.")
            return
        if "val" not in runs.load_meta(task, run_id):
            messagebox.showinfo("Chưa chấm", "Cần chấm validation trước khi chốt.")
            return
        if not self.dependency()[0]:
            return
        self.run_bg(f"Đang chốt {run_id}", lambda: f"Đã chốt {task}__{finalize(task, run_id, name)} <- {run_id}")

    def delete_selected(self):
        run_id = self.selected_run()
        if run_id and messagebox.askyesno("Xóa run", f"Xóa {run_id}?"):
            runs.delete_run(self.task, run_id)
            self.status.set(f"Đã xóa {run_id}")
            self.refresh()

    def refresh(self, select=None):
        self.refresh_runs(select)
        self.refresh_final()
        if not self.busy:
            self.refresh_states()

    def refresh_runs(self, select=None):
        task = self.task
        metric = tasks.TASKS[task]["metric"]
        previous = select or self.selected_run()
        all_runs = runs.list_runs(task)
        extra = []
        for m in all_runs:
            for k in numeric(m.get("val")):
                if k != metric and k not in extra and k not in ("n", "threshold"):
                    extra.append(k)
        cols = ["run_id", "algo", f"val_{metric}", f"train_{metric}", "chenh", "epochs", "hoi_tu", "giay",
                *[f"val_{k}" for k in extra], "params", "canh_bao", "created"]
        tree = self.runs_tree
        tree.delete(*tree.get_children())
        tree["columns"] = cols
        widths = {"run_id": 250, "params": 520, "created": 140, "algo": 110, "canh_bao": 260, "hoi_tu": 60,
                  "epochs": 60, "giay": 60, "chenh": 70}
        for c in cols:
            tree.heading(c, text=c + (" ★" if c == f"val_{metric}" else ""))
            tree.column(c, width=widths.get(c, 95), anchor="w", stretch=False)
        sign = -1 if tasks.higher_is_better(task) else 1
        order = sorted(all_runs, key=lambda m: (m.get("val") is None, sign * (m.get("val") or {}).get(metric, 0)))
        for m in order:
            val, train, fit_ = m.get("val") or {}, m.get("train") or {}, m.get("fit") or {}
            t, v = train.get(metric), val.get(metric)
            tree.insert("", "end", iid=m["run_id"], values=[
                m["run_id"], m["algo"], fmt(v) if val else "chưa chấm", fmt(t),
                f"{t - v:+.4f}" if t is not None and v is not None else "",
                fit_.get("epochs_run", ""),
                "PHÂN KỲ" if fit_.get("diverged") else fmt(fit_["converged"]) if "converged" in fit_ else "",
                f"{m['train_seconds']:.2f}",
                *[fmt(val.get(k)) for k in extra], params_text(m["params"]), "; ".join(m.get("warnings") or []),
                m["created"]])
        if not (previous and tree.exists(previous)) and order:
            previous = order[0]["run_id"]
        if previous:
            tree.selection_set(previous)
            tree.see(previous)
        self.show_run()

    def show_run(self):
        run_id = self.selected_run()
        for text in (self.overview_text, self.confusion_text, self.desc_text, self.raw_text):
            text.delete("1.0", "end")
        if not run_id:
            self.name_var.set("")
            self.overview_text.insert("1.0", "Chọn một run trong bảng để xem chi tiết.")
            self.draw_loss(None)
            return
        meta = runs.load_meta(self.task, run_id)
        self.draw_loss(meta)
        self.overview_text.insert("1.0", overview(self.task, meta))
        self.confusion_text.insert("1.0", confusion_text(meta))
        self.raw_text.insert("1.0", json.dumps(meta, ensure_ascii=False, indent=1))
        alt = meta["params"].get("changeable", config.USE_CHANGEABLE) != config.USE_CHANGEABLE
        self.name_var.set(meta["algo"] + ("_alt" if alt else ""))
        try:
            desc = interpret.describe(self.task, meta["algo"], runs.load_model(self.task, run_id))
        except Exception as e:
            desc = f"Không diễn giải được: {e}"
        self.desc_text.insert("1.0", plain(desc) if desc else "Không có diễn giải cho thuật toán này.")

    def refresh_final(self):
        tree = self.final_tree
        tree.delete(*tree.get_children())
        for t, n in runs.list_final():
            m = runs.load_final_meta(t, n)
            tree.insert("", "end", values=[t, n, "có" if n == config.MAIN_ALGO[t] else "", m["source_run"],
                                           params_text(m["params"]),
                                           fmt((m.get("val") or {}).get(tasks.TASKS[t]["metric"]))])
        missing = [f"{t}__{a}" for t, a in config.MAIN_ALGO.items() if not runs.has_final(t, a)]
        self.missing_label.config(text="Đủ mô hình chính. Chạy tập test một lần duy nhất bằng: python -m src.test"
                                  if not missing else "Còn thiếu mô hình chính: " + ", ".join(missing))


def main():
    enable_dpi()
    TrainApp().mainloop()


if __name__ == "__main__":
    main()
