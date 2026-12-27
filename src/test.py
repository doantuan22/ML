"""Chạy MỘT LẦN các mô hình đã chốt (models/final) trên tập test: chỉ số, biểu đồ, diễn giải, đánh giá cả chuỗi.
Kết quả: docs/results_summary.md, models/final/test_metrics.json, reports/figures/test_*.png.
Chạy: python -m src.test [--force]"""
import argparse
import json
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.calibration import CalibrationDisplay
from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay

from src import config, interpret, metrics, log_run, runs, tasks
from src.config import MAIN_ALGO, TIMING_CLASSES
from src.train_decision_tree import plot_tree
from src.report_utils import md_table, plt
from src.revenue import money_at_risk


def figure_dir():
    d = (config.MODEL_DIR / "figures") if tasks.is_smoke() else config.FIG_DIR
    d.mkdir(parents=True, exist_ok=True)
    return d


def save(fig, name):
    fig.tight_layout()
    fig.savefig(figure_dir() / f"test_{name}.png", dpi=150)
    plt.close(fig)
    log_run.get().step(f"Lưu hình {figure_dir() / f'test_{name}.png'}")


def evaluate_finals():
    results = {}
    for task in tasks.TASKS:
        finals = runs.list_final(task)
        if not finals:
            continue
        log = log_run.get()
        log.section(f"TEST - bài {task} ({tasks.TASKS[task]['name']}), chỉ số chính {tasks.TASKS[task]['metric']}")
        with log.block("Đọc tập test (các dòng có split = 'test'; lần đầu tiên được dùng)"):
            X, y = tasks.load(task, "test")
            from src.log_run.lan_train import describe_data, describe_labels
            log.line(f"X: {describe_data(X)}")
            log.line(f"y: {describe_labels(task, y)}")
        results[task] = {}
        for _, name in finals:
            model, meta = runs.load_final(task, name), runs.load_final_meta(task, name)
            log.step(f"Mô hình đã chốt '{name}'" + (" (CHÍNH)" if name == MAIN_ALGO[task] else " (đối chứng)")
                     + f": thuật toán {meta['algo']}, run nguồn {meta['source_run']}")
            log.kv(meta["params"])
            m = metrics.score(task, model, X, y)
            log.metrics(m, "  Chỉ số trên tập test:")
            if meta.get("val"):
                mk = tasks.TASKS[task]["metric"]
                log.line(f"  So với validation: {mk} validation = {meta['val'].get(mk)}, test = {m.get(mk)}")
            if task == "review_khan" and "threshold" in meta:
                m["at_threshold"] = metrics.binary_metrics(y, model.predict_proba(X)[:, 1], meta["threshold"])
                m["threshold"] = meta["threshold"]
                log.metrics(m["at_threshold"], f"  Tại ngưỡng khẩn {meta['threshold']:.6g} (chọn trên validation):")
            if task.startswith("du_bao_phong"):
                runs.update_final_meta(task, name, mae=m["mae"], mae_source="test")
            results[task][name] = {"algo": meta["algo"], "params": meta["params"], "main": name == MAIN_ALGO[task],
                                   "val": meta.get("val"), "test": m}
            if meta.get("calibrated") and (runs.runs_dir(task) / f"{meta['source_run']}.pkl").exists():
                raw = runs.load_model(task, meta["source_run"])
                results[task][name + "_chua_hieu_chinh"] = {**results[task][name], "main": False,
                                                            "test": metrics.score(task, raw, X, y)}
    return results


def chain_evaluation(top=0.10, n_random=200):
    """Tổng tiền thực sự mất (hủy sát ngày / no-show, không Non Refund) nằm trong top 10% danh sách test xac_suat_huy,
    xếp theo: tiền có thể mất (xac_suat_huy × thoi_diem_huy), P(hủy), P(hủy) × giá trị, ngẫu nhiên."""
    rows = tasks.rows("xac_suat_huy", "test")
    X, _ = tasks.load("xac_suat_huy", "test")
    p_cancel = runs.load_final("xac_suat_huy", MAIN_ALGO["xac_suat_huy"]).predict_proba(X)[:, 1]
    thoi_diem_huy = runs.load_final("thoi_diem_huy", MAIN_ALGO["thoi_diem_huy"])
    p_late = metrics.ordered_proba(thoi_diem_huy, X, TIMING_CLASSES)[:, TIMING_CLASSES.index("Sat_ngay")]
    value, _, at_risk = money_at_risk(p_cancel, p_late, rows.adr, rows.total_nights, rows.deposit_type)
    lost = np.where((rows.cancel_timing.to_numpy() == "Sat_ngay") & (rows.deposit_type.to_numpy() != "Non Refund"),
                    value, 0.0)
    n_top = int(np.ceil(top * len(rows)))

    def captured(score):
        return float(lost[np.argsort(-np.asarray(score), kind="stable")[:n_top]].sum() / lost.sum())

    rng = np.random.default_rng(42)
    rand = [captured(rng.random(len(rows))) for _ in range(n_random)]
    return {"n_test": len(rows), "n_top": n_top, "total_lost": float(lost.sum()),
            "money_at_risk": captured(at_risk), "p_cancel": captured(p_cancel),
            "p_cancel_x_value": captured(p_cancel * value),
            "random_mean": float(np.mean(rand)), "random_std": float(np.std(rand))}


def make_figures():
    def finals(task):
        return [n for _, n in runs.list_final(task)]

    X1, y1 = tasks.load("xac_suat_huy", "test")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    for n in finals("xac_suat_huy"):
        p = runs.load_final("xac_suat_huy", n).predict_proba(X1)[:, 1]
        RocCurveDisplay.from_predictions(y1, p, name=n, ax=ax[0])
        PrecisionRecallDisplay.from_predictions(y1, p, name=n, ax=ax[1])
    ax[0].set_title("xac_suat_huy ROC (test)")
    ax[1].set_title("xac_suat_huy Precision-Recall (test)")
    save(fig, "xac_suat_huy_roc_pr")

    main1 = runs.load_final("xac_suat_huy", MAIN_ALGO["xac_suat_huy"])
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay.from_predictions(y1, (main1.predict_proba(X1)[:, 1] >= 0.5).astype(int),
                                            display_labels=["Không hủy", "Hủy"], ax=ax, colorbar=False)
    ax.set_title(f"xac_suat_huy {MAIN_ALGO['xac_suat_huy']}, ngưỡng 0,5")
    save(fig, "xac_suat_huy_confusion")

    fig, ax = plt.subplots(figsize=(5.5, 5))
    for n in finals("xac_suat_huy"):
        if not n.startswith("dummy"):
            CalibrationDisplay.from_predictions(y1, runs.load_final("xac_suat_huy", n).predict_proba(X1)[:, 1], n_bins=10,
                                                strategy="uniform", name=n, ax=ax)
    ax.set_title("xac_suat_huy biểu đồ hiệu chỉnh (test)")
    save(fig, "xac_suat_huy_calibration")

    X2, y2 = tasks.load("thoi_diem_huy", "test")
    names2 = [n for n in finals("thoi_diem_huy") if not n.startswith("dummy")]
    fig, axes = plt.subplots(1, len(names2), figsize=(5.5 * len(names2), 4.5), squeeze=False)
    for ax, n in zip(axes[0], names2):
        pred = runs.load_final("thoi_diem_huy", n).predict(X2)
        ConfusionMatrixDisplay.from_predictions(y2, pred, labels=TIMING_CLASSES, normalize="true", ax=ax,
                                                colorbar=False, values_format=".2f")
        ax.set_title(f"thoi_diem_huy {n} (chuẩn hóa theo hàng)")
    save(fig, "thoi_diem_huy_confusion")

    main2 = runs.load_final("thoi_diem_huy", MAIN_ALGO["thoi_diem_huy"])
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, c in zip(axes, TIMING_CLASSES):
        pc = metrics.ordered_proba(main2, X2, TIMING_CLASSES)[:, TIMING_CLASSES.index(c)]
        CalibrationDisplay.from_predictions((y2 == c).astype(int), pc, n_bins=10, strategy="uniform", ax=ax, name=c)
        ax.set_title(f"thoi_diem_huy hiệu chỉnh lớp {c}")
    save(fig, "thoi_diem_huy_calibration")

    for task in ("luat_rui_ro_huy", "luat_chu_de"):
        if MAIN_ALGO[task] == "decision_tree" and runs.has_final(task, MAIN_ALGO[task]):
            pipe = interpret.unwrap(runs.load_final(task, MAIN_ALGO[task]))
            names = list(interpret.feature_names(pipe, task))
            labels = ["Không hủy", "Hủy"] if task == "luat_rui_ro_huy" else ["Không khẩn", "Khẩn"]
            fig, ax = plt.subplots(figsize=(22, 9))
            plot_tree(pipe.named_steps["model"], feature_names=names, class_names=labels, filled=True,
                      proportion=True, impurity=False, fontsize=7, ax=ax)
            save(fig, f"{task.lower()}_tree")

    night = tasks.nightly()
    nt = night[night.split == "test"]
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    for ax, (h, g) in zip(axes, nt.groupby("hotel")):
        ax.plot(g.night, g.occupied_rooms, color="black", lw=1.2, label="thực tế")
        for k in config.HORIZONS:
            t = f"du_bao_phong_k{k}"
            if runs.has_final(t, MAIN_ALGO[t]):
                ax.plot(g.night, runs.load_final(t, MAIN_ALGO[t]).predict(g), lw=0.9, label=f"{t} {MAIN_ALGO[t]}")
        ax.set(title=f"du_bao_phong {h}: thực tế và dự báo trên 6 tháng test", ylabel="phòng có khách")
        ax.legend(fontsize=7, ncol=4)
    save(fig, "du_bao_phong_forecast")

    X5, y5 = tasks.load("review_khan", "test")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    for n in finals("review_khan"):
        PrecisionRecallDisplay.from_predictions(y5, runs.load_final("review_khan", n).predict_proba(X5)[:, 1], name=n,
                                                ax=ax[0])
    ax[0].set_title("review_khan Precision-Recall (test)")
    review_khan = runs.load_final("review_khan", MAIN_ALGO["review_khan"])
    meta5 = runs.load_final_meta("review_khan", MAIN_ALGO["review_khan"])
    ConfusionMatrixDisplay.from_predictions(y5, (review_khan.predict_proba(X5)[:, 1] >= meta5["threshold"]).astype(int),
                                            display_labels=["Không khẩn", "Khẩn"], ax=ax[1], colorbar=False)
    ax[1].set_title(f"review_khan {MAIN_ALGO['review_khan']} tại ngưỡng {meta5['threshold']:.3g}")
    save(fig, "review_khan_pr_confusion")

    X6, y6 = tasks.load("cam_xuc", "test")
    names6 = [n for n in finals("cam_xuc") if not n.startswith("dummy")]
    fig, axes = plt.subplots(1, len(names6), figsize=(5.5 * len(names6), 4.5), squeeze=False)
    for ax, n in zip(axes[0], names6):
        ConfusionMatrixDisplay.from_predictions(y6, runs.load_final("cam_xuc", n).predict(X6),
                                                labels=config.SENTIMENT_CLASSES, normalize="true", ax=ax,
                                                colorbar=False, values_format=".2f")
        ax.set_title(f"cam_xuc {n} (chuẩn hóa theo hàng)")
    save(fig, "cam_xuc_confusion")

    X7, y7 = tasks.load("so_sao", "test")
    names7 = [n for n in finals("so_sao") if not n.startswith("dummy")]
    fig, axes = plt.subplots(1, len(names7), figsize=(5 * len(names7), 4.5), sharey=True, squeeze=False)
    for ax, n in zip(axes[0], names7):
        pred = runs.load_final("so_sao", n).predict(X7)
        ax.boxplot([pred[y7 == s] for s in range(1, 6)], showfliers=False)
        ax.set_xticks(range(1, 6), [str(s) for s in range(1, 6)])
        ax.plot([1, 5], [1, 5], "k--", lw=0.8)
        ax.set(title=f"so_sao {n}", xlabel="Rating thật", ylabel="dự đoán")
    save(fig, "so_sao_actual_vs_pred")

    from src.fit import inner
    curves = [(t, inner(interpret.unwrap(runs.load_final(t, a))).history_) for t, a in MAIN_ALGO.items()
              if hasattr(inner(interpret.unwrap(runs.load_final(t, a))), "history_")]
    if curves:
        fig, axes = plt.subplots(1, len(curves), figsize=(4 * len(curves), 3.6), squeeze=False)
        for ax, (t, h) in zip(axes[0], curves):
            ax.plot(h["epoch"], h["loss_train"], label="train")
            if "loss_holdout" in h:
                ax.plot(h["epoch"][:len(h["loss_holdout"])], h["loss_holdout"], label="holdout")
            ax.set(title=f"{t} {MAIN_ALGO[t]}", xlabel="epoch", ylabel="loss")
            ax.legend(fontsize=7)
        save(fig, "sgd_loss_curves")

    pca = runs.load_final("chu_de_phan_nan", MAIN_ALGO["chu_de_phan_nan"]).named_steps["model"]
    ev = pca.explained_variance_ratio_
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(range(1, len(ev) + 1), ev, label="từng thành phần")
    ax.plot(range(1, len(ev) + 1), np.cumsum(ev), "o-", color="crimson", label="tích lũy")
    ax.set(title="chu_de_phan_nan tỷ lệ phương sai giải thích (train)", xlabel="thành phần", ylabel="tỷ lệ")
    ax.legend()
    save(fig, "chu_de_phan_nan_variance")


def write_report(results, chain):
    out = ["# Kết quả trên tập test (sinh tự động, không sửa tay)",
           f"Chạy lúc {datetime.now():%Y-%m-%d %H:%M}. Tập test chỉ dùng một lần, sau khi đã chốt mọi mô hình."]
    for task, models in results.items():
        spec = tasks.TASKS[task]
        rows = {}
        for name, r in models.items():
            t = {k: v for k, v in r["test"].items() if isinstance(v, (int, float)) and k != "threshold"}
            rows[name + (" (chính)" if r["main"] else "")] = {
                f"val_{spec['metric']}": (r["val"] or {}).get(spec["metric"]), **t,
                "params": ", ".join(f"{k}={v}" for k, v in r["params"].items())}
        out += [f"\n## {task}. {spec['name']} (chỉ số chính: {spec['metric']})",
                md_table(pd.DataFrame(rows).T.rename_axis("mo_hinh"), "{:.4f}")]
        if task == "review_khan":
            for name, r in models.items():
                if "at_threshold" in r["test"]:
                    a = r["test"]["at_threshold"]
                    out.append(f"- {name} tại ngưỡng {r['test']['threshold']:.4g} (chọn trên validation): "
                               f"recall {a['recall']:.3f}, precision {a['precision']:.3f}")
        if task == "luat_rui_ro_huy" and runs.has_final("luat_rui_ro_huy", MAIN_ALGO["luat_rui_ro_huy"]):
            from src.actions import leaf_ids
            leaf = pd.DataFrame(runs.load_final_meta("luat_rui_ro_huy", MAIN_ALGO["luat_rui_ro_huy"])["leaf_actions"]).T
            X3, y3 = tasks.load("luat_rui_ro_huy", "test")
            rate = pd.Series(y3).groupby(leaf_ids(runs.load_final("luat_rui_ro_huy", MAIN_ALGO["luat_rui_ro_huy"]), X3)).mean()
            leaf["cancel_rate_test"] = rate.reindex(leaf.index.astype(int)).to_numpy()
            out += ["\n**Bảng lá -> hành động (thống kê trên train; cột cancel_rate_test để kiểm tra)**",
                    md_table(leaf.rename_axis("la"), "{:.3f}")]
        main = MAIN_ALGO[task]
        if runs.has_final(task, main):
            desc = interpret.describe(task, models[main]["algo"], runs.load_final(task, main))
            if desc:
                out += [f"\n**Diễn giải mô hình chính ({main})**", desc]
    out += ["\n## Đánh giá cả chuỗi Chức năng 1 (tập test xac_suat_huy)",
            f"- {chain['n_test']:,} đơn; top 10% = {chain['n_top']:,} đơn; tổng tiền thực sự mất "
            f"(hủy sát ngày / no-show, không Non Refund) = {chain['total_lost']:,.0f} EUR.",
            "- Tỷ lệ tiền thực sự mất nằm trong top 10% danh sách:",
            f"  - xếp theo tiền có thể mất (xac_suat_huy × thoi_diem_huy × giá trị): **{chain['money_at_risk']:.1%}**",
            f"  - xếp theo P(hủy) đơn thuần: {chain['p_cancel']:.1%}",
            f"  - xếp theo P(hủy) × giá trị (không dùng thoi_diem_huy): {chain['p_cancel_x_value']:.1%}",
            f"  - xếp ngẫu nhiên: {chain['random_mean']:.1%} ± {chain['random_std']:.1%}"]
    path = (config.MODEL_DIR if tasks.is_smoke() else config.DOCS_DIR) / "results_summary.md"
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--force", action="store_true", help="chạy lại dù tập test đã được dùng")
    args = p.parse_args()
    mark = runs.final_dir() / "test_done.json"
    if mark.exists() and not args.force:
        print(f"Tập test đã được dùng lúc {json.loads(mark.read_text())['time']}. Thêm --force nếu thật sự cần chạy lại.")
        return
    missing = [f"{t}__{a}" for t, a in MAIN_ALGO.items() if not runs.has_final(t, a)]
    if missing:
        print("Chưa chốt mô hình chính: " + ", ".join(missing))
        return
    path = log_run.log_dir("test") / f"test__{log_run.stamp()}.log"
    with log_run.start(path, "NHẬT KÝ TEST  |  chạy các mô hình đã chốt trên tập test (một lần duy nhất)") as log:
        log.section("1. CÁC MÔ HÌNH ĐÃ CHỐT")
        log.table([[t, n, "chính" if n == MAIN_ALGO[t] else "đối chứng", runs.load_final_meta(t, n)["source_run"]]
                   for t, n in runs.list_final()], ["bài", "tên", "vai trò", "run nguồn"])
        results = evaluate_finals()
        log.section("ĐÁNH GIÁ CẢ CHUỖI CHỨC NĂNG 1 (tập test xac_suat_huy)")
        with log.block("Xếp đơn theo tiền có thể mất (xac_suat_huy × thoi_diem_huy × giá trị), so với các cách xếp khác"):
            chain = chain_evaluation()
            log.kv(chain)
        log.section("BIỂU ĐỒ")
        make_figures()
        log.section("LƯU KẾT QUẢ")
        (runs.final_dir() / "test_metrics.json").write_text(
            json.dumps(runs.jsonable({"results": results, "chain": chain}), ensure_ascii=False, indent=2),
            encoding="utf-8")
        log.step(f"Ghi {runs.final_dir() / 'test_metrics.json'}")
        report = write_report(results, chain)
        log.step(f"Ghi báo cáo {report}")
    print(f"Đã ghi {report}; log: {path}")
    mark.write_text(json.dumps({"time": f"{datetime.now():%Y-%m-%d %H:%M:%S}"}), encoding="utf-8")


if __name__ == "__main__":
    main()
