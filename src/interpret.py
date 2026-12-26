"""Diễn giải mô hình: hệ số, odds ratio, từ đặc trưng, luật cây, top từ của chủ đề PCA (trả về markdown)."""
import numpy as np
import pandas as pd

from src.train_decision_tree import export_text
from src.report_utils import md_table
from src.tasks import TASKS


def unwrap(model):
    """Bỏ lớp CalibratedClassifierCV(FrozenEstimator(pipe)) nếu có."""
    if hasattr(model, "calibrated_classifiers_"):
        model = model.estimator
    return getattr(model, "estimator", model) if type(model).__name__ == "FrozenEstimator" else model


def feature_names(pipe, task):
    if "prep" in pipe.named_steps:
        return np.asarray(pipe.named_steps["prep"].get_feature_names_out())
    if "vec" in pipe.named_steps:
        return np.asarray(pipe.named_steps["vec"].get_feature_names_out())
    if "tfidf" in pipe.named_steps:
        return np.asarray(pipe.named_steps["tfidf"].get_feature_names_out())
    est = pipe.named_steps["model"]
    if task == "luat_chu_de":                       # đầu vào là điểm các chủ đề PCA
        from src.train_pca import theme_names
        return np.asarray(theme_names(est.n_features_in_))
    return np.asarray(getattr(est, "feature_names_in_", [f"x{i}" for i in range(est.n_features_in_)]))


def _top_bottom(series, n):
    s = series.sort_values()
    return pd.concat([s.tail(n)[::-1], s.head(n)])


def describe(task, algo, model, n=15):
    pipe = unwrap(model)
    if algo == "dummy" or not hasattr(pipe, "named_steps"):
        return ""
    est = pipe.named_steps["model"]
    names = feature_names(pipe, task)
    est = getattr(est, "estimator_", est)
    text_task = "vec" in pipe.named_steps

    if algo in ("logistic", "softmax"):
        coef = est.coef_
        if coef.shape[0] == 1:
            s = pd.Series(coef[0], index=names)
            if text_task:
                return ("**Từ/cụm có hệ số dương lớn nhất (đẩy về lớp 1) và âm nhất**\n"
                        + md_table(_top_bottom(s, n).rename("he_so"), "{:.3f}"))
            t = pd.DataFrame({"he_so": s, "odds_ratio": np.exp(s)})
            return ("**Hệ số và odds ratio (biến số đã chuẩn hóa: OR theo 1 độ lệch chuẩn)**\n"
                    + md_table(t.loc[_top_bottom(s, n).index].rename_axis("dac_trung"), "{:.3f}"))
        t = pd.DataFrame(coef.T, index=pd.Index(names, name="dac_trung"), columns=est.classes_)
        cls = TASKS[task]["classes"]
        top = t.reindex(t.abs().max(1).sort_values(ascending=False).index).head(2 * n)
        return f"**Hệ số theo lớp ({2 * n} đặc trưng có |hệ số| lớn nhất)**\n" + md_table(top[cls], "{:.3f}")

    if algo == "decision_tree":
        imp = pd.Series(est.feature_importances_, index=names).sort_values(ascending=False)
        return ("**Độ quan trọng đặc trưng (khác 0)**\n" + md_table(imp[imp > 0].rename("importance"), "{:.3f}")
                + f"\n\n**Luật cây (độ sâu {est.get_depth()}, {est.get_n_leaves()} lá)**\n```\n"
                + export_text(est, feature_names=list(names), decimals=3).strip() + "\n```")

    if algo == "random_forest":
        imp = pd.Series(est.feature_importances_, index=names).sort_values(ascending=False).head(2 * n)
        return (f"Rừng {len(est.trees_)} cây, sâu nhất {est.get_depth()}, tổng {est.get_n_leaves():,} lá. Không in luật vì "
                f"dự đoán là phiếu bầu của mọi cây.\n\n**{len(imp)} đặc trưng quan trọng nhất (trung bình các cây)**\n"
                + md_table(imp.rename("importance"), "{:.3f}"))

    if algo in ("ridge", "lasso"):
        s = pd.Series(est.coef_, index=names)
        head = f"Số hệ số khác 0: {int((s.abs() > 1e-12).sum()):,} / {len(s):,}\n\n"
        if text_task:
            nz = s[s.abs() > 1e-12]
            return head + "**Từ/cụm kéo điểm lên và xuống mạnh nhất**\n" + md_table(_top_bottom(nz, n).rename("he_so"),
                                                                               "{:.3f}")
        return head + "**Hệ số (biến đã chuẩn hóa)**\n" + md_table(s.rename("he_so").rename_axis("dac_trung"), "{:.3f}")

    if algo == "pca":
        from src.train_pca import theme_names
        comps = est.components_ * pipe.named_steps["sign"].s_[:, None]
        rows = []
        for name, c, ev in zip(theme_names(len(comps)), comps, est.explained_variance_ratio_):
            o = np.argsort(c)
            rows.append({"thanh_phan": name, "ty_le_phuong_sai": ev, "dau_duong (+)": ", ".join(names[o[::-1][:10]]),
                         "dau_am (-)": ", ".join(names[o[:10]])})
        return (f"Tổng tỷ lệ phương sai (train): {est.explained_variance_ratio_.sum():.4f}\n\n"
                + md_table(pd.DataFrame(rows).set_index("thanh_phan"), "{:.4f}"))
    return ""
