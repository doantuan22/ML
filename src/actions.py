"""Bảng lá -> hành động của cây luật luat_rui_ro_huy: thống kê từng lá rồi áp quy tắc cố định LEAF_ACTION_RULES (config.py)."""
import pandas as pd

from src.config import HIGH_RISK_PRECISION, LEAF_ACTION_RULES, LOW_RISK_CANCEL_RATE


def leaf_ids(pipe, X):
    return pipe.named_steps["model"].apply(pipe.named_steps["prep"].transform(X))


def action_for(stats):
    for cond, action in LEAF_ACTION_RULES:
        if eval(cond, {"__builtins__": {}}, stats):  # noqa: S307
            return action
    return LEAF_ACTION_RULES[-1][1]


def leaf_table(pipe, X, rows):
    g = rows.assign(leaf=leaf_ids(pipe, X)).groupby("leaf")
    t = pd.DataFrame({
        "n": g.size(),
        "cancel_rate": g.is_canceled.mean(),
        "late_rate": g.cancel_timing.apply(lambda s: (s == "Sat_ngay").mean()),
        "share_group": g.apply(lambda x: (x.customer_type.isin(["Group", "Transient-Party"])
                                          | x.market_segment.eq("Groups")).mean(), include_groups=False),
        "share_no_deposit": g.deposit_type.apply(lambda s: (s == "No Deposit").mean()),
        "lead_time_median": g.lead_time.median(),
    })
    return apply_rules(t).sort_values("cancel_rate", ascending=False)


def apply_rules(t):
    """Gán mức rủi ro và hành động cho từng lá theo ngưỡng hiện tại trong config.py. Thống kê của lá không phụ thuộc ngưỡng,
    nên đổi ngưỡng chỉ cần chốt lại, không phải train lại cây."""
    t = t.copy()
    t["risk"] = ["Cao" if r >= HIGH_RISK_PRECISION else "Thấp" if r <= LOW_RISK_CANCEL_RATE else "Trung bình"
                 for r in t.cancel_rate]
    t["action"] = [action_for(r.to_dict()) for _, r in t.iterrows()]
    return t
