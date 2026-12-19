"""Giao diện train và validation: chỉnh thông số, train trên tập train, chấm trên tập validation, chốt mô hình.
Không có nút chạy tập test (chạy riêng một lần: python -m src.test). Chạy: streamlit run app/train_ui.py"""
import importlib
import sys
import time
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.model_selection import ParameterGrid

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config, interpret, runs, tasks, validate  # noqa: E402
from src.finalize import best_runs, finalize  # noqa: E402

st.set_page_config(page_title="Train và validation", layout="wide")


def module(algo):
    return importlib.import_module(f"src.train_{algo}")


def param_widget(name, default, choices, key):
    if isinstance(default, bool):
        return st.checkbox(name, value=default, key=key)
    if choices:
        opts = list(dict.fromkeys(choices + [default]))
        value = st.selectbox(name, opts, index=opts.index(default), key=key, accept_new_options=True,
                             format_func=str, help="chọn trong danh sách hoặc gõ giá trị khác")
        return runs._parse_value(value) if isinstance(value, str) else value
    if isinstance(default, (int, float)):
        return st.number_input(name, value=default, key=key)
    return runs._parse_value(st.text_input(name, value=str(default), key=key))


def dependency_status(task):
    dep = runs.DEPENDS_ON.get(task.split("_")[0])
    if dep is None:
        return True
    if not runs.has_final(dep, config.MAIN_ALGO[dep]):
        st.error(f"{task} cần mô hình chính {dep} ({config.MAIN_ALGO[dep]}) đã chốt. Hãy train, validate và chốt {dep} trước.")
        return False
    current = runs.dependency(task)
    stale = [m["run_id"] for m in runs.list_runs(task) if m.get("depends_on") != current]
    if stale:
        st.warning(f"{len(stale)} run của {task} được train với bản {dep} cũ (trước lần chốt {dep} hiện tại). "
                   "Nên train lại trước khi chốt.")
    return True


def train_and_report(task, algo, params, do_validate):
    t = time.perf_counter()
    run_id = module(algo).train(task, **params)
    msg = f"Đã train {run_id} ({time.perf_counter() - t:.1f}s)"
    if do_validate:
        m = validate.validate(task, run_id)
        metric = tasks.TASKS[task]["metric"]
        msg += f". Validation {metric} = {m[metric]:.4f}"
    return msg


with st.sidebar:
    task = st.selectbox("Bài", list(tasks.TASKS), format_func=lambda t: f"{t}. {tasks.TASKS[t]['name']}")
    spec = tasks.TASKS[task]
    algo = st.selectbox("Thuật toán", spec["algos"],
                        index=spec["algos"].index(config.MAIN_ALGO[task]) if config.MAIN_ALGO[task] in spec["algos"] else 0,
                        format_func=lambda a: a + (" (chính)" if a == config.MAIN_ALGO[task] else ""))
    st.caption(f"Chỉ số chính: **{spec['metric']}** ({'càng cao càng tốt' if tasks.higher_is_better(task) else 'càng thấp càng tốt'})")
    if tasks.is_smoke():
        st.info(f"Chế độ smoke: dữ liệu rút gọn, lưu vào {config.MODEL_DIR}")

st.title(f"{task}. {spec['name']}")
ready = dependency_status(task)

mod = module(algo)
st.subheader(f"Thông số {algo}")
st.caption(mod.__doc__.strip().splitlines()[0])
params = {}
names = [n for n in mod.DEFAULTS if n != "changeable" or task in tasks.BOOKING_TASKS]
cols = st.columns(max(1, min(4, len(names))))
for i, name in enumerate(names):
    with cols[i % len(cols)]:
        params[name] = param_widget(name, mod.DEFAULTS[name], mod.CHOICES.get(name), f"{task}-{algo}-{name}")
if "changeable" in params:
    st.caption("changeable: dùng thêm booking_changes, days_in_waiting_list (có thể đổi sau khi đặt).")
if not names:
    st.caption("Thuật toán này không có thông số.")

grid = config.grid_for(algo, task)
n_grid = len(ParameterGrid(grid))
c1, c2, c3 = st.columns(3)
if c1.button("Train", disabled=not ready, width="stretch"):
    with st.spinner("Đang train..."):
        st.success(train_and_report(task, algo, params, False))
if c2.button("Train + Validation", type="primary", disabled=not ready, width="stretch"):
    with st.spinner("Đang train và chấm validation..."):
        st.success(train_and_report(task, algo, params, True))
if c3.button(f"Chạy cả lưới ({n_grid} bộ) + Validation", disabled=not ready, width="stretch",
             help=f"Lưới trong config.py: {grid}"):
    bar = st.progress(0.0)
    for i, combo in enumerate(ParameterGrid(grid)):
        train_and_report(task, algo, {**params, **combo}, True)
        bar.progress((i + 1) / n_grid, text=f"{i + 1}/{n_grid}: {combo}")
    st.success(f"Đã train và chấm {n_grid} bộ thông số")

st.divider()
st.subheader("Bảng xếp hạng trên tập validation")
lb = validate.leaderboard(task)
if lb.empty:
    st.caption("Chưa có run nào được chấm validation.")
else:
    st.dataframe(lb, width="stretch", hide_index=True)

all_runs = runs.list_runs(task)
pending = [m["run_id"] for m in all_runs if "val" not in m]
if pending and st.button(f"Chấm validation cho {len(pending)} run chưa chấm"):
    for r in pending:
        validate.validate(task, r)
    st.rerun()

if all_runs:
    st.subheader("Chi tiết run")
    ids = [m["run_id"] for m in reversed(all_runs)]
    default = lb.run_id.iloc[0] if not lb.empty else ids[0]
    run_id = st.selectbox("Run", ids, index=ids.index(default))
    meta = runs.load_meta(task, run_id)
    c1, c2 = st.columns([1, 2])
    with c1:
        st.json({k: meta.get(k) for k in ["algo", "params", "created", "train_seconds", "n_train", "depends_on",
                                          "validated", "val"]}, expanded=False)
        name = st.text_input("Tên khi chốt", value=meta["algo"] + (
            "_alt" if meta["params"].get("changeable", config.USE_CHANGEABLE) != config.USE_CHANGEABLE else ""),
            help=f"Tên '{config.MAIN_ALGO[task]}' là mô hình chính mà ứng dụng và test dùng; tên khác là mô hình đối chứng.")
        if st.button("Chốt mô hình", type="primary", disabled="val" not in meta or not ready):
            st.success(f"Đã chốt {task}__{finalize(task, run_id, name)}")
        if "val" not in meta:
            st.caption("Cần chấm validation trước khi chốt.")
        if st.button("Xóa run"):
            runs.delete_run(task, run_id)
            st.rerun()
    with c2:
        with st.expander("Diễn giải mô hình", expanded=True):
            st.markdown(interpret.describe(task, meta["algo"], runs.load_model(task, run_id)) or "Không có.")

st.divider()
st.subheader("Mô hình đã chốt")
finals = runs.list_final()
if finals:
    rows = []
    for t, n in finals:
        m = runs.load_final_meta(t, n)
        val = m.get("val") or {}
        rows.append({"bai": t, "ten": n, "chinh": n == config.MAIN_ALGO[t], "run": m["source_run"],
                     "params": ", ".join(f"{k}={v}" for k, v in m["params"].items()),
                     "val_chi_so_chinh": val.get(tasks.TASKS[t]["metric"])})
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
else:
    st.caption("Chưa chốt mô hình nào.")
if st.button(f"Chốt run tốt nhất của mỗi thuật toán cho {task}", disabled=not ready):
    done = [f"{finalize(task, r, n)} <- {r}" for n, r in best_runs(task).items()]
    st.success("; ".join(done) if done else "Chưa có run nào được chấm validation.")
c1, c2 = st.columns(2)
if c1.button("Ghi docs/validation_summary.md"):
    st.success(f"Đã ghi {validate.write_summary()}")
missing = [f"{t}__{a}" for t, a in config.MAIN_ALGO.items() if not runs.has_final(t, a)]
c2.caption("Đủ mô hình chính. Chạy tập test một lần duy nhất bằng: python -m src.test" if not missing
           else "Còn thiếu mô hình chính: " + ", ".join(missing))
