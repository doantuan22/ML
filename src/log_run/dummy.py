"""Nhật ký của mô hình mốc (baseline)."""
from src.log_run import nhat_ky


def ghi_phan_lop(model, counts):
    log = nhat_ky.get()
    log.step(f"Thống kê nhãn trên train ({counts.sum():,} mẫu): " + ", ".join(
        f"{c}: {n:,} ({p:.4f})" for c, n, p in zip(model.classes_, counts, model.class_prior_)))
    log.step(f"strategy = {model.strategy}: " + {
        "prior": "mọi mẫu nhận xác suất = tỷ lệ lớp trên, nhãn = lớp nhiều nhất",
        "most_frequent": f"luôn đoán lớp nhiều nhất {model.classes_[model.class_prior_.argmax()]}",
        "stratified": "rút ngẫu nhiên nhãn theo tỷ lệ lớp trên",
        "uniform": "rút ngẫu nhiên nhãn, các lớp đều nhau"}.get(model.strategy, ""))


def ghi_hoi_quy(model, y):
    """y: nhãn train đã sắp xếp tăng dần."""
    nhat_ky.get().step(f"strategy = {model.strategy}: luôn dự đoán hằng số {model.constant_:.6g} tính trên "
                       f"{len(y):,} nhãn train (min {y[0]:.4g}, max {y[-1]:.4g}, tb {y.mean():.4g})")
