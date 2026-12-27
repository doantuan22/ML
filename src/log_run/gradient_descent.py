"""Nhật ký huấn luyện của bốn mô hình học bằng gradient descent: logistic, softmax, ridge, lasso.
File train gọi lần lượt: bat_dau -> (epoch_moi -> batch ... -> cuoi_epoch -> giam_lr / dung / chay_tiep) ... -> ket_thuc."""
import numpy as np

from src.log_run import nhat_ky


class NhatKyGradient:
    def __init__(self, model, ten_loss, w="w"):
        """ten_loss: tên hàm mất mát ghi trong log; w: ký hiệu trọng số ("W" với softmax vì là ma trận)."""
        self.log = nhat_ky.get()
        self.model, self.ten_loss, self.w = model, ten_loss, w
        self.nhieu_lop = w == "W"
        self.ten_monitor = "loss_holdout" if model.early_stopping else "hàm mục tiêu"

    # ---------------------------------------------------------------- trước vòng lặp
    def bat_dau(self, X, y, sw=None, so_holdout=0):
        """X, y, sw: phần dữ liệu dùng để cập nhật trọng số (đã bỏ holdout)."""
        log, md, w = self.log, self.model, self.w
        if not log.active:
            return
        self.m, n = X.shape
        self.n_batch = -(-self.m // md.batch_size)
        self._nhan(y, sw)
        if md.early_stopping:
            log.step(f"Tách holdout cho early_stopping: {self.m:,} mẫu để cập nhật trọng số, {so_holdout:,} mẫu holdout "
                     f"({md.validation_fraction:.0%} của tập train)")
        if self.nhieu_lop:
            K = len(md.classes_)
            log.step(f"Bước 1: khởi tạo W = 0 ({n:,} × {K}), b = 0 ({K} phần tử); vận tốc momentum vW = 0, vb = 0")
        else:
            log.step(f"Bước 1: khởi tạo w = 0 ({n:,} phần tử), b = 0; vận tốc momentum vw = 0, vb = 0")
        log.kv({"learning_rate η": md.learning_rate, "lr_schedule": md.lr_schedule, "epochs tối đa": md.epochs,
                "batch_size": md.batch_size, "số mini-batch mỗi epoch": self.n_batch, "momentum": md.momentum,
                "alpha": md.alpha, **({"l1_ratio": md.l1_ratio} if hasattr(md, "l1_ratio") else {}),
                "early_stopping": md.early_stopping, "tol": md.tol,
                "n_iter_no_change": md.n_iter_no_change, "ghi mọi batch": log.every_batch})
        log.line("Mỗi epoch: xáo trộn dữ liệu, chạy bước 2-5 trên từng mini-batch; cột của bảng batch:")
        log.line("  B2 = giá trị dự đoán trung bình của batch (bước 2), B3 = loss của batch TRƯỚC khi cập nhật (bước 3),")
        log.line("  B4 = độ lớn đạo hàm (bước 4), B5 = độ lớn bước cập nhật trọng số (bước 5), ‖·‖ = chuẩn L2 sau cập nhật.")
        self.tieu_de = (
            f"  batch |    m_b | B2 max ŷ tb |    B3 loss |   B4 ‖d{w}‖ |   B4 ‖db‖ |  B5 ‖Δ{w}‖ |       ‖{w}‖ |     ‖b‖"
            if self.nhieu_lop else
            f"  batch |    m_b |    B2 ŷ tb |    B3 loss |   B4 ‖d{w}‖ |     B4 db |  B5 ‖Δ{w}‖ |       ‖{w}‖ |       b")

    def _nhan(self, y, sw):
        """Cách mã hóa nhãn và trọng số mẫu của từng loại mô hình."""
        log, md = self.log, self.model
        if hasattr(md, "y_mean_"):                               # hồi quy
            log.step(f"Chuẩn hóa nhãn: y' = (y - {md.y_mean_:.6g}) / {md.y_scale_:.6g} "
                     f"(hệ số sẽ được đổi về đơn vị gốc khi kết thúc)")
            return
        can_bang = md.class_weight == "balanced"
        if self.nhieu_lop:                                       # y là ma trận one-hot
            log.step(f"Mã hóa one-hot {len(md.classes_)} lớp: "
                     + ", ".join(f"{c} -> cột {i}" for i, c in enumerate(md.classes_))
                     + "; tỷ lệ lớp trong phần train = [" + ", ".join(f"{x:.4f}" for x in y.mean(axis=0)) + "]")
            trong_so = ("balanced w_i = m / (K·m_lớp): " + ", ".join(
                f"{c} -> {sw[y[:, i] == 1][0]:.4f}" for i, c in enumerate(md.classes_)) if can_bang else "")
        else:
            log.step(f"Mã hóa nhãn: lớp {md.classes_[0]} -> y = 0, lớp {md.classes_[1]} -> y = 1; "
                     f"tỷ lệ y = 1 trong phần train = {y.mean():.4f}")
            trong_so = (f"balanced w_i = m / (2·m_lớp): lớp 0 -> {sw[y == 0][0]:.4f}, "
                        f"lớp 1 -> {sw[y == 1][0]:.4f}" if can_bang else "")
        log.step("Trọng số mẫu: " + (trong_so or "bằng 1 cho mọi mẫu"))

    # ---------------------------------------------------------------- trong một epoch
    def epoch_moi(self, epoch, lr):
        if self.log.active:
            self.log.step(f"EPOCH {epoch + 1}/{self.model.epochs}  (η = {lr:g}, {self.n_batch} mini-batch)")
            self.log.line("    " + self.tieu_de)

    def batch(self, start, du_lieu, cu, dao_ham, moi):
        """Một dòng cho một mini-batch. du_lieu = (X, y[, sw]) của batch; cu, moi = (w, b) trước và sau cập nhật."""
        log, md = self.log, self.model
        if not log.active or not (log.every_batch or start == 0 or start + md.batch_size >= self.m):
            return
        (w_cu, _), (dw, db), (w, b) = cu, dao_ham, moi
        p = md.du_doan(du_lieu[0], *cu)                          # bước 2
        loss = md.ham_mat_mat(*du_lieu, *cu)                     # bước 3
        dau = f"    {start // md.batch_size + 1:>7} | {len(du_lieu[1]):>6} | "
        giua = f"{np.linalg.norm(w - w_cu):>9.3e} | {np.linalg.norm(w):>9.4f} | "
        if self.nhieu_lop:
            log.line(dau + f"{p.max(axis=1).mean():>11.4f} | {loss:>10.6f} | {np.linalg.norm(dw):>9.3e} | "
                     f"{np.linalg.norm(db):>9.3e} | " + giua + f"{np.linalg.norm(b):>7.4f}")
        else:
            log.line(dau + f"{p.mean():>10.4f} | {loss:>10.6f} | {np.linalg.norm(dw):>9.3e} | "
                     f"{db:>+9.2e} | " + giua + f"{b:>+7.4f}")

    # ---------------------------------------------------------------- sau mỗi epoch (bước 6)
    def phan_ky(self, epoch, loss, objective):
        self.log.line(f"    Kết thúc epoch {epoch + 1}: loss = {loss:.6g}, hàm mục tiêu = {objective:.6g} -> PHÂN KỲ. "
                      f"Dừng, dùng bộ tham số của epoch tốt nhất trước đó ({self.model.best_epoch_}).")

    def cuoi_epoch(self, epoch, loss, objective, monitor, w, best, no_improve, cai_thien):
        """Gọi TRƯỚC khi cập nhật best, no_improve: hai giá trị này là của các epoch trước."""
        log, md = self.log, self.model
        if not log.active:
            return
        log.line(f"    Kết thúc epoch {epoch + 1}: loss_train ({self.ten_loss}) = {loss:.6f}, hàm mục tiêu = {objective:.6f}"
                 + (f", loss_holdout = {monitor:.6f}" if md.early_stopping else "")
                 + f", ‖{self.w}‖ = {np.linalg.norm(w):.4f}, số trọng số khác 0 = {np.count_nonzero(w):,}/{w.size:,}")
        if cai_thien:
            log.line(f"    Bước 6: {self.ten_monitor} = {monitor:.6f} < tốt nhất cũ {best:.6f} - tol ({md.tol:g}) "
                     f"-> CẢI THIỆN, lưu bộ tham số của epoch {epoch + 1}")
        else:
            log.line(f"    Bước 6: {self.ten_monitor} = {monitor:.6f} không giảm quá tol so với tốt nhất {best:.6f} "
                     f"(epoch {md.best_epoch_}) -> {no_improve + 1}/{md.n_iter_no_change} epoch liên tiếp không cải thiện")

    def giam_lr(self, lr):
        self.log.line(f"    Quyết định: lr_schedule = adaptive -> giảm η còn {lr:g}, chạy tiếp")

    def dung(self):
        self.log.line(f"    Quyết định: DỪNG - {self.model.n_iter_no_change} epoch liên tiếp không cải thiện (hội tụ)")

    def chay_tiep(self, epoch):
        self.log.line("    Quyết định: " + ("chưa đủ điều kiện dừng -> chạy epoch tiếp theo"
                                            if epoch + 1 < self.model.epochs else "đã chạy hết số epoch tối đa -> dừng"))

    # ---------------------------------------------------------------- sau vòng lặp
    def ket_thuc(self, so_epoch):
        log, md = self.log, self.model
        if not log.active:
            return
        state = ("PHÂN KỲ" if md.diverged_ else "hội tụ (dừng sớm)" if md.converged_
                 else "CHƯA HỘI TỤ (hết epochs mà loss vẫn giảm)")
        used = (f"bộ ({self.w}, b) của epoch tốt nhất {md.best_epoch_}" if md.early_stopping or md.diverged_
                else f"bộ ({self.w}, b) của epoch cuối {so_epoch}")
        log.step(f"Kết thúc huấn luyện sau {so_epoch} epoch: {state}; dùng {used}")
        if hasattr(md, "y_mean_"):
            log.line(f"    Đổi hệ số về đơn vị gốc của nhãn: coef = w·{md.y_scale_:.6g}, "
                     f"intercept = b·{md.y_scale_:.6g} + {md.y_mean_:.6g} = {md.intercept_:.6g}")
        log.line("    15 trọng số có |giá trị| lớn nhất:")
        coef = np.atleast_2d(md.coef_)                           # (số hàng hệ số, n)
        for f in np.argsort(np.abs(coef).max(axis=0))[::-1][:15]:
            gia_tri = ("  ".join(f"{c}={coef[k, f]:+.4f}" for k, c in enumerate(md.classes_)) if self.nhieu_lop
                       else f"{coef[0, f]:+.6f}")
            log.line(f"    {log.name(int(f)):<45} {gia_tri}")
