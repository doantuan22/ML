"""Nhật ký dựng cây quyết định: mỗi nút ghi độ hỗn loạn (bước 1), Gain từng thuộc tính (bước 2), cách chia (bước 3).
File train gọi lần lượt: bat_dau -> (nut -> la_dung | (ung_vien ... -> buoc_2 -> la_khong_chia | chia)) ... -> ket_thuc."""
import numpy as np

from src.log_run import nhat_ky


class NhatKyCay:
    def __init__(self, model):
        self.log = nhat_ky.get()
        self.model = model
        self.duong_di = {}                                       # nút -> chuỗi điều kiện từ gốc tới nút

    def bat_dau(self, yi, d, k_try):
        log, md = self.log, self.model
        if not log.active:
            return
        m, K = len(yi), len(md.classes_)
        log.step(f"Dữ liệu: {m:,} mẫu × {d:,} thuộc tính; lớp: " + ", ".join(
            f"{c} = {int(np.sum(yi == k)):,}" for k, c in enumerate(md.classes_)))
        cong_thuc = "Gini(S) = 1 - Σ p_c²" if md.criterion == "gini" else "Entropy(S) = -Σ p_c·log2 p_c"
        log.step(f"Độ đo: {md.criterion} ({cong_thuc})"
                 f"; Gain = độ hỗn loạn nút cha - Σ |S_v|/|S|·độ hỗn loạn nút con"
                 + ("; class_weight = balanced: p_c tính theo tổng trọng số "
                    + ", ".join(f"{c} -> {m / (K * np.sum(yi == k)):.4f}" for k, c in enumerate(md.classes_))
                    if md.class_weight == "balanced" else ""))
        log.step(f"Điều kiện dừng: max_depth = {md.max_depth}, min_samples_split = {md.min_samples_split}, "
                 f"min_samples_leaf = {md.min_samples_leaf}, min_impurity_decrease = {md.min_impurity_decrease}, "
                 f"số thuộc tính xét mỗi nút = {k_try}/{d}")
        log.step("Dựng cây theo chiều sâu (nút trái trước). Mỗi nút: Bước 1 tính độ hỗn loạn, Bước 2 tính Gain tốt "
                 "nhất của từng thuộc tính (thử mọi ngưỡng), Bước 3 chọn thuộc tính có Gain lớn nhất hoặc dừng thành lá.")

    def nut(self, node, n, counts, imp, depth):
        """Bắt đầu xét một nút; các lệnh sau (tới lần gọi nut kế tiếp) nói về nút này."""
        if not self.log.active:
            return
        self.node, self.n, self.counts, self.imp, self.depth = node, n, counts, imp, depth
        self.cac_ung_vien = []
        dist = ", ".join(f"{c}: {counts[k]:.6g}" for k, c in enumerate(self.model.classes_))
        self.log.line("")
        self.log.step(f"Nút #{node} (độ sâu {depth}, {self.duong_di.get(node, 'gốc')}): {n:,} mẫu; "
                      f"phân bố lớp [{dist}]; {self.model.criterion} = {imp:.6f}")

    def _la(self, ly_do):
        k = int(np.argmax(self.counts))
        self.log.line(f"      -> LÁ ({ly_do}); dự đoán {self.model.classes_[k]}, "
                      f"xác suất = {self.counts[k] / self.counts.sum():.4f}")

    def la_dung(self):
        """Nút thành lá vì chạm điều kiện dừng."""
        if not self.log.active:
            return
        md = self.model
        self._la("nút đã thuần khiết" if self.imp <= 1e-12
                 else f"đạt max_depth = {md.max_depth}" if md.max_depth is not None and self.depth >= md.max_depth
                 else f"{self.n} < min_samples_split = {md.min_samples_split}" if self.n < md.min_samples_split
                 else f"{self.n} < 2 × min_samples_leaf = {2 * md.min_samples_leaf}")

    def ung_vien(self, gain, f, t, so_nguong):
        """Ngưỡng tốt nhất của một thuộc tính tại nút đang xét."""
        if self.log.active:
            self.cac_ung_vien.append((float(gain), int(f), t, so_nguong))

    def buoc_2(self, so_thuoc_tinh):
        if not self.log.active:
            return
        ds = sorted(self.cac_ung_vien, reverse=True)
        self.log.line(f"      Bước 2: đã xét {so_thuoc_tinh} thuộc tính, {sum(c[3] for c in ds):,} ngưỡng; "
                      f"5 thuộc tính có Gain lớn nhất:")
        for g, f, t, so_nguong in ds[:5]:
            self.log.line(f"        {self.log.name(f):<50} ngưỡng tốt nhất <= {t:.6g}  Gain = {g:.6f}  "
                          f"({so_nguong} ngưỡng thử)")

    def la_khong_chia(self, f, weighted_gain):
        """Nút thành lá vì không có cách chia nào đủ tốt."""
        if self.log.active:
            self._la("không có cách chia nào làm giảm độ hỗn loạn" if f is None else
                     f"(n_nút/n)·Gain = {weighted_gain:.6f} < min_impurity_decrease = {self.model.min_impurity_decrease}")

    def chia(self, f, t, gain, weighted_gain, children):
        """children: [(nút trái, chỉ số mẫu), (nút phải, chỉ số mẫu)]."""
        log = self.log
        if not log.active:
            return
        (trai, mau_trai), (phai, mau_phai) = children
        ten, cha = log.name(f).split(" (#")[0], self.duong_di.get(self.node, "gốc")
        self.duong_di[trai] = f"{cha} > {ten} <= {t:.4g}".replace("gốc > ", "")
        self.duong_di[phai] = f"{cha} > {ten} > {t:.4g}".replace("gốc > ", "")
        log.line(f"      Bước 3: CHIA theo {log.name(f)} <= {t:.6g}  (Gain = {gain:.6f}, (n_nút/n)·Gain = "
                 f"{weighted_gain:.6f}) -> nút trái #{trai}: {len(mau_trai):,} mẫu, nút phải #{phai}: {len(mau_phai):,} mẫu")

    def ket_thuc(self):
        log, md = self.log, self.model
        if not log.active:
            return
        log.line("")
        log.step(f"Kết thúc dựng cây: {md.node_count_} nút, {md.get_n_leaves()} lá, độ sâu {md.get_depth()}")
        log.line("    Độ quan trọng thuộc tính (tổng (n_nút/n)·Gain tại các nút chia theo thuộc tính đó, chuẩn hóa tổng = 1):")
        for f in np.argsort(md.feature_importances_)[::-1]:
            if md.feature_importances_[f] > 0:
                log.line(f"      {log.name(int(f)):<50} {md.feature_importances_[f]:.4f}")
