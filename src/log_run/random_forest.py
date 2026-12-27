"""Nhật ký huấn luyện Random Forest: mỗi cây một dòng (không ghi từng nút của từng cây vì quá lớn)."""
import numpy as np

from src.log_run import nhat_ky


class NhatKyRung:
    def __init__(self, model):
        self.log = nhat_ky.get()
        self.model = model

    def bat_dau(self, X, m):
        """m: số đặc trưng xét ngẫu nhiên ở mỗi nút."""
        self.log.step(f"Dữ liệu: {X.shape[0]:,} mẫu × {X.shape[1]} đặc trưng; mỗi nút xét ngẫu nhiên m = {m} đặc trưng")
        self.log.step(f"Bước 1-2: dựng {self.model.n_estimators} cây độc lập, "
                      f"mỗi cây trên một mẫu bootstrap {X.shape[0]:,} dòng")

    def cay(self, tree, unique):
        """Cây vừa dựng xong (đã thêm vào model.trees_); unique: tỷ lệ dòng khác nhau trong mẫu bootstrap."""
        self.log.line(f"cây {len(self.model.trees_):>3}: {unique:.1%} dòng khác nhau, {tree.node_count_:,} nút, "
                      f"{tree.get_n_leaves():,} lá, sâu {tree.get_depth()}")

    def ket_thuc(self):
        imp = self.model.feature_importances_
        self.log.step("Độ quan trọng đặc trưng (trung bình các cây):")
        for f in np.argsort(imp)[::-1][:20]:
            self.log.line(f"  {self.log.name(int(f)):<50} {imp[f]:.4f}")
