"""Trang phụ: 5 task, model đang dùng và điểm trên tập validation."""
import pandas as pd

from mo_hinh import model_label
from ui_common import Page, fill_tree, note, table_card

from src import runs, tasks

METRIC = {"f1": "F1", "f1_macro": "F1 trung bình các lớp", "mae": "Sai số tuyệt đối trung bình (MAE)", "pr_auc": "PR-AUC"}
KIND = {"binary": "Phân loại 2 lớp", "multiclass": "Phân loại 3 lớp", "regression": "Hồi quy"}


class ModelPage(Page):
    TITLE = "Thông tin mô hình"
    DESC = "Mỗi task có một nhãn và một model train riêng. Điểm đo trên tập validation."
    COLUMNS = {"task": ("Task", 145, None), "loai": ("Loại", 105, None), "nhan": ("Nhãn", 95, None),
               "model": ("Model", 185, None), "chi_so": ("Chỉ số chính", 205, None),
               "diem": ("Validation", 75, "{:.4f}"), "ung_dung": ("Khi kết luận", 95, "{:.4f}"), "moc": ("Mốc đoán bừa", 100, "{:.4f}"),
               "run": ("Mã phiên bản", 225, None)}

    def __init__(self, master, models):
        super().__init__(master, models)
        frame, tree = table_card(self, height=len(tasks.TASKS))
        frame.pack(fill="x")
        rows = []
        for t, s in tasks.TASKS.items():
            base = [m["val"][s["metric"]] for m in runs.list_runs(t) if m["algo"] == "dummy" and "val" in m]
            rows.append({"task": f"{s['so']}. {s['name']}", "loai": KIND[s["kind"]], "nhan": s["label"],
                         "model": model_label(t), "chi_so": METRIC[s["metric"]],
                         "diem": models.meta[t]["val"][s["metric"]], "ung_dung": models.meta[t].get("val_ung_dung", models.meta[t]["val"])[s["metric"]],
                         "moc": base[-1] if base else float("nan"),
                         "run": models.meta[t]["source_run"]})
        fill_tree(tree, pd.DataFrame(rows), self.COLUMNS)
        note(self, "MAE càng thấp càng tốt, các chỉ số khác càng cao càng tốt. "
                   "Validation: điểm của model lúc chọn. Khi kết luận: điểm theo đúng xác suất và ngưỡng ứng dụng đang dùng. "
                   "Mốc đoán bừa là mô hình không nhìn vào dữ liệu nhập, chỉ dựa trên phân bố nhãn.", pady=(10, 0))
