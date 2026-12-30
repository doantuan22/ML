"""Vẽ hai hình Chương 3 ở đúng khổ in 16 cm."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).with_name("hinh")
INK = "#173850"
DATA, PREP, MODEL, RESULT = "#FFF1C7", "#E1F0FC", "#DEF2E4", "white"


def canvas(height):
    fig = plt.figure(figsize=(16 / 2.54, height / 2.54), dpi=240)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 16), ylim=(height, 0))
    ax.axis("off")
    return ax


def box(ax, x, y, w, h, color, title, body=""):
    shape = "round,pad=0,rounding_size=0.22" if color == DATA else "square,pad=0"
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle=shape,
                               fc=color, ec=INK, lw=1.4 if color == RESULT else 0.8))
    n = body.count("\n") + 1 if body else 0
    for text, cy, weight in [(title, y - n * .215, "bold"), (body, y + .235, "normal")]:
        if text:
            label = ax.text(x, cy, text, ha="center", va="center", family="Times New Roman",
                            fontsize=10, fontweight=weight, color=INK, linespacing=1.18)
            bounds = label.get_window_extent(ax.figure.canvas.get_renderer())
            assert bounds.width < ax.bbox.width * (w - .12) / 16, text


def arrow(ax, x, y, end_x, end_y):
    ax.annotate("", (end_x, end_y), (x, y),
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=1, shrinkA=1, shrinkB=1))


def save(ax, name):
    OUT.mkdir(exist_ok=True)
    ax.figure.savefig(OUT / name)
    plt.close(ax.figure)


def architecture():
    ax = canvas(13.65)
    columns = [
        [("Đơn đặt phòng", "Một dòng cho mỗi đơn"),
         ("Đặc trưng đơn", "Thông tin đặt phòng,\nlịch, đại lý và lịch sử"),
         ("Ba mô hình phân loại", "Random Forest: hủy (144),\nthời điểm hủy (69)\nDecision Tree (96), 47 lá"),
         ("Hiệu chỉnh xác suất", "p = P(hủy)\nq = P(Sát ngày | hủy)"),
         ("Tiền có thể mất", "p × q × giá trị đơn\nNon Refund: bằng 0"),
         ("Xử lý đơn", "Ưu tiên liên hệ khách")],
        [("Bảng theo đêm", "Từ đơn chưa bỏ trùng"),
         ("Phòng đang giữ", "Theo khách sạn, đêm\nvà thời điểm quan sát"),
         ("Đặc trưng theo đêm", "Số phòng đang giữ,\nbiến động đặt phòng\nvà thông tin lịch"),
         ("Số hủy dự kiến", "Cộng p của các đơn\nđang giữ, khách chưa đến"),
         ("Ba mô hình Ridge", "Mốc 7, 14 và 30 ngày\n33 đặc trưng mỗi mốc"),
         ("Nhận thêm đơn", "Trừ dự báo và biên an toàn\nkhỏi sức chứa")],
        [("Đánh giá của khách", "Một dòng cho mỗi bài"),
         ("Chuẩn hóa văn bản", "Giữ nghĩa phủ định,\nsửa ký tự lỗi"),
         ("Đặc trưng văn bản", "TF-IDF cho từ và cụm từ;\nbổ sung thống kê theo\ntừng mô hình"),
         ("Ba mô hình tuyến tính", "Logistic (10.000)\nSoftmax (20.007)\nLasso (10.004)"),
         ("Xử lý đầu ra", "Ngưỡng khẩn: 0,2016\nGiới hạn sao từ 1 đến 5"),
         ("Phản hồi khách", "Ưu tiên đánh giá khẩn")],
    ]
    for i, column in enumerate(columns):
        x = 2.5 + i * 5.5
        top = .08
        for j, ((title, body), h) in enumerate(zip(column, [1.25, 1.65, 2.12, 2.12, 1.7, 1.7])):
            color = [DATA, PREP, PREP, PREP, PREP, RESULT][j]
            if (i, j) in {(0, 2), (1, 4), (2, 3)}:
                color = MODEL
            if j:
                arrow(ax, x, top - .58, x, top)
            box(ax, x, top + h / 2, 4.85, h, color, title, body)
            if (i, j) == (0, 3):
                arrow(ax, x + 2.425, top + h / 2, x + 3.075, top + h / 2)
            top += h + .58
    save(ax, "kien_truc.png")


def workflow():
    ax = canvas(12.15)
    steps = [
        (DATA, "1. Làm sạch và tạo nhãn", "Đơn đặt phòng, đêm lưu trú và đánh giá"),
        (PREP, "2. Chia tập", "Theo nhóm đơn, thời gian hoặc số sao"),
        (PREP, "3. Tạo đặc trưng", "Học phép biến đổi trên tập train"),
        (MODEL, "4. Huấn luyện", "Lưu từng cấu hình và mô hình tương ứng"),
        (PREP, "5. Chọn cấu hình", "So sánh theo chỉ số chính trên tập validation"),
        (PREP, "6. Chốt mô hình", "Hiệu chỉnh, chọn ngưỡng và lưu pipeline"),
        (RESULT, "7. Đưa vào ứng dụng", "Xử lý đơn, dự báo phòng và sắp xếp đánh giá"),
    ]
    for i, step in enumerate(steps):
        y = .68 + 1.8 * i
        if i:
            arrow(ax, 6, y - 1.2, 6, y - .6)
        box(ax, 6, y, 10, 1.2, *step)
    ax.plot([11, 13, 13], [9.68, 9.68, 8.36], color=INK, lw=1)
    ax.plot([13, 13], [5.6, 4.28], color=INK, lw=1)
    arrow(ax, 13, 4.28, 11, 4.28)
    box(ax, 13, 6.98, 3.75, 2.76, DATA, "Riêng Ridge", "Dùng xác suất\nhủy đã chốt để\ntạo đặc trưng\nsố hủy dự kiến")
    save(ax, "vong_doi.png")


if __name__ == "__main__":
    architecture()
    workflow()
