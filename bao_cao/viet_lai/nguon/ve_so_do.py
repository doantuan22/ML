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


def cell(ax, x, y, w, h, color, body):
    """Ô chỉ có nội dung, căn giữa."""
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="square,pad=0", fc=color, ec=INK, lw=.8))
    label = ax.text(x, y, body, ha="center", va="center", family="Times New Roman", fontsize=10, color=INK,
                    linespacing=1.18)
    bounds = label.get_window_extent(ax.figure.canvas.get_renderer())
    assert bounds.width < ax.bbox.width * (w - .12) / 16, body


def workflow():
    ax = canvas(18.85)
    left, right, mid = 1.35, 14.65, 8
    lanes = [3.6, 8, 12.4]                      # tâm ba cột dữ liệu
    # hàng theo từng loại dữ liệu: (tên bước, chiều cao ô, màu, nội dung ba cột)
    rows = [
        ("1. Thu thập dữ liệu", 1.2, DATA, [
            ("Đêm lưu trú", "Từ đơn chưa bỏ trùng"),
            ("Đơn đặt phòng", "119.390 dòng, 32 cột"),
            ("Đánh giá", "150.000 dòng, 2 cột")]),
        ("2. Phân tích khám phá dữ liệu (EDA)", 1.65, PREP, [
            ("", "Mùa vụ, đêm bất thường,\ntương quan với\nphòng đang giữ"),
            ("", "Thiếu, trùng, ngoại lệ,\ntỷ lệ hủy theo\ntừng đặc trưng"),
            ("", "Phân bố số sao, độ dài,\ntừ phủ định, lỗi ký tự")]),
        ("3. Tiền xử lý: làm sạch, tạo nhãn, tạo đặc trưng", 2.1, PREP, [
            ("", "Loại 21 đêm bất thường;\nđếm phòng có khách,\nphòng đang giữ,\nsố hủy dự kiến, lịch"),
            ("", "Bỏ trùng, bỏ đơn phi lý;\nnhãn hủy, thời điểm hủy;\nsố đêm, số khách, lịch,\nđại lý; loại cột rò rỉ"),
            ("", "Chuẩn hóa chữ, phủ định;\nnhãn khẩn, cảm xúc;\nthống kê khen, chê,\nphủ định, độ dài")]),
        ("4. Chia tập train, validation, test", 1.2, PREP, [
            ("", "Theo thời gian"),
            ("", "70/15/15, theo nhóm đơn\nvà phân tầng theo nhãn"),
            ("", "70/15/15, phân tầng\ntheo số sao")]),
        ("5. Biến đổi đặc trưng (chỉ học trên tập train)", 1.2, PREP, [
            ("", "Chuẩn hóa z-score,\nOne-hot Encoding"),
            ("", "One-hot Encoding,\ngộp nhóm ít gặp"),
            ("", "TF-IDF, đưa thống kê\nvề cùng thang")]),
    ]
    top, centers = .1, {}
    for i, (name, h, color, cells) in enumerate(rows):
        bottom = top + .62 + h + .16
        ax.add_patch(FancyBboxPatch((left, top), right - left, bottom - top, boxstyle="square,pad=0",
                                    fc="#F7F9FB", ec=INK, lw=.6))
        ax.text(mid, top + .33, name, ha="center", va="center", family="Times New Roman", fontsize=10.5,
                fontweight="bold", color=INK)
        for x, (title, body) in zip(lanes, cells):
            y = top + .62 + h / 2
            if title:
                box(ax, x, y, 4.1, h, color, title, body)
            else:
                cell(ax, x, y, 4.1, h, color, body)
        centers[i + 1] = top + .62 + h / 2
        arrow(ax, mid, bottom, mid, bottom + .36)
        top = bottom + .36
    steps = [
        (MODEL, "6. Huấn luyện trên tập train", "Dummy làm mốc, sau đó đến mô hình chính; lưu từng lần chạy"),
        (PREP, "7. Đánh giá trên tập validation và tinh chỉnh", "So theo chỉ số chính, đối chiếu với train và Dummy"),
        (PREP, "8. Hậu xử lý và chốt mô hình", "Hiệu chỉnh xác suất, chọn ngưỡng, tính biên an toàn"),
    ]
    for i, step in enumerate(steps):
        y = top + .51
        box(ax, mid, y, 10.2, 1.02, *step)
        centers[6 + i] = y
        top += 1.02
        if i < len(steps) - 1:
            arrow(ax, mid, top, mid, top + .34)
            top += .34
    # hai nhánh độc lập sau khi chốt
    y = top + .34 + .72
    for x, step in [(5.3, (PREP, "9. Đánh giá trên tập test", "Một lần, khi mọi lựa chọn\nđã cố định")),
                    (10.7, (RESULT, "10. Đưa vào ứng dụng", "Ưu tiên đơn, nhận thêm đơn,\nphản hồi đánh giá"))]:
        arrow(ax, x, top, x, y - .72)
        box(ax, x, y, 4.8, 1.44, *step)
    # bên phải: chưa đạt thì đổi cấu hình, quay lại bước 5
    ax.plot([13.1, 15.3, 15.3], [centers[7], centers[7], centers[5]], color=INK, lw=1)
    arrow(ax, 15.3, centers[5], right, centers[5])
    ax.text(15.62, (centers[5] + centers[7]) / 2, "Chưa đạt: đổi cấu hình", rotation=90, ha="center", va="center",
            family="Times New Roman", fontsize=10, color=INK)
    # bên trái: xác suất hủy đã chốt dùng cho cột đêm lưu trú ở bước 3
    ax.plot([2.9, .8, .8], [centers[8], centers[8], centers[3]], color=INK, lw=1)
    arrow(ax, .8, centers[3], lanes[0] - 2.05, centers[3])
    ax.text(.45, (centers[3] + centers[8]) / 2, "Xác suất hủy đã chốt: tính số hủy dự kiến cho Ridge", rotation=90,
            ha="center", va="center", family="Times New Roman", fontsize=10, color=INK)
    save(ax, "vong_doi.png")


if __name__ == "__main__":
    architecture()
    workflow()
