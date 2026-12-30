"""Vẽ các sơ đồ Chương 3 ở đúng khổ in 16 cm."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon

OUT = Path(__file__).with_name("hinh")
INK = "#173850"
DATA, PREP, MODEL, RESULT = "#FFF1C7", "#E1F0FC", "#DEF2E4", "white"


def canvas(height):
    fig = plt.figure(figsize=(16 / 2.54, height / 2.54), dpi=240)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 16), ylim=(height, 0))
    ax.axis("off")
    return ax


def text(ax, x, y, body, **kwargs):
    return ax.text(x, y, body, ha="center", va="center", family="Times New Roman",
                   fontsize=10, color=INK, linespacing=1.12, **kwargs)


def box(ax, x, y, w, h, color, title, body=""):
    shape = "round,pad=0,rounding_size=0.2" if color == DATA else "square,pad=0"
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle=shape,
                               fc=color, ec=INK, lw=1.4 if color == RESULT else .8))
    lines = body.count("\n") + 1 if body else 0
    for s, cy, weight in [(title, y - lines * .215, "bold"), (body, y + (.215 if title else 0), "normal")]:
        if s:
            label = text(ax, x, cy, s, fontweight=weight)
            bounds = label.get_window_extent(ax.figure.canvas.get_renderer()).transformed(ax.transData.inverted())
            assert bounds.width < w - .12 and abs(bounds.height) + 2 * abs(cy - y) < h, s


def arrow(ax, *points):
    """Nối các điểm theo thứ tự, đặt đầu mũi tên ở đoạn cuối."""
    if len(points) > 2:
        ax.plot(*zip(*points[:-1]), color=INK, lw=1)
    ax.annotate("", points[-1], points[-2],
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=1, shrinkA=0, shrinkB=1))


def save(ax, name):
    OUT.mkdir(exist_ok=True)
    ax.figure.savefig(OUT / name)
    plt.close(ax.figure)


def architecture():
    rows = [
        ("Dữ liệu\ngốc", DATA, 1.1,
         ("Đơn đặt phòng", "Ngày đến, giá, số đêm, loại cọc"),
         ("Đánh giá của khách", "Nội dung nhận xét tiếng Anh")),
        ("Tiền\nxử lý", PREP, 1.1,
         ("Chuẩn hóa mã, tạo đặc trưng", "Tổng số khách, số đêm, ngày đặt"),
         ("Chuẩn hóa văn bản", "Chữ thường, ký tự lỗi, phủ định")),
        ("Biến đổi\nđặc trưng", PREP, 1.1,
         ("One-hot Encoding", "Giữ nguyên biến số"),
         ("TF-IDF", "Bổ sung thống kê cho Task 3 và Task 4")),
        ("Mô hình", MODEL, 2.0,
         ("Dự đoán hủy phòng", "Task 1: Có hủy không (Random Forest)\nTask 2: Thời điểm hủy (Random Forest)"),
         ("Phân tích đánh giá", "Task 3: Số sao (Lasso)\nTask 4: Cảm xúc (Softmax)\n"
          "Task 5: Cần phản hồi gấp (Logistic)")),
        ("Hậu\nxử lý", PREP, 1.55,
         ("Hiệu chỉnh và ghép xác suất", "Mức rủi ro, khả năng hủy sát ngày,\ntiền nguy cơ mất, việc nên làm"),
         ("Đối chiếu ba dự đoán", "Số sao, cảm xúc, cờ khẩn,\ncảnh báo mâu thuẫn")),
        ("Ứng dụng", RESULT, 1.1,
         ("Kiểm tra một đơn", "Danh sách đơn sắp đến"),
         ("Kiểm tra một đánh giá", "Tổng hợp đánh giá")),
    ]
    gap = .56
    ax = canvas(sum(row[2] for row in rows) + gap * (len(rows) - 1) + .3)
    top = .15
    for i, (name, color, h, *cells) in enumerate(rows):
        text(ax, 1, top + h / 2, name, fontweight="bold")
        for x, cell in zip((5.35, 12.45), cells):
            box(ax, x, top + h / 2, 6.75, h, color, *cell)
            if i < len(rows) - 1:
                arrow(ax, (x, top + h), (x, top + h + gap))
        top += h + gap
    save(ax, "kien_truc.png")


def workflow():
    rows = [
        ("1. Thu thập dữ liệu và xác định bài toán", DATA,
         ("Đơn đặt phòng", "119.390 dòng, 32 cột"), ("Đánh giá", "150.000 dòng, 2 cột")),
        ("2. Phân tích khám phá dữ liệu (EDA)", PREP,
         ("", "Đơn trùng, giá trị thiếu,\ntỷ lệ hủy và thời điểm hủy"),
         ("", "Phân bố số sao, độ dài nhận xét,\ntừ phủ định và tỷ lệ khẩn")),
        ("3. Tiền xử lý: làm sạch, tạo nhãn và tạo đặc trưng", PREP,
         ("", "Loại đơn trùng và đơn không hợp lệ;\ntính số khách, số đêm, ngày đặt"),
         ("", "Chuẩn hóa chữ và phủ định;\nxác định cảm xúc và nhãn khẩn")),
        ("4. Chia tập train, validation và test (70/15/15)", PREP,
         ("", "Phân tầng theo bốn lớp;\ngiữ cùng tập các đơn giống nhau"),
         ("", "Phân tầng theo số sao")),
        ("5. Biến đổi đặc trưng (chỉ học trên tập train)", PREP,
         ("", "One-hot Encoding;\ngộp các mã ít gặp"),
         ("", "TF-IDF; điều chỉnh thang đo\ncủa các thống kê văn bản")),
    ]
    ax = canvas(18.25)
    top = .1
    for name, color, left, right in rows:
        ax.add_patch(FancyBboxPatch((1.25, top), 13.5, 1.85, boxstyle="square,pad=0",
                                    fc="#F7F9FB", ec=INK, lw=.6))
        text(ax, 8, top + .3, name, fontweight="bold")
        for x, cell in [(4.7, left), (11.3, right)]:
            box(ax, x, top + 1.15, 6.35, 1.1, color, *cell)
        last_center = top + 1.15
        arrow(ax, (8, top + 1.85), (8, top + 2.3))
        top += 2.3
    steps = [
        (MODEL, "6. Huấn luyện trên tập train", "Huấn luyện Dummy và mô hình chính, lưu từng lần chạy"),
        (PREP, "7. Đánh giá trên tập validation và tinh chỉnh", "Đối chiếu với tập train và baseline"),
        (PREP, "8. Hậu xử lý và chốt mô hình", "Hiệu chỉnh xác suất, chọn ngưỡng và lưu pipeline"),
    ]
    for i, step in enumerate(steps, 6):
        box(ax, 8, top + .55, 11, 1.1, *step)
        if i == 7:
            y = top + .55
            arrow(ax, (13.5, y), (15.3, y), (15.3, last_center), (14.75, last_center))
            text(ax, 15.63, (last_center + y) / 2, "Thử cấu hình khác", rotation=90)
        if i < 8:
            arrow(ax, (8, top + 1.1), (8, top + 1.6))
            top += 1.6
    for x, step in [(4.7, (PREP, "9. Đánh giá trên tập test", "Đánh giá độc lập sau khi chốt\n(chưa thực hiện)")),
                    (11.3, (RESULT, "10. Đưa vào ứng dụng", "Dự đoán hủy phòng và\nphân tích đánh giá"))]:
        arrow(ax, (x, top + 1.1), (x, top + 1.7))
        box(ax, x, top + 2.5, 6.2, 1.6, *step)
    save(ax, "vong_doi.png")


def training():
    ax = canvas(16.5)

    def ask(x, y, w, h, body):
        ax.add_patch(Polygon([(x, y - h / 2), (x + w / 2, y), (x, y + h / 2), (x - w / 2, y)],
                             fc="white", ec=INK, lw=.8))
        text(ax, x, y, body)

    def labels(items):
        for tx, ty, s in items:
            text(ax, tx, ty, s, fontstyle="italic")

    ax.plot([7.75, 7.75], [.1, 16.4], color="#B8C4CE", lw=.8, ls=(0, (4, 3)))
    text(ax, 3.85, .32, "(a) Dựng một cây trong Random Forest", fontweight="bold")
    text(ax, 12, .32, "(b) Mini-batch Gradient Descent", fontweight="bold")

    x, leaf = 3.1, 6.7
    box(ax, x, 1.35, 4.7, 1.1, DATA, "", "Mẫu Bootstrap từ tập train\nđưa vào nút gốc")
    box(ax, x, 2.95, 4.7, .9, PREP, "", "Lấy một nút chưa xét")
    ask(x, 5, 5.2, 2.1, "Nút thuần hoặc\nđạt giới hạn?")
    box(ax, x, 7.35, 4.7, 1.5, PREP, "", "Chọn ngẫu nhiên đặc trưng,\nthử các ngưỡng và tính\nmức giảm độ hỗn tạp G")
    ask(x, 9.7, 4.5, 2.1, "Có cách chia\nvới G > 0?")
    box(ax, x, 11.9, 4.7, 1.1, PREP, "", "Chia theo G lớn nhất,\nthêm hai nút con")
    ask(x, 13.8, 4.2, 1.6, "Còn nút?")
    box(ax, x, 15.7, 4.7, 1.1, RESULT, "Cây đã huấn luyện")
    box(ax, leaf, 9.7, 1.6, 1.2, PREP, "", "Giữ nút\nlàm lá")
    for a, b in [(1.9, 2.5), (3.4, 3.95), (6.05, 6.6), (8.1, 8.65), (10.75, 11.35), (12.45, 13), (14.6, 15.15)]:
        arrow(ax, (x, a), (x, b))
    arrow(ax, (5.7, 5), (leaf, 5), (leaf, 9.1))
    arrow(ax, (5.35, 9.7), (5.9, 9.7))
    arrow(ax, (leaf, 10.3), (leaf, 13.8), (5.2, 13.8))
    arrow(ax, (1, 13.8), (.2, 13.8), (.2, 2.95), (.75, 2.95))
    labels([(6.15, 4.74, "Có"), (3.85, 6.32, "Không"), (5.28, 9.12, "Không"),
            (3.6, 11.05, "Có"), (.65, 13.5, "Có"), (3.85, 14.87, "Không")])

    x, back = 11.1, 15.9
    box(ax, x, 1.3, 5, 1, DATA, "", "Tập train; khởi tạo W, b bằng 0")
    ask(x, 3, 4.4, 1.4, "Còn epoch?")
    box(ax, x, 4.95, 5, 1.5, PREP, "", "Xáo trộn, chia batch;\ntính đạo hàm và cập nhật W, b\ntheo từng batch")
    box(ax, x, 6.6, 5, .9, PREP, "", "Tính hàm mục tiêu J")
    ask(x, 8.25, 3.6, 1.4, "Phân kỳ?")
    box(ax, 14.55, 8.25, 2.15, 1.8, RESULT, "", "Khôi phục\nW, b tốt nhất\nđã lưu")
    ask(x, 10.2, 5.3, 1.5, "J < J tốt nhất − tol?")
    ask(x, 12.2, 5.3, 1.5, "Đã chờ 5 epoch?")
    ask(x, 14.2, 5.3, 1.5, "Giảm được η?")
    box(ax, x, 15.95, 5, .9, RESULT, "Giữ W, b của epoch cuối")
    for a, b in [(1.8, 2.3), (3.7, 4.2), (5.7, 6.15), (7.05, 7.55), (8.95, 9.45),
                 (10.95, 11.45), (12.95, 13.45), (14.95, 15.5)]:
        arrow(ax, (x, a), (x, b))
    arrow(ax, (8.9, 3), (8.05, 3), (8.05, 15.95), (8.6, 15.95))
    arrow(ax, (12.9, 8.25), (13.475, 8.25))
    for y in (10.2, 12.2):
        ax.plot([13.75, back], [y, y], color=INK, lw=1)
    arrow(ax, (13.75, 14.2), (back, 14.2), (back, 3), (13.3, 3))
    labels([(8.55, 2.7, "Không"), (11.6, 3.95, "Có"), (13.15, 7.95, "Có"),
            (11.8, 9.2, "Không"), (14.55, 9.95, "Có, lưu W, b"), (11.8, 11.2, "Không"),
            (14.6, 11.93, "Không"), (11.6, 13.2, "Có"), (14.7, 13.93, "Có, η ← η/5"),
            (11.8, 15.22, "Không")])
    save(ax, "luu_do_huan_luyen.png")


if __name__ == "__main__":
    architecture()
    workflow()
    training()
