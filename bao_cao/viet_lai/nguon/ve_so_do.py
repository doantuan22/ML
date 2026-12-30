"""Vẽ các sơ đồ Chương 3 ở đúng khổ in 16 cm."""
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
    """Sáu tầng từ trên xuống, ba cột theo loại dữ liệu; đường nét đứt là chỗ duy nhất hai cột dùng kết quả của nhau."""
    w, lanes = 4.1, [3.95, 9.1, 13.85]
    mid = (lanes[0] + lanes[1]) / 2
    rows = [
        ("Dữ liệu\ngốc", 1.05, DATA, None),
        ("Tiền\nxử lý", 1.45, PREP, [
            ("Bảng đơn", "Mỗi dòng là một đơn\nvà các đặc trưng"),
            ("Bảng theo đêm", "Mỗi dòng là một khách sạn\ntrong một đêm"),
            ("Bảng đánh giá", "Mỗi dòng là một nhận xét\nđã chuẩn hóa chữ")]),
        ("Biến đổi\nđặc trưng", 1.05, PREP, [
            ("One-hot Encoding", "Giữ nguyên biến số"),
            ("Chuẩn hóa z-score", "One-hot Encoding"),
            ("TF-IDF", "Thêm thống kê khen, chê")]),
        ("Mô hình", 3.4, MODEL, [
            [("Xác suất hủy", "Random Forest"), ("Thời điểm hủy", "Random Forest"),
             ("Cây luật rủi ro", "Decision Tree")],
            [("Phòng 7 ngày", "Ridge Regression"), ("Phòng 14 ngày", "Ridge Regression"),
             ("Phòng 30 ngày", "Ridge Regression")],
            [("Đánh giá khẩn", "Logistic Regression"), ("Cảm xúc", "Softmax Regression"),
             ("Số sao", "Lasso Regression")]]),
        ("Hậu\nxử lý", 1.45, PREP, [
            ("Đánh giá rủi ro", "Mức rủi ro, hành động,\ntiền có thể mất"),
            ("Tính chỗ còn nhận", "Sức chứa trừ dự báo\nvà biên an toàn"),
            ("Lọc đánh giá khẩn", "So xác suất khẩn\nvới ngưỡng")]),
        ("Ứng dụng", 1.45, RESULT, [
            ("Đơn sắp đến", "Danh sách đơn cần\nliên hệ trước"),
            ("Dự báo phòng", "Số đơn nhận thêm\ntrong 30 đêm tới"),
            ("Tổng hợp đánh giá", "Danh sách nhận xét\ncần phản hồi gấp")]),
    ]
    pad, gap = .1, .42
    ax = canvas(sum(r[1] for r in rows) + len(rows) * 2 * pad + (len(rows) - 1) * gap + .1)
    top, centers = .05, []
    for i, (name, h, color, cells) in enumerate(rows):
        bottom = top + h + 2 * pad
        y = (top + bottom) / 2
        centers.append(y)
        ax.add_patch(FancyBboxPatch((.05, top), 15.9, bottom - top, boxstyle="square,pad=0", fc="#F4F6F8", ec="none",
                                    zorder=0))
        ax.text(.93, y, name, ha="center", va="center", family="Times New Roman", fontsize=10.5, fontweight="bold",
                color=INK, linespacing=1.18)
        if cells is None:
            box(ax, mid, y, lanes[1] - lanes[0] + w, h, color, "Đơn đặt phòng", "Ngày đến, số đêm, giá, kênh đặt, đặt cọc")
            box(ax, lanes[2], y, w, h, color, "Đánh giá của khách", "Nội dung nhận xét")
        for x, item in zip(lanes, cells or []):
            if isinstance(item, list):
                ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="square,pad=0", fc="white", ec=INK,
                                            lw=.8))
                for j, model in enumerate(item):
                    box(ax, x, y + (j - 1) * 1.1, w - .3, .98, color, *model)
            else:
                box(ax, x, y, w, h, color, *item)
        if i < len(rows) - 1:
            for x in lanes:
                arrow(ax, x, bottom - pad, x, bottom + gap + pad)
        top = bottom + gap
    # xác suất hủy của từng đơn đi sang bảng theo đêm
    start, turn, y = lanes[0] + w / 2 - .15, (lanes[0] + lanes[1]) / 2 + .2, centers[3] - 1.1
    ax.plot([start, turn, turn], [y, y, centers[1]], color=INK, lw=1.2, ls=(0, (4, 2)))
    arrow(ax, turn, centers[1], lanes[1] - w / 2, centers[1])
    ax.text(turn - .27, (centers[1] + y) / 2, "Xác suất hủy", rotation=90, ha="center", va="center",
            family="Times New Roman", fontsize=10, color=INK)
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


def training():
    """Lưu đồ huấn luyện: (a) dựng cây, (b) gradient descent. Hình thoi là điều kiện, ô bo tròn là đầu vào và kết quả."""
    from matplotlib.patches import Polygon
    ax = canvas(15.9)

    def text(x, y, body, **kw):
        return ax.text(x, y, body, ha="center", va="center", family="Times New Roman", fontsize=10, color=INK,
                       linespacing=1.18, **kw)

    def step(x, y, w, h, body, color=PREP):
        shape = "square,pad=0" if color == PREP else "round,pad=0,rounding_size=0.3"
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle=shape, fc=color, ec=INK,
                                    lw=1.4 if color == RESULT else .8))
        text(x, y, body)

    def ask(x, y, w, h, body):
        ax.add_patch(Polygon([(x, y - h / 2), (x + w / 2, y), (x, y + h / 2), (x - w / 2, y)], fc="white", ec=INK, lw=.8))
        text(x, y, body)

    def route(*pts):
        """Đường gấp khúc, đoạn cuối có mũi tên."""
        if len(pts) > 2:
            ax.plot(*zip(*pts[:-1]), color=INK, lw=1)
        arrow(ax, *pts[-2], *pts[-1])

    ax.plot([7.75, 7.75], [.1, 15.8], color="#B8C4CE", lw=.8, ls=(0, (4, 3)))
    text(3.7, .3, "(a) Decision Tree", fontweight="bold")
    text(12, .3, "(b) Mini-batch Gradient Descent", fontweight="bold")

    # (a) cột chính x = 3, lá ở x = 6.7, vòng lặp bên trái x = .3
    x, leaf = 3.0, 6.7
    step(x, 1.3, 4.4, 1.0, "Tập train tại nút gốc", DATA)
    step(x, 3.0, 4.4, 1.0, "Lấy một nút chưa xét")
    ask(x, 5.05, 4.6, 2.1, "Thuần nhất hoặc\nchạm giới hạn?")
    step(x, 7.2, 4.4, 1.2, "Thử các cách chia (j, t),\ntính mức giảm G")
    ask(x, 9.25, 4.0, 1.9, "Có cách chia\ncho G > 0?")
    step(x, 11.35, 4.4, 1.2, "Chia theo G lớn nhất,\nthêm hai nút con")
    ask(x, 13.2, 4.0, 1.5, "Còn nút?")
    step(x, 14.95, 4.4, .9, "Cây đã huấn luyện", RESULT)
    step(leaf, 9.25, 1.5, 1.2, "Giữ nút\nlàm lá")
    for a, b in [(1.8, 2.5), (3.5, 4.0), (6.1, 6.6), (7.8, 8.3), (10.2, 10.75), (11.95, 12.45), (13.95, 14.5)]:
        arrow(ax, x, a, x, b)
    route((x + 2.3, 5.05), (leaf, 5.05), (leaf, 8.65))
    route((x + 2.0, 9.25), (leaf - .75, 9.25))
    route((leaf, 9.85), (leaf, 13.2), (x + 2.0, 13.2))
    route((x - 2.0, 13.2), (.3, 13.2), (.3, 3.0), (x - 2.2, 3.0))
    for tx, ty, t in [(5.75, 4.8, "Có"), (3.65, 6.33, "Không"), (5.35, 8.95, "Không"), (3.45, 10.45, "Có"),
                      (.72, 12.95, "Có"), (3.65, 14.2, "Không")]:
        text(tx, ty, t, fontstyle="italic")

    # (b) cột chính x = 11.3, vòng lặp bên phải x = 15.7, kết thúc bên trái x = 8.15
    x, back, end = 11.3, 15.7, 8.15
    step(x, 1.2, 4.8, 1.0, "Tập train; W, b bằng 0", DATA)
    ask(x, 2.85, 4.0, 1.4, "Còn epoch?")
    step(x, 4.65, 4.8, 1.2, "Xáo trộn tập train,\nchia thành các batch")
    step(x, 6.4, 4.8, 1.2, "Với mỗi batch: tính đạo hàm,\ncập nhật W và b")
    step(x, 7.95, 4.8, .9, "Tính hàm mục tiêu J")
    ask(x, 9.55, 4.8, 1.5, "J giảm quá mức ε?")
    ask(x, 11.55, 4.8, 1.5, "Đã chờ đủ r epoch?")
    ask(x, 13.55, 4.8, 1.5, "Còn giảm được η?")
    step(x, 15.35, 4.8, .9, "W, b đã huấn luyện", RESULT)
    for a, b in [(1.7, 2.15), (3.55, 4.05), (5.25, 5.8), (7.0, 7.5), (8.4, 8.8), (10.3, 10.8), (12.3, 12.8), (14.3, 14.9)]:
        arrow(ax, x, a, x, b)
    return_to = [(back, 2.85), (x + 2.0, 2.85)]
    ax.plot([x + 2.4, back], [9.55, 9.55], color=INK, lw=1)
    ax.plot([x + 2.4, back], [11.55, 11.55], color=INK, lw=1)
    route((x + 2.4, 13.55), (back, 13.55), *return_to)
    route((x - 2.0, 2.85), (end, 2.85), (end, 15.35), (x - 2.4, 15.35))
    for tx, ty, t in [(11.75, 3.78, "Có"), (8.75, 2.6, "Không"), (14.3, 9.3, "Có"), (11.95, 10.53, "Không"),
                      (14.5, 11.3, "Không"), (11.75, 12.53, "Có"), (14.7, 13.28, "Có, η ← η/5"),
                      (11.95, 14.58, "Không")]:
        text(tx, ty, t, fontstyle="italic")
    save(ax, "luu_do_huan_luyen.png")


if __name__ == "__main__":
    architecture()
    workflow()
    training()
