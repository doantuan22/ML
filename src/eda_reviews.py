"""EDA bộ TripAdvisor Hotel Reviews.
Chạy: python -m src.eda_reviews
Chỉ đếm và mô tả. Kết quả: phần 'reviews' trong reports/eda_summary.md + biểu đồ trong reports/figures/."""
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

from src.report_utils import RAW_DIR, md_table, plt, save_fig, write_section

NEGATIONS = ["not", "no", "never", "nothing", "n't"]


def to_binary(r):
    return "Tiêu cực" if r <= 2 else ("Tích cực" if r >= 4 else None)


def to_three(r):
    return "Tiêu cực" if r <= 2 else ("Trung lập" if r == 3 else "Tích cực")


def main():
    df = pd.read_csv(RAW_DIR / "tripadvisor_hotel_reviews.csv")
    df["Review"] = df["Review"].fillna("").astype(str)
    out = ["## 2. TripAdvisor Hotel Reviews",
           f"- Kích thước: **{len(df):,} dòng × {df.shape[1]} cột** ({', '.join(df.columns)})",
           f"- Review rỗng: {(df.Review.str.strip() == '').sum()}",
           f"- Review trùng nội dung: {df.Review.duplicated().sum()}",
           f"- Giá trị thiếu: {int(df.isna().sum().sum())}"]

    # 1. Rating và nhãn
    rating = df.Rating.value_counts().sort_index()
    out += ["\n### Rating", md_table(pd.DataFrame({"so_dong": rating, "ty_le": rating / len(df)}))]

    b = df.Rating.map(to_binary).dropna()
    out += [f"\n### B1a nhị phân (bỏ 3 sao, còn {len(b):,} dòng)",
            md_table(b.value_counts(normalize=True).rename("ty_le").to_frame())]
    t = df.Rating.map(to_three)
    out += ["\n### B1b 3 mức", md_table(t.value_counts(normalize=True).rename("ty_le").to_frame())]

    # 2. Độ dài review
    df["n_words"] = df.Review.str.split().str.len()
    ln = df.groupby("Rating").n_words.describe()[["mean", "50%", "min", "max"]]
    out += ["\n### Số từ mỗi review theo Rating", md_table(ln, "{:.1f}")]

    # 3. Từ phủ định: kiểm tra còn trong dữ liệu (lý do không dùng stop_words='english')
    rows = {}
    for w in NEGATIONS:
        pat = re.compile(rf"\b{re.escape(w)}\b" if w != "n't" else r"n't")
        has = df.Review.str.contains(pat)
        rows[w] = {"ty_le_review_co_tu": has.mean(),
                   "ty_le_tieu_cuc_khi_co": (df.Rating[has] <= 2).mean() if has.any() else np.nan}
    out += ["\n### Từ phủ định", md_table(pd.DataFrame(rows).T)]

    # 4. Từ đặc trưng mỗi phía (log-odds tần suất, không dùng stop_words)
    sub = df[df.Rating != 3]
    y = (sub.Rating >= 4).to_numpy()
    cv = CountVectorizer(binary=True, min_df=20)
    X = cv.fit_transform(sub.Review)
    vocab = np.array(cv.get_feature_names_out())
    p_pos = (np.asarray(X[y].sum(0)).ravel() + 1) / (y.sum() + 2)
    p_neg = (np.asarray(X[~y].sum(0)).ravel() + 1) / ((~y).sum() + 2)
    lo = np.log(p_pos / p_neg)
    top_pos, top_neg = vocab[np.argsort(-lo)[:20]], vocab[np.argsort(lo)[:20]]
    out += [f"\n### Từ đặc trưng (min_df=20, từ vựng {len(vocab):,} từ)",
            "- Tích cực: " + ", ".join(top_pos),
            "- Tiêu cực: " + ", ".join(top_neg)]

    write_section("reviews", "\n".join(out))

    # 5. Biểu đồ
    fig, ax = plt.subplots(figsize=(6, 4))
    rating.plot.bar(ax=ax)
    ax.set(title="Số review theo Rating", xlabel="Rating", ylabel="số review")
    save_fig(fig, "reviews_rating.png")

    fig, ax = plt.subplots(figsize=(6, 4))
    df.boxplot(column="n_words", by="Rating", ax=ax, showfliers=False)
    ax.set(title="Số từ mỗi review theo Rating", xlabel="Rating", ylabel="số từ")
    fig.suptitle("")
    save_fig(fig, "reviews_length_by_rating.png")
    print("Đã lưu 2 biểu đồ vào reports/figures/")


if __name__ == "__main__":
    main()
