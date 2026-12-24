"""EDA bộ TripAdvisor Hotel Reviews (roadmap mục 2.3).
Chạy: python -m src.eda_reviews
Chỉ đếm và mô tả. Thống kê từ vựng (để chọn min_df, max_features) tính trên phần TRAIN của lần chia review.
Kết quả: phần 'reviews' trong docs/eda_summary.md + biểu đồ reviews_*.png trong reports/figures/."""
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer

from src.clean import clean_reviews, load_reviews_raw, split_reviews
from src.config import (SENTIMENT_CLASSES, TEXT_MAX_FEATURES, TEXT_MIN_DF, THEME_MAX_FEATURES,
                        THEME_MIN_DF)
from src.report_utils import md_table, pct, plt, save_fig, write_section

NEGATIONS = ["not", "no", "never", "nothing", "n't", "without"]
GROUPS = {"1-2 sao": [1, 2], "3 sao": [3], "4-5 sao": [4, 5]}


def top_frequent(texts, n=15):
    """Từ xuất hiện trong nhiều review nhất (bỏ stop word tiếng Anh chỉ để dễ đọc bảng)."""
    cv = CountVectorizer(binary=True, stop_words="english", min_df=5)
    X = cv.fit_transform(texts)
    df_ = np.asarray(X.sum(0)).ravel() / X.shape[0]
    order = np.argsort(-df_)[:n]
    return [f"{w} ({v:.0%})" for w, v in zip(cv.get_feature_names_out()[order], df_[order])]


def top_distinctive(texts, mask, n=20, min_df=20):
    """Từ đặc trưng của nhóm mask so với phần còn lại: log-odds tỷ lệ review chứa từ (làm trơn +1)."""
    cv = CountVectorizer(binary=True, min_df=min_df)
    X = cv.fit_transform(texts)
    vocab = cv.get_feature_names_out()
    a = (np.asarray(X[mask].sum(0)).ravel() + 1) / (mask.sum() + 2)
    b = (np.asarray(X[~mask].sum(0)).ravel() + 1) / ((~mask).sum() + 2)
    lo = np.log(a / b)
    return list(vocab[np.argsort(-lo)[:n]])


def main():
    raw = load_reviews_raw()
    df = clean_reviews(raw)
    df["split"] = split_reviews(df)
    tr = df[df.split == "train"]
    out = ["## 2. TripAdvisor Hotel Reviews",
           "### 1. Kích thước",
           f"- Kích thước: **{len(raw):,} dòng × {raw.shape[1]} cột** ({', '.join(raw.columns)})",
           f"- Giá trị thiếu: {int(raw.isna().sum().sum())}; review rỗng: {int((raw.Review.fillna('').str.strip() == '').sum())}; "
           f"review trùng nội dung: {int(raw.Review.duplicated().sum())}",
           f"- Review có chữ hoa trong dữ liệu gốc: {pct(raw.Review.str.contains('[A-Z]', regex=True).mean())} "
           "(vẫn gọi lower() cho chắc)",
           f"- Review có ký tự ngoài a-z, 0-9, khoảng trắng, dấu phẩy: {pct(raw.Review.str.contains(r'[^a-z0-9\s,]', regex=True).mean())}; "
           "phần lớn là dấu chấm, gạch nối, nháy đơn, gạch dưới và ký tự lỗi mã hóa (Ç, é, ...). "
           "Tokenizer mặc định của sklearn tự bỏ các ký tự này nên không cần xử lý riêng.",
           f"- Chia cứng: train {int((df.split == 'train').sum()):,} / validation {int((df.split == 'val').sum()):,} "
           f"/ test {int((df.split == 'test').sum()):,} (70/15/15, phân tầng theo Rating, random_state=42)"]

    # ------------------------------------------------------------ 2. Rating và nhãn
    rating = df.Rating.value_counts().sort_index()
    out += ["\n### 2. Phân bố Rating", md_table(pd.DataFrame({"so_review": rating, "ty_le": rating / len(df)})),
            f"- Rating trung bình {df.Rating.mean():.3f}, trung vị {df.Rating.median():.0f}, độ lệch chuẩn {df.Rating.std():.3f} "
            f"(mốc DummyRegressor(mean) cho so_sao có MAE ≈ {np.abs(df.Rating - df.Rating.mean()).mean():.3f} sao)."]
    urg = df.urgent.value_counts().sort_index()
    sen = df.sentiment.value_counts().reindex(SENTIMENT_CLASSES)
    out += ["\n**review_khan urgent (Rating ≤ 2)**", md_table(pd.DataFrame({"so_review": urg, "ty_le": urg / len(df)})),
            "\n**cam_xuc sentiment 3 mức**", md_table(pd.DataFrame({"so_review": sen, "ty_le": sen / len(df)})),
            f"- Lớp khẩn chiếm {pct(df.urgent.mean())} -> lệch; chọn mô hình review_khan theo PR-AUC, cam_xuc theo macro-F1. "
            "Mốc Dummy luôn đoán lớp đông: accuracy cam_xuc ≈ "
            f"{(df.sentiment == 'Tich_cuc').mean():.3f} nhưng macro-F1 thấp."]

    # ------------------------------------------------------------ 3. Độ dài
    df["n_words"] = df.Review.str.split().str.len()
    ln = df.groupby("Rating").n_words.describe(percentiles=[.5, .95])[["count", "mean", "50%", "95%", "min", "max"]]
    out += ["\n### 3. Số từ mỗi review theo Rating", md_table(ln, "{:.1f}"),
            f"- Tương quan Spearman số từ với Rating: {df.n_words.corr(df.Rating, method='spearman'):.3f} "
            "(review tiêu cực dài hơn một chút; độ dài không đủ để phân loại)."]

    # ------------------------------------------------------------ 4. Từ phủ định
    low = raw.Review.fillna("").str.lower()
    analyzer = CountVectorizer().build_analyzer()
    n_nt = int(low.str.count(r"(?:^|\s)n't\b").sum())
    rows = {}
    for w in NEGATIONS:
        pat = r"n't" if w == "n't" else rf"\b{re.escape(w)}\b"
        has = low.str.contains(pat, regex=True)
        rows[w] = {"ty_le_review_co_tu": has.mean(), "ty_le_khan_khi_co": df.urgent[has].mean() if has.any() else np.nan,
                   "ty_le_khan_khi_khong": df.urgent[~has].mean(),
                   "trong_stop_words_english": w in ENGLISH_STOP_WORDS}
    out += ["\n### 4. Từ phủ định (lý do không dùng stop_words='english' cho review_khan, cam_xuc, so_sao)",
            md_table(pd.DataFrame(rows).T, "{:.3f}"),
            "- Tính trên văn bản gốc (chữ thường), trước khi thay n't.",
            f"- Bộ dữ liệu tách rời 'n't' thành token riêng ({n_nt:,} lần, ví dụ 'did n't'). Tokenizer mặc định: "
            f"\"i did n't like it\" -> {analyzer('i did n\'t like it')} -> mất phủ định. "
            "Quyết định: khi làm sạch thay n't -> ' not' (src/clean.py: normalize_text)."]

    # ------------------------------------------------------------ 5. Top từ mỗi nhóm sao
    out.append("\n### 5. Top từ mỗi nhóm sao")
    out.append("\n**Từ xuất hiện trong nhiều review nhất (bỏ stop word chỉ để dễ đọc; % = tỷ lệ review chứa từ)**")
    for star in range(1, 6):
        out.append(f"- {star} sao: " + ", ".join(top_frequent(df.Review[df.Rating == star])))
    out.append("\n**Từ đặc trưng của nhóm so với phần còn lại (log-odds, min_df=20, giữ stop word)**")
    for name, stars in GROUPS.items():
        out.append(f"- {name}: " + ", ".join(top_distinctive(df.Review, df.Rating.isin(stars).to_numpy())))

    # ------------------------------------------------------------ 6. Từ vựng -> max_features
    cv1 = CountVectorizer(min_df=1).fit(tr.Review)
    cvm = CountVectorizer(min_df=TEXT_MIN_DF)
    Xm = cvm.fit_transform(tr.Review)
    freq = np.sort(np.asarray(Xm.sum(0)).ravel())[::-1]
    cov = {n: freq[:n].sum() / freq.sum() for n in [1000, 2000, 5000, 10000, 20000] if n <= len(freq)}
    bi = CountVectorizer(min_df=TEXT_MIN_DF, ngram_range=(1, 2)).fit(tr.Review)
    out += [f"\n### 6. Từ vựng trên train ({len(tr):,} review)",
            f"- Unigram min_df=1: {len(cv1.vocabulary_):,} từ; min_df={TEXT_MIN_DF}: **{len(cvm.vocabulary_):,} từ**",
            f"- Unigram + bigram min_df={TEXT_MIN_DF}: {len(bi.vocabulary_):,} cụm",
            "- Tỷ lệ lượt từ (token) được phủ bởi N từ phổ biến nhất (unigram, min_df=2):",
            md_table(pd.Series(cov, name="ty_le_token_duoc_phu").rename_axis("N"), "{:.3f}"),
            f"- max_features={TEXT_MAX_FEATURES:,} giữ {TEXT_MAX_FEATURES / len(cvm.vocabulary_):.0%} từ vựng min_df=2 "
            f"nhưng phủ {cov.get(TEXT_MAX_FEATURES, 1.0):.1%} lượt từ; phần bị bỏ là từ rất hiếm. Với unigram + bigram "
            f"chỉ giữ {TEXT_MAX_FEATURES / len(bi.vocabulary_):.1%} số cụm (các cụm phổ biến nhất)."]

    # ------------------------------------------------------------ 7. Dữ liệu cho PCA (chu_de_phan_nan)
    neg = tr[tr.urgent == 1]
    cvt = CountVectorizer(min_df=THEME_MIN_DF, stop_words="english").fit(neg.Review)
    out += ["\n### 7. Review 1-2 sao trong train (dữ liệu cho PCA chu_de_phan_nan)",
            f"- Số review 1-2 sao trong train: **{len(neg):,}** (1 sao: {int((neg.Rating == 1).sum()):,}, "
            f"2 sao: {int((neg.Rating == 2).sum()):,}); validation: {int(((df.split == 'val') & (df.urgent == 1)).sum()):,}; test: {int(((df.split == 'test') & (df.urgent == 1)).sum()):,}",
            f"- Từ vựng TF-IDF chủ đề (min_df={THEME_MIN_DF}, stop_words='english') trên tập này: "
            f"{len(cvt.vocabulary_):,} từ -> max_features={THEME_MAX_FEATURES:,}; ma trận đặc "
            f"{len(neg):,} × {min(THEME_MAX_FEATURES, len(cvt.vocabulary_)):,} "
            f"≈ {len(neg) * min(THEME_MAX_FEATURES, len(cvt.vocabulary_)) * 8 / 1e6:.0f} MB (float64), chạy PCA được trên CPU.",
            f"- Số mẫu / số chiều = {len(neg) / min(THEME_MAX_FEATURES, len(cvt.vocabulary_)):.2f}; PCA tối đa "
            f"{min(len(neg), THEME_MAX_FEATURES)} thành phần, ta chỉ giữ 6-10."]

    write_section("reviews", "\n".join(out))

    # ------------------------------------------------------------ Biểu đồ
    fig, ax = plt.subplots(figsize=(6, 4))
    colors = ["#C44E52", "#C44E52", "#8C8C8C", "#55A868", "#55A868"]
    rating.plot.bar(ax=ax, color=colors)
    for i, v in enumerate(rating):
        ax.text(i, v, f"{v / len(df):.0%}", ha="center", va="bottom", fontsize=9)
    ax.set(title="Số review theo Rating (đỏ = khẩn / tiêu cực, xám = trung lập)", xlabel="Rating", ylabel="số review")
    ax.tick_params(axis="x", rotation=0)
    save_fig(fig, "reviews_rating.png")

    fig, ax = plt.subplots(figsize=(6, 4))
    df.boxplot(column="n_words", by="Rating", ax=ax, showfliers=False)
    ax.set(title="Số từ mỗi review theo Rating", xlabel="Rating", ylabel="số từ")
    fig.suptitle("")
    save_fig(fig, "reviews_length_by_rating.png")

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(np.arange(1, len(freq) + 1), np.cumsum(freq) / freq.sum())
    ax.axvline(TEXT_MAX_FEATURES, color="crimson", ls="--", label=f"max_features = {TEXT_MAX_FEATURES:,}")
    ax.set(xscale="log", title="Tỷ lệ token được phủ theo số từ giữ lại (train)", xlabel="số từ (log)",
           ylabel="tỷ lệ token tích lũy")
    ax.legend()
    save_fig(fig, "reviews_vocab_coverage.png")
    print("Đã lưu 3 biểu đồ reviews_*.png vào reports/figures/")


if __name__ == "__main__":
    main()
