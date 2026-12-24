"""EDA bộ TripAdvisor Hotel Reviews (roadmap mục 2.3).
Chạy: python -m src.eda_reviews
Chỉ đếm và mô tả. Chất lượng dữ liệu và phân bố nhãn xem trên toàn bộ; mọi bảng nối nội dung review với số sao
và thống kê từ vựng (để chọn min_df, max_features) chỉ tính trên phần TRAIN.
Kết quả: phần 'reviews' trong docs/eda_summary.md + biểu đồ reviews_*.png trong reports/figures/."""
import re
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer

from src.clean import BROKEN_NOT, GLUED_NOT, clean_reviews, load_reviews_raw, split_reviews
from src.config import (SENTIMENT_CLASSES, TEXT_MAX_FEATURES, TEXT_MIN_DF, THEME_MAX_FEATURES,
                        THEME_MIN_DF)
from src.report_utils import md_table, pct, plt, save_fig, write_section

NEGATIONS = ["not", "no", "never", "nothing", "without"]
# Các cách viết phủ định trong dữ liệu gốc (chữ thường)
NEGATION_FORMS = {"not (đúng chuẩn)": r"\bnot\b", "did n't (tách rời)": r"n't\b",
                  "didnt (thiếu dấu nháy)": GLUED_NOT, "didn__ç_é_ (lỗi mã hóa)": BROKEN_NOT}
GROUPS = {"1-2 sao": [1, 2], "3 sao": [3], "4-5 sao": [4, 5]}


# ---------------------------------------------------------------- Hàm tính dùng chung
def col_sum(X):
    return np.asarray(X.sum(axis=0)).ravel()


def top_frequent(X, vocab, n=15):
    """Từ có trong nhiều review nhất (bỏ stop word tiếng Anh chỉ để dễ đọc bảng). X: ma trận 0/1."""
    share = col_sum(X) / X.shape[0]
    order = [i for i in np.argsort(-share) if vocab[i] not in ENGLISH_STOP_WORDS][:n]
    return [f"{vocab[i]} ({share[i]:.0%})" for i in order]


def top_distinctive(X, vocab, mask, n=20, min_df=20):
    """Từ đặc trưng của nhóm mask so với phần còn lại: log-odds tỷ lệ review chứa từ (làm trơn +1)."""
    inside, total = col_sum(X[mask]), col_sum(X)
    a, b = (inside + 1) / (mask.sum() + 2), (total - inside + 1) / ((~mask).sum() + 2)
    score = np.where(total >= min_df, np.log(a / b), -np.inf)
    return list(vocab[np.argsort(-score)[:n]])


def load_data():
    """Mọi bảng mà các phần bên dưới dùng; ma trận từ của train chỉ dựng một lần."""
    raw = load_reviews_raw()
    df = clean_reviews(raw)
    df["split"] = split_reviews(df)
    df["n_words"] = df.Review.str.split().str.len()
    train = df[df.split == "train"]
    cv = CountVectorizer()
    X = cv.fit_transform(train.Review)
    present = X.copy()
    present.data[:] = 1
    doc_freq = col_sum(present)
    freq = np.sort(col_sum(X)[doc_freq >= TEXT_MIN_DF])[::-1]
    return SimpleNamespace(raw=raw, low=raw.Review.fillna("").str.lower(), df=df, train=train,
                           vocab=cv.get_feature_names_out(), present=present, freq=freq)


# ---------------------------------------------------------------- Các phần báo cáo
def section_quality(d):
    raw, n = d.raw, d.df.split.value_counts()
    strange = r"[^a-z0-9\s,]"
    return [
        "### 1. Kích thước và chất lượng",
        f"- Kích thước: **{len(raw):,} dòng × {raw.shape[1]} cột** ({', '.join(raw.columns)})",
        f"- Giá trị thiếu: {int(raw.isna().sum().sum())}; review rỗng: {int((d.low.str.strip() == '').sum())}; "
        f"review trùng nội dung: {int(raw.Review.duplicated().sum())}, "
        f"trùng sau khi làm sạch: {int(d.df.Review.duplicated().sum())}",
        f"- Review có ký tự ngoài a-z, 0-9, khoảng trắng, dấu phẩy: {pct(d.low.str.contains(strange).mean())}; "
        "phần lớn là dấu chấm, gạch nối, nháy đơn: tokenizer của sklearn tự bỏ.",
        f"- Riêng lỗi mã hóa `__ç…` (dấu nháy cong bị hỏng, ví dụ didn__ç_é_ = didn't): {int(d.low.str.contains('__ç').sum()):,} review "
        f"trước khi làm sạch, còn {int(d.df.Review.str.contains('__|ç_').sum())} sau khi làm sạch. Gạch dưới được tokenizer coi là chữ nên "
        "lỗi này tạo ra từ rác nếu không xử lý.",
        f"- Chia cứng: train {n['train']:,} / validation {n['val']:,} / test {n['test']:,} "
        "(70/15/15, phân tầng theo Rating, random_state=42)"]


def section_labels(d):
    df = d.df
    table = lambda s, order: md_table(pd.DataFrame(  # noqa: E731
        {"so_review": s.value_counts().reindex(order), "ty_le": s.value_counts(normalize=True).reindex(order)}))
    return [
        "\n### 2. Phân bố Rating và nhãn (toàn bộ, chỉ đếm)", table(df.Rating, range(1, 6)),
        f"- Rating trung bình {df.Rating.mean():.3f}, trung vị {df.Rating.median():.0f}, độ lệch chuẩn {df.Rating.std():.3f} "
        f"(mốc DummyRegressor(mean) cho so_sao có MAE ≈ {np.abs(df.Rating - df.Rating.mean()).mean():.3f} sao).",
        "\n**review_khan urgent (Rating ≤ 2)**", table(df.urgent, [0, 1]),
        "\n**cam_xuc sentiment 3 mức**", table(df.sentiment, SENTIMENT_CLASSES),
        f"- Lớp khẩn chiếm {pct(df.urgent.mean())} -> lệch; chọn mô hình review_khan theo PR-AUC, cam_xuc theo macro-F1. "
        "Mốc Dummy luôn đoán lớp đông: accuracy cam_xuc ≈ "
        f"{(df.sentiment == 'Tich_cuc').mean():.3f} nhưng macro-F1 thấp."]


def section_length(d):
    tr = d.train
    ln = tr.groupby("Rating").n_words.describe(percentiles=[.5, .95])[["count", "mean", "50%", "95%", "min", "max"]]
    return ["\n### 3. Số từ mỗi review theo Rating (train)", md_table(ln, "{:.1f}"),
            f"- Tương quan Spearman số từ với Rating: {tr.n_words.corr(tr.Rating, method='spearman'):.3f} "
            "(review tiêu cực dài hơn một chút; độ dài không đủ để phân loại)."]


def section_negation(d):
    tr, low = d.train, d.low[d.train.index]
    forms = {name: {"so_lan": int(low.str.count(p).sum()), "so_review": int(low.str.contains(re.sub(r"\((?!\?)", "(?:", p)).sum())}
             for name, p in NEGATION_FORMS.items()}
    lost = low.str.contains("|".join(re.sub(r"\((?!\?)", "(?:", p) for p in (GLUED_NOT, BROKEN_NOT)))
    rows = {}
    for w in NEGATIONS:
        has = tr.Review.str.contains(rf"\b{w}\b")
        rows[w] = {"ty_le_review_co_tu": has.mean(), "ty_le_khan_khi_co": tr.urgent[has].mean(),
                   "ty_le_khan_khi_khong": tr.urgent[~has].mean(), "trong_stop_words_english": w in ENGLISH_STOP_WORDS}
    analyze = CountVectorizer().build_analyzer()
    example = "i did n't like it"
    return [
        "\n### 4. Từ phủ định (train)", "\n**Các cách viết phủ định trong dữ liệu gốc**", md_table(pd.DataFrame(forms).T),
        f"- Tokenizer mặc định: \"{example}\" -> {analyze(example)}: mất hẳn phủ định. \"didnt\", \"didn__ç_é_\" thì thành từ lạ, "
        "mô hình không biết chúng cùng nghĩa với \"not\".",
        f"- {int(lost.sum()):,} review ({pct(lost.mean())}) có ít nhất một phủ định viết dính hoặc lỗi mã hóa.",
        "- Quyết định: khi làm sạch đưa mọi dạng về ' not' (ca n't -> can not, wo n't -> will not; src/clean.py: normalize_text).",
        "\n**Sau khi làm sạch: từ phủ định và tỷ lệ review khẩn**", md_table(pd.DataFrame(rows).T, "{:.3f}"),
        "- Review có từ phủ định khẩn cao hơn rõ rệt, mà các từ này đều nằm trong stop_words='english' "
        "-> không dùng danh sách đó cho review_khan, cam_xuc, so_sao."]


def section_words(d):
    star = d.train.Rating.to_numpy()
    return (["\n### 5. Top từ mỗi nhóm sao (train)",
             "\n**Từ xuất hiện trong nhiều review nhất (bỏ stop word chỉ để dễ đọc; % = tỷ lệ review chứa từ)**"]
            + [f"- {s} sao: " + ", ".join(top_frequent(d.present[star == s], d.vocab)) for s in range(1, 6)]
            + ["\n**Từ đặc trưng của nhóm so với phần còn lại (log-odds, min_df=20, giữ stop word)**"]
            + [f"- {name}: " + ", ".join(top_distinctive(d.present, d.vocab, np.isin(star, stars)))
               for name, stars in GROUPS.items()])


def section_vocabulary(d):
    freq = d.freq
    cov = {n: freq[:n].sum() / freq.sum() for n in [1000, 2000, 5000, 10000, 20000] if n <= len(freq)}
    n_bi = len(CountVectorizer(min_df=TEXT_MIN_DF, ngram_range=(1, 2)).fit(d.train.Review).vocabulary_)
    return [
        f"\n### 6. Từ vựng trên train ({len(d.train):,} review)",
        f"- Unigram min_df=1: {len(d.vocab):,} từ; min_df={TEXT_MIN_DF}: **{len(freq):,} từ**",
        f"- Unigram + bigram min_df={TEXT_MIN_DF}: {n_bi:,} cụm",
        f"- Tỷ lệ lượt từ (token) được phủ bởi N từ phổ biến nhất (unigram, min_df={TEXT_MIN_DF}):",
        md_table(pd.Series(cov, name="ty_le_token_duoc_phu").rename_axis("N"), "{:.3f}"),
        f"- max_features={TEXT_MAX_FEATURES:,} giữ {TEXT_MAX_FEATURES / len(freq):.0%} từ vựng min_df={TEXT_MIN_DF} "
        f"nhưng phủ {cov.get(TEXT_MAX_FEATURES, 1.0):.1%} lượt từ; phần bị bỏ là từ rất hiếm. Với unigram + bigram "
        f"chỉ giữ {TEXT_MAX_FEATURES / n_bi:.1%} số cụm (các cụm phổ biến nhất)."]


def section_pca(d):
    neg, n = d.train[d.train.urgent == 1], d.df[d.df.urgent == 1].split.value_counts()
    n_vocab = len(CountVectorizer(min_df=THEME_MIN_DF, stop_words="english").fit(neg.Review).vocabulary_)
    n_col = min(THEME_MAX_FEATURES, n_vocab)
    return [
        "\n### 7. Review 1-2 sao trong train (dữ liệu cho PCA chu_de_phan_nan)",
        f"- Số review 1-2 sao trong train: **{len(neg):,}** (1 sao: {int((neg.Rating == 1).sum()):,}, "
        f"2 sao: {int((neg.Rating == 2).sum()):,}); validation: {n['val']:,}; test: {n['test']:,}",
        f"- Từ vựng TF-IDF chủ đề (min_df={THEME_MIN_DF}, stop_words='english') trên tập này: {n_vocab:,} từ -> "
        f"max_features={THEME_MAX_FEATURES:,}; ma trận đặc {len(neg):,} × {n_col:,} ≈ {len(neg) * n_col * 8 / 1e6:.0f} MB "
        "(float64), chạy PCA được trên CPU.",
        f"- Số mẫu / số chiều = {len(neg) / n_col:.2f}; PCA tối đa {min(len(neg), n_col)} thành phần, ta chỉ giữ 6-10."]


# ---------------------------------------------------------------- Biểu đồ
def plot_all(d):
    rating = d.df.Rating.value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(rating.index, rating, color=["#C44E52", "#C44E52", "#8C8C8C", "#55A868", "#55A868"])
    ax.bar_label(bars, [f"{v:.0%}" for v in rating / rating.sum()], fontsize=9)
    ax.set(title="Số review theo Rating (đỏ = khẩn / tiêu cực, xám = trung lập)", xlabel="Rating", ylabel="số review")
    save_fig(fig, "reviews_rating.png")

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.boxplot([g.n_words for _, g in d.train.groupby("Rating")], showfliers=False, tick_labels=range(1, 6))
    ax.set(title="Số từ mỗi review theo Rating (train)", xlabel="Rating", ylabel="số từ")
    save_fig(fig, "reviews_length_by_rating.png")

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(np.arange(1, len(d.freq) + 1), np.cumsum(d.freq) / d.freq.sum())
    ax.axvline(TEXT_MAX_FEATURES, color="crimson", ls="--", label=f"max_features = {TEXT_MAX_FEATURES:,}")
    ax.set(xscale="log", title="Tỷ lệ token được phủ theo số từ giữ lại (train)", xlabel="số từ (log)",
           ylabel="tỷ lệ token tích lũy")
    ax.legend()
    save_fig(fig, "reviews_vocab_coverage.png")


SECTIONS = [section_quality, section_labels, section_length, section_negation, section_words, section_vocabulary, section_pca]


def main():
    d = load_data()
    write_section("reviews", "\n".join(["## 2. TripAdvisor Hotel Reviews"] + [line for f in SECTIONS for line in f(d)]))
    plot_all(d)


if __name__ == "__main__":
    main()
