"""Chức năng 2 - Phân tích đánh giá: một đánh giá -> task 3 (số sao) + task 4 (cảm xúc) + task 5 (khẩn) -> một kết quả.
Ba model train riêng nên có thể nói ngược nhau; cột `conflict` báo các đánh giá cần nhân viên đọc lại."""
import numpy as np
import pandas as pd

from src.clean import normalize_text
from src.config import SENTIMENT_CLASSES, STAR_NEGATIVE, STAR_POSITIVE
from src.metrics import ordered_proba


def find_conflict(stars, sentiment, urgent):
    """Lý do mâu thuẫn, chuỗi rỗng nếu ba kết quả thống nhất. Lệch một bậc (ví dụ 3,6 sao và Trung lập) là bình thường."""
    if sentiment == "Tieu_cuc" and stars >= STAR_POSITIVE:
        return "số sao cao nhưng cảm xúc tiêu cực"
    if sentiment == "Tich_cuc" and stars < STAR_NEGATIVE:
        return "số sao thấp nhưng cảm xúc tích cực"
    if urgent and sentiment == "Tich_cuc":
        return "cần phản hồi gấp nhưng cảm xúc tích cực"
    return ""


def has_known_words(texts, model):
    """False nếu không từ nào của đánh giá có trong từ điển của model (thường do không viết bằng tiếng Anh)."""
    vec = model.named_steps["vec"]
    return np.asarray(getattr(vec, "tfidf_", vec).transform(normalize_text(texts)).getnnz(axis=1)) > 0


def predict_reviews(texts, star_model, sentiment_model, urgent_model, urgent_threshold):
    """texts: Series nội dung đánh giá tiếng Anh. Trả về bảng kết quả cùng thứ tự và index."""
    x = normalize_text(texts)
    stars = star_model.predict(x)                                        # task 3
    p_sent = ordered_proba(sentiment_model, x, SENTIMENT_CLASSES)        # task 4
    p_urgent = urgent_model.predict_proba(x)[:, 1]                       # task 5
    sentiment = np.asarray(SENTIMENT_CLASSES)[p_sent.argmax(axis=1)]
    urgent = p_urgent >= urgent_threshold
    return pd.DataFrame({"Review": texts.to_numpy(), "stars": stars, "sentiment": sentiment, "p_urgent": p_urgent,
                         "urgent": urgent, "conflict": [find_conflict(*r) for r in zip(stars, sentiment, urgent)],
                         **{f"p_{c}": p_sent[:, i] for i, c in enumerate(SENTIMENT_CLASSES)}}, index=texts.index)


def star_contributions(text, star_model):
    """Đóng góp của từng từ / đặc điểm vào số sao (hệ số Lasso × giá trị đặc trưng), chỉ các giá trị khác 0."""
    vec = star_model.named_steps["vec"]
    x = vec.transform(normalize_text(pd.Series([text]))).toarray()[0]
    c = pd.Series(x * star_model.named_steps["model"].estimator_.coef_, index=vec.get_feature_names_out())
    return c[c != 0]
