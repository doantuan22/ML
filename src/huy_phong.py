"""Chức năng 1 - Dự đoán hủy phòng: một đơn đặt phòng -> task 1 (có hủy không) + task 2 (thời điểm hủy) -> một kết quả.

    khả năng hủy sát ngày = P(hủy) × P(sát ngày | hủy)
    tiền nguy cơ mất      = khả năng hủy sát ngày × giá trị đơn    (0 nếu cọc không hoàn lại)

Giả định khi tính tiền: phòng bị hủy sớm hoặc vừa vẫn bán lại được, chỉ hủy sát ngày mới mất doanh thu."""
import numpy as np

from src.clean import add_derived
from src.config import CANCEL_THRESHOLD, TIMING_CLASSES, USE_CHANGEABLE
from src.features import booking_X
from src.metrics import ordered_proba


def risk_level(p_cancel, low, high):
    p = np.asarray(p_cancel, float)
    return np.where(p >= high, "Cao", np.where(p <= low, "Thấp", "Trung bình"))


def money_at_risk(p_late, value, deposit_type):
    """p_late = P(hủy) × P(sát ngày | hủy)."""
    return np.where(np.asarray(deposit_type) == "Non Refund", 0.0, np.asarray(p_late, float) * np.asarray(value, float))


def suggest_action(risk, timing, deposit_type):
    """Việc nên làm: quy tắc cố định dựa trên mức rủi ro (task 1) và thời điểm hủy dễ xảy ra nhất (task 2)."""
    if risk == "Thấp":
        return "Không cần hành động"
    if risk == "Trung bình":
        return "Gửi email / SMS nhắc xác nhận"
    if deposit_type == "Non Refund":
        return "Gọi điện xác nhận, chuẩn bị bán lại phòng"
    if timing == "Sat_ngay":
        return "Đề nghị đặt cọc, gọi điện xác nhận trước ngày đến"
    return "Gọi điện xác nhận sớm, đề nghị đặt cọc"


def predict_bookings(df, cancel_model, timing_model, thresholds):
    """df: đơn cùng cột với hotel_bookings.csv (không cần is_canceled, reservation_status).
    Trả về df thêm các cột kết quả, xếp theo tiền nguy cơ mất giảm dần."""
    d = add_derived(df)
    X = booking_X(d, USE_CHANGEABLE)
    p_cancel = cancel_model.predict_proba(X)[:, 1]                       # task 1
    p_time = ordered_proba(timing_model, X, TIMING_CLASSES)              # task 2: xác suất NẾU hủy
    timing = np.asarray(TIMING_CLASSES)[p_time.argmax(axis=1)]
    p_late = p_cancel * p_time[:, TIMING_CLASSES.index("Sat_ngay")]      # ghép task 1 và task 2
    value = (d.adr * d.total_nights).to_numpy(float)
    risk = risk_level(p_cancel, thresholds["low"], thresholds["high"])
    out = d.assign(p_cancel=p_cancel, will_cancel=p_cancel >= CANCEL_THRESHOLD, timing=timing, p_late=p_late, value=value,
                   money_at_risk=money_at_risk(p_late, value, d.deposit_type), risk=risk,
                   action=[suggest_action(*r) for r in zip(risk, timing, d.deposit_type)],
                   **{f"p_{c}": p_time[:, i] for i, c in enumerate(TIMING_CLASSES)})
    return out.sort_values("money_at_risk", ascending=False, kind="stable")
