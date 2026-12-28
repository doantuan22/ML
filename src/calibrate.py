"""Hiệu chỉnh xác suất của mô hình đã train mà giữ nguyên nhãn dự đoán. Để ở module riêng (không ở src/finalize.py) vì
file .pkl ghi đường dẫn lớp: chạy python -m src.finalize thì lớp nằm trong __main__ và ứng dụng không nạp lại được."""
from sklearn.calibration import CalibratedClassifierCV


class CalibratedKeepLabel(CalibratedClassifierCV):
    """predict_proba: xác suất đã hiệu chỉnh (để tính tiền). predict: nhãn của mô hình gốc, tức từ xác suất thô."""

    def predict(self, X):
        return self.estimator.predict(X)
