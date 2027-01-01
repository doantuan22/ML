from sklearn.calibration import CalibratedClassifierCV


class CalibratedKeepLabel(CalibratedClassifierCV):
    # Xác suất đã hiệu chỉnh, nhãn giữ theo mô hình gốc

    def predict(self, X):
        return self.estimator.predict(X)
