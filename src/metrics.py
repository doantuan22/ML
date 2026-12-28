"""Chỉ số đánh giá dùng chung cho validation và test."""
import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, brier_score_loss,
                             confusion_matrix, f1_score, log_loss, max_error, mean_absolute_error,
                             mean_squared_error, median_absolute_error, precision_recall_fscore_support,
                             precision_score, r2_score, recall_score, roc_auc_score)

from src.calibrate import CalibratedKeepLabel
from src.tasks import TASKS


def binary_metrics(y, proba, threshold=0.5):
    pred = (proba >= threshold).astype(int)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return {"f1": f1_score(y, pred, zero_division=0), "f1_macro": f1_score(y, pred, average="macro", zero_division=0),
            "precision": precision_score(y, pred, zero_division=0), "recall": recall_score(y, pred, zero_division=0),
            "specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
            "accuracy": accuracy_score(y, pred), "balanced_accuracy": balanced_accuracy_score(y, pred),
            "roc_auc": roc_auc_score(y, proba), "pr_auc": average_precision_score(y, proba),
            "brier": brier_score_loss(y, proba), "log_loss": log_loss(y, np.clip(proba, 1e-15, 1 - 1e-15), labels=[0, 1]),
            "positive_rate": float(np.mean(y)), "predicted_positive_rate": float(np.mean(pred)), "n": int(len(y)),
            "threshold": threshold, "labels": [0, 1], "confusion": cm.tolist()}


def multiclass_metrics(y, proba, classes, pred=None):
    """pred: nhãn dự đoán; để trống thì lấy lớp có xác suất lớn nhất."""
    pred = np.asarray(classes)[proba.argmax(1)] if pred is None else pred
    prec, rec, f1, _ = precision_recall_fscore_support(y, pred, labels=classes, average=None, zero_division=0)
    order = np.argsort(classes)
    out = {"f1_macro": f1_score(y, pred, average="macro", zero_division=0),
           "f1_weighted": f1_score(y, pred, average="weighted", zero_division=0),
           "precision_macro": float(np.mean(prec)), "recall_macro": float(np.mean(rec)),
           "accuracy": accuracy_score(y, pred), "balanced_accuracy": balanced_accuracy_score(y, pred),
           "log_loss": log_loss(y, proba[:, order], labels=np.asarray(classes)[order]), "n": int(len(y))}
    for c, p_, r_, f_ in zip(classes, prec, rec, f1):
        out |= {f"f1_{c}": float(f_), f"precision_{c}": float(p_), f"recall_{c}": float(r_)}
    return out | {"labels": list(classes), "confusion": confusion_matrix(y, pred, labels=classes).tolist()}


def regression_metrics(y, pred):
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    return {"mae": mean_absolute_error(y, pred), "rmse": float(np.sqrt(mean_squared_error(y, pred))),
            "r2": r2_score(y, pred), "median_ae": median_absolute_error(y, pred),
            "max_error": max_error(y, pred), "bias": float(np.mean(pred - y)), "n": int(len(y))}


def pca_metrics(pipe, X):
    """Tỷ lệ phương sai của X (TF-IDF) được giữ lại khi chiếu lên các thành phần chính."""
    T = X
    for name, step in pipe.steps:
        if name == "model":
            break
        T = step.transform(T)
    pca = pipe.named_steps["model"]
    R = pca.inverse_transform(pca.transform(T))
    return {"explained_variance": float(1 - ((T - R) ** 2).sum() / ((T - pca.mean_) ** 2).sum()),
            "reconstruction_mse": float(((T - R) ** 2).mean()), "n_components": int(pca.n_components_),
            "n": int(len(X))}


def ordered_proba(model, X, classes):
    p = model.predict_proba(X)
    return p[:, [list(model.classes_).index(c) for c in classes]]


def score(task, model, X, y):
    spec = TASKS[task]
    if spec["kind"] == "binary":
        return binary_metrics(y, model.predict_proba(X)[:, 1])
    if spec["kind"] == "multiclass":
        # Mô hình đã hiệu chỉnh mà giữ nhãn gốc: nhãn không phải lớp có xác suất (đã sửa) lớn nhất
        pred = model.predict(X) if isinstance(model, CalibratedKeepLabel) else None
        return multiclass_metrics(y, ordered_proba(model, X, spec["classes"]), spec["classes"], pred)
    if spec["kind"] == "regression":
        return regression_metrics(y, model.predict(X))
    return pca_metrics(model, X)
