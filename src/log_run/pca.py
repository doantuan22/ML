"""Nhật ký huấn luyện PCA: kết quả của từng bước 1-4 (src/train_pca.py)."""
import numpy as np

from src.log_run import nhat_ky


def ghi_nhat_ky(model, X_lech, C, tri_rieng):
    """X_lech: dữ liệu đã trừ trung bình; C: ma trận hiệp phương sai; tri_rieng: MỌI trị riêng, giảm dần."""
    log = nhat_ky.get()
    if not log.active:
        return
    W, (m, n), k = model.components_, X_lech.shape, model.n_components_
    log.step(f"Dữ liệu: X có {m:,} mẫu × {n:,} đặc trưng (TF-IDF); giữ k = {k} thành phần")
    log.step(f"Bước 1: trung bình từng cột μ_j = (1/m) Σ_i x_ij -> {nhat_ky.summary(model.mean_)}; "
             f"trừ μ: X_lệch có trung bình cột lớn nhất |{np.abs(X_lech.mean(axis=0)).max():.2e}| (≈ 0)")
    top = np.argsort(model.mean_)[::-1][:10]
    log.line("    10 đặc trưng có trung bình lớn nhất: " + ", ".join(
        f"{log.name(int(f))} ({model.mean_[f]:.4f})" for f in top))
    log.step(f"Bước 2: ma trận hiệp phương sai C = X_lệchᵀ·X_lệch / (m - 1) = X_lệchᵀ·X_lệch / {m - 1}: "
             f"kích thước {n} × {n}, đối xứng (max |C - Cᵀ| = {np.abs(C - C.T).max():.1e}), "
             f"vết (tổng phương sai) = {np.trace(C):.6f}")
    log.line(f"    đường chéo (phương sai từng đặc trưng): {nhat_ky.summary(np.diag(C))}")
    log.step(f"Bước 3: trị riêng / vector riêng của C (np.linalg.eigh). Tổng trị riêng = {tri_rieng.sum():.6f} "
             f"(= vết của C). {int(np.sum(tri_rieng > 1e-12)):,} trị riêng > 0")
    cum = np.cumsum(tri_rieng[:k]) / tri_rieng.sum()
    log.table([[j + 1, tri_rieng[j], tri_rieng[j] / tri_rieng.sum(), cum[j],
                float(np.linalg.norm(C @ W[j] - tri_rieng[j] * W[j]))] for j in range(k)],
              ["thành phần", "trị riêng λ", "tỷ lệ λ/Σλ", "tích lũy", "‖C·v - λ·v‖ (kiểm tra)"], digits=6)
    log.line("    10 trị riêng tiếp theo (bị bỏ): " + ", ".join(f"{x:.4g}" for x in tri_rieng[k:k + 10]))
    for j in range(k):
        o = np.argsort(W[j])
        log.line(f"    PC{j + 1} - đầu dương: " + ", ".join(f"{log.name(int(f)).split(' (#')[0]} ({W[j, f]:+.3f})"
                                                             for f in o[::-1][:8]))
        log.line("          đầu âm   : " + ", ".join(f"{log.name(int(f)).split(' (#')[0]} ({W[j, f]:+.3f})"
                                                      for f in o[:8]))
    Z = X_lech @ W.T
    log.step(f"Bước 4: chiếu Z = (X - μ)·Wᵀ -> {m:,} × {k}; phương sai từng cột của Z = "
             + ", ".join(f"{v:.4g}" for v in Z.var(axis=0, ddof=1)) + " (= các trị riêng)")
