"""Huấn luyện Decision Tree trên tập train (xac_suat_huy xác suất hủy, thoi_diem_huy thời điểm hủy, luat_rui_ro_huy cây luật).
Toàn bộ thuật toán viết trong file này theo lý thuyết buổi 12. Với luat_rui_ro_huy, lưu kèm bảng lá -> hành động tính trên train.

Độ hỗn loạn của tập S (p_c: tỷ lệ mẫu có nhãn c trong S, C: số lớp):
    Entropy(S) = - Σ_c p_c · log2(p_c)
    Gini(S)    = 1 - Σ_c p_c²
Lợi ích khi chia S theo thuộc tính A thành các tập con S_v:
    Information Gain: IG(S, A) = Entropy(S) - Σ_v |S_v|/|S| · Entropy(S_v)
    Gini Gain:        GG(S, A) = Gini(S)    - Σ_v |S_v|/|S| · Gini(S_v)

QUY TRÌNH XÂY DỰNG CÂY
    Bước 1: tính độ hỗn loạn (entropy hoặc gini) của nút đang xét.
    Bước 2: tính Gain cho từng thuộc tính. Thuộc tính liên tục (và cột one-hot 0/1) được chia nhị phân
            "x_A <= t" / "x_A > t"; ngưỡng t thử lần lượt các điểm giữa hai giá trị liên tiếp sau khi sắp xếp,
            lấy ngưỡng cho Gain lớn nhất của thuộc tính đó.
    Bước 3: chọn thuộc tính (và ngưỡng) có IG / GG cao nhất để tách nút; lặp lại bước 1-3 cho từng nút con
            đến khi nút thuần khiết, hoặc chạm điều kiện dừng (max_depth, min_samples_split, min_samples_leaf,
            min_impurity_decrease), hoặc không còn cách chia nào làm giảm độ hỗn loạn.
    Bước 4: dự đoán: đi từ gốc theo nhánh phù hợp đến lá, lấy lớp chiếm đa số ở lá
            (xác suất mỗi lớp = tỷ lệ mẫu train của lớp đó trong lá).

class_weight="balanced": mỗi mẫu có trọng số m / (K·m_lớp); khi đó p_c tính theo tổng trọng số thay vì số mẫu."""
import numpy as np
import scipy.sparse as sp
from sklearn.base import BaseEstimator, ClassifierMixin

from src import fit, run_log, tasks
from src.actions import leaf_table

ALGO = "decision_tree"
DEFAULTS = {"criterion": "gini", "max_depth": 5, "min_samples_split": 2, "min_samples_leaf": 50,
            "max_features": None, "min_impurity_decrease": 0.0, "class_weight": None, "random_state": 42}
CHOICES = {"criterion": ["gini", "entropy"], "max_depth": [2, 3, 4, 5, 6, 8, 10, 15, None],
           "min_samples_split": [2, 10, 50, 100, 400], "min_samples_leaf": [1, 20, 50, 100, 200, 500],
           "max_features": [None, "sqrt", "log2", 0.5], "min_impurity_decrease": [0.0, 0.0001, 0.001, 0.01],
           "class_weight": [None, "balanced"]}
HELP = {"criterion": "độ đo độ hỗn loạn để chọn điểm chia: gini (Gini Gain) hoặc entropy (Information Gain)",
        "max_depth": "độ sâu tối đa; sâu hơn = khớp train hơn, dễ overfit; None = không giới hạn",
        "min_samples_split": "nút cần ít nhất bấy nhiêu mẫu mới được chia tiếp",
        "min_samples_leaf": "mỗi lá phải có ít nhất bấy nhiêu mẫu (lớn = luật ổn định hơn)",
        "max_features": "số đặc trưng xét ở mỗi lần chia, chọn ngẫu nhiên (None = tất cả; số thực = tỷ lệ)",
        "min_impurity_decrease": "chỉ chia khi (số mẫu nút / tổng mẫu) × Gain ít nhất bấy nhiêu",
        "class_weight": "balanced: tăng trọng số lớp ít khi tính tỷ lệ lớp trong entropy / gini",
        "random_state": "hạt giống ngẫu nhiên (khi max_features chọn ngẫu nhiên đặc trưng)"}

LEAF = -1


def ve_mang(X):
    """Đưa đầu vào (ma trận thưa, DataFrame) về mảng numpy số thực."""
    if sp.issparse(X):
        return X.toarray().astype(float)
    if hasattr(X, "to_numpy"):
        return X.to_numpy(dtype=float)
    return np.asarray(X, dtype=float)


def impurity(counts, criterion):
    """Độ hỗn loạn của từng hàng trong `counts` (mỗi hàng là số mẫu / tổng trọng số theo lớp của một tập)."""
    counts = np.atleast_2d(counts)
    total = counts.sum(axis=1, keepdims=True)
    p = np.divide(counts, total, out=np.zeros_like(counts, dtype=float), where=total > 0)
    if criterion == "gini":
        return 1.0 - np.sum(p ** 2, axis=1)
    if criterion == "entropy":
        logp = np.log2(p, out=np.zeros_like(p), where=p > 0)
        return -np.sum(p * logp, axis=1)
    raise ValueError(f"criterion phải là 'gini' hoặc 'entropy', nhận {criterion!r}")


class DecisionTree(ClassifierMixin, BaseEstimator):
    def __init__(self, criterion="gini", max_depth=None, min_samples_split=2, min_samples_leaf=1, max_features=None,
                 min_impurity_decrease=0.0, class_weight=None, random_state=42):
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.min_impurity_decrease = min_impurity_decrease
        self.class_weight = class_weight
        self.random_state = random_state

    # ------------------------------------------------------------ train
    def _n_features_to_try(self, d):
        mf = self.max_features
        if mf is None:
            return d
        if mf == "sqrt":
            return max(1, int(np.sqrt(d)))
        if mf == "log2":
            return max(1, int(np.log2(d)))
        if isinstance(mf, float):
            return max(1, int(mf * d))
        return max(1, min(d, int(mf)))

    def _best_split(self, X, Yw, idx, parent_counts, parent_imp, features, candidates=None):
        """Bước 2-3: với mỗi thuộc tính, thử mọi ngưỡng và trả về (thuộc tính, ngưỡng, gain) tốt nhất.
        candidates (list): nếu có, thêm (gain, thuộc tính, ngưỡng, số ngưỡng đã thử) tốt nhất của từng thuộc tính."""
        n, leaf = len(idx), self.min_samples_leaf
        total = parent_counts.sum()
        best = (None, None, 0.0)
        Yn = Yw[idx]
        for f in features:
            x = X[idx, f]
            order = np.argsort(x, kind="stable")
            xs = x[order]
            # vị trí cắt i: nhánh trái gồm các mẫu 0..i (đã sắp xếp), mỗi nhánh có ít nhất min_samples_leaf mẫu,
            # và hai giá trị hai bên phải khác nhau (nếu không thì không có ngưỡng nào tách được chúng)
            pos = np.arange(leaf - 1, n - leaf)
            pos = pos[xs[pos] < xs[pos + 1]]
            if len(pos) == 0:
                continue
            left = np.cumsum(Yn[order], axis=0)[pos]          # số mẫu theo lớp ở nhánh trái tại mỗi vị trí cắt
            right = parent_counts - left
            wl, wr = left.sum(axis=1), right.sum(axis=1)
            child_imp = (wl * impurity(left, self.criterion) + wr * impurity(right, self.criterion)) / total
            gain = parent_imp - child_imp                      # IG hoặc GG
            j = int(np.argmax(gain))
            lo, hi = float(xs[pos[j]]), float(xs[pos[j] + 1])
            t = (lo + hi) / 2
            if not lo <= t < hi:                               # hai số quá sát nhau: điểm giữa bị làm tròn thành hi
                t = lo                                         # -> mọi mẫu sang trái, nhánh phải rỗng
            if candidates is not None:
                candidates.append((float(gain[j]), int(f), t, len(pos)))
            if gain[j] > best[2] + 1e-12:
                best = (int(f), t, float(gain[j]))
        return best

    def _new_node(self, counts, n, imp, depth):
        self._feature.append(LEAF)
        self._threshold.append(np.nan)
        self._left.append(LEAF)
        self._right.append(LEAF)
        self._value.append(counts)
        self._n_samples.append(n)
        self._impurity.append(imp)
        self._depth.append(depth)
        return len(self._feature) - 1

    def fit(self, X, y):
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        X = ve_mang(X)
        y = np.asarray(y)
        m, d = X.shape
        self.classes_, yi = np.unique(y, return_inverse=True)
        K = len(self.classes_)
        if self.class_weight == "balanced":                    # w_i = m / (K·m_lớp)
            sw = (m / (K * np.bincount(yi, minlength=K)))[yi]
        else:
            sw = np.ones(m)
        Yw = np.zeros((m, K))
        Yw[np.arange(m), yi] = sw                               # one-hot nhân trọng số mẫu
        rng = np.random.default_rng(self.random_state)
        k_try = self._n_features_to_try(d)
        max_depth = np.inf if self.max_depth is None else self.max_depth
        root_total = Yw.sum()

        self._feature, self._threshold, self._left, self._right = [], [], [], []
        self._value, self._n_samples, self._impurity, self._depth = [], [], [], []
        importances = np.zeros(d)

        root_counts = Yw.sum(axis=0)
        root = self._new_node(root_counts, m, float(impurity(root_counts, self.criterion)[0]), 0)
        stack = [(root, np.arange(m))]                          # duyệt theo chiều sâu, nhánh trái trước
        log = run_log.get()
        if log.active:
            log.step(f"Dữ liệu: {m:,} mẫu × {d:,} thuộc tính; lớp: " + ", ".join(
                f"{c} = {int(np.sum(yi == k)):,}" for k, c in enumerate(self.classes_)))
            log.step(f"Độ đo: {self.criterion} ({'Gini(S) = 1 - Σ p_c²' if self.criterion == 'gini' else 'Entropy(S) = -Σ p_c·log2 p_c'})"
                     f"; Gain = độ hỗn loạn nút cha - Σ |S_v|/|S|·độ hỗn loạn nút con"
                     + ("; class_weight = balanced: p_c tính theo tổng trọng số "
                        + ", ".join(f"{c} -> {m / (K * np.sum(yi == k)):.4f}" for k, c in enumerate(self.classes_))
                        if self.class_weight == "balanced" else ""))
            log.step(f"Điều kiện dừng: max_depth = {self.max_depth}, min_samples_split = {self.min_samples_split}, "
                     f"min_samples_leaf = {self.min_samples_leaf}, min_impurity_decrease = {self.min_impurity_decrease}, "
                     f"số thuộc tính xét mỗi nút = {k_try}/{d}")
            log.step("Dựng cây theo chiều sâu (nút trái trước). Mỗi nút: Bước 1 tính độ hỗn loạn, Bước 2 tính Gain tốt "
                     "nhất của từng thuộc tính (thử mọi ngưỡng), Bước 3 chọn thuộc tính có Gain lớn nhất hoặc dừng thành lá.")
        names = {}

        def path_of(node):
            return names.get(node, "gốc")

        while stack:
            node, idx = stack.pop()
            counts, imp, depth, n = self._value[node], self._impurity[node], self._depth[node], len(idx)
            if log.active:
                dist = ", ".join(f"{c}: {counts[k]:.6g}" for k, c in enumerate(self.classes_))
                log.line("")
                log.step(f"Nút #{node} (độ sâu {depth}, {path_of(node)}): {n:,} mẫu; phân bố lớp [{dist}]; "
                         f"{self.criterion} = {imp:.6f}")
            # Bước 3 - điều kiện dừng: nút đã thuần khiết / chạm giới hạn độ sâu / quá ít mẫu
            if imp <= 1e-12 or depth >= max_depth or n < self.min_samples_split or n < 2 * self.min_samples_leaf:
                if log.active:
                    reason = ("nút đã thuần khiết" if imp <= 1e-12 else f"đạt max_depth = {self.max_depth}"
                              if depth >= max_depth else f"{n} < min_samples_split = {self.min_samples_split}"
                              if n < self.min_samples_split else f"{n} < 2 × min_samples_leaf = {2 * self.min_samples_leaf}")
                    k = int(np.argmax(counts))
                    log.line(f"      -> LÁ ({reason}); dự đoán {self.classes_[k]}, xác suất = {counts[k] / counts.sum():.4f}")
                continue
            features = np.arange(d) if k_try == d else rng.choice(d, k_try, replace=False)
            candidates = [] if log.active else None
            f, t, gain = self._best_split(X, Yw, idx, counts, imp, features, candidates)
            weighted_gain = counts.sum() / root_total * gain    # gain có tính tỷ trọng của nút trong toàn cây
            if log.active:
                candidates.sort(reverse=True)
                log.line(f"      Bước 2: đã xét {len(features)} thuộc tính, {sum(c[3] for c in candidates):,} ngưỡng; "
                         f"5 thuộc tính có Gain lớn nhất:")
                for g, cf, ct, nt in candidates[:5]:
                    log.line(f"        {log.name(cf):<50} ngưỡng tốt nhất <= {ct:.6g}  Gain = {g:.6f}  ({nt} ngưỡng thử)")
            if f is None or weighted_gain < self.min_impurity_decrease:
                if log.active:
                    k = int(np.argmax(counts))
                    reason = ("không có cách chia nào làm giảm độ hỗn loạn" if f is None else
                              f"(n_nút/n)·Gain = {weighted_gain:.6f} < min_impurity_decrease = {self.min_impurity_decrease}")
                    log.line(f"      -> LÁ ({reason}); dự đoán {self.classes_[k]}, xác suất = {counts[k] / counts.sum():.4f}")
                continue
            importances[f] += weighted_gain
            go_left = X[idx, f] <= t
            children = []
            for part in (idx[go_left], idx[~go_left]):
                c = Yw[part].sum(axis=0)
                children.append((self._new_node(c, len(part), float(impurity(c, self.criterion)[0]), depth + 1),
                                 part))
            self._feature[node], self._threshold[node] = f, t
            self._left[node], self._right[node] = children[0][0], children[1][0]
            if log.active:
                fname = log.name(f).split(" (#")[0]
                names[children[0][0]] = f"{path_of(node)} > {fname} <= {t:.4g}".replace("gốc > ", "")
                names[children[1][0]] = f"{path_of(node)} > {fname} > {t:.4g}".replace("gốc > ", "")
                log.line(f"      Bước 3: CHIA theo {log.name(f)} <= {t:.6g}  (Gain = {gain:.6f}, (n_nút/n)·Gain = "
                         f"{weighted_gain:.6f}) -> nút trái #{children[0][0]}: {len(children[0][1]):,} mẫu, "
                         f"nút phải #{children[1][0]}: {len(children[1][1]):,} mẫu")
            stack.append(children[1])
            stack.append(children[0])

        self.feature_ = np.asarray(self._feature)
        self.threshold_ = np.asarray(self._threshold)
        self.children_left_ = np.asarray(self._left)
        self.children_right_ = np.asarray(self._right)
        self.value_ = np.asarray(self._value)
        self.n_node_samples_ = np.asarray(self._n_samples)
        self.impurity_ = np.asarray(self._impurity)
        self.node_depth_ = np.asarray(self._depth)
        for a in ("_feature", "_threshold", "_left", "_right", "_value", "_n_samples", "_impurity", "_depth"):
            delattr(self, a)
        self.feature_importances_ = importances / importances.sum() if importances.sum() > 0 else importances
        self.node_count_ = len(self.feature_)
        self.n_features_in_ = d
        if log.active:
            log.line("")
            log.step(f"Kết thúc dựng cây: {self.node_count_} nút, {self.get_n_leaves()} lá, độ sâu {self.get_depth()}")
            log.line("    Độ quan trọng thuộc tính (tổng (n_nút/n)·Gain tại các nút chia theo thuộc tính đó, chuẩn hóa tổng = 1):")
            for f in np.argsort(self.feature_importances_)[::-1]:
                if self.feature_importances_[f] > 0:
                    log.line(f"      {log.name(int(f)):<50} {self.feature_importances_[f]:.4f}")
        return self

    # ------------------------------------------------------------ dự đoán (Bước 4)
    def apply(self, X):
        """Chỉ số lá mà mỗi mẫu rơi vào: đi từ gốc, x_f <= ngưỡng thì sang trái, ngược lại sang phải."""
        X = ve_mang(X)
        node = np.zeros(X.shape[0], dtype=int)
        while True:
            f = self.feature_[node]
            active = np.flatnonzero(f != LEAF)
            if len(active) == 0:
                return node
            cur = node[active]
            go_left = X[active, f[active]] <= self.threshold_[cur]
            node[active] = np.where(go_left, self.children_left_[cur], self.children_right_[cur])

    def leaf_proba(self):
        v = self.value_
        return v / v.sum(axis=1, keepdims=True)

    def predict_proba(self, X):
        return self.leaf_proba()[self.apply(X)]

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]

    def get_depth(self):
        return int(self.node_depth_.max())

    def get_n_leaves(self):
        return int(np.sum(self.feature_ == LEAF))


# ---------------------------------------------------------------- diễn giải (dùng ở interpret.py, test.py)
def export_text(tree, feature_names=None, decimals=3):
    """Luật của cây dạng văn bản, mỗi dòng là một điều kiện; lá ghi lớp dự đoán, số mẫu và xác suất lớp đó."""
    names = feature_names if feature_names is not None else [f"x{i}" for i in range(tree.n_features_in_)]
    proba = tree.leaf_proba()
    lines = []

    def walk(node, depth):
        indent = "|   " * depth + "|--- "
        f = tree.feature_[node]
        if f == LEAF:
            k = int(proba[node].argmax())
            lines.append(f"{indent}class: {tree.classes_[k]} (n = {tree.n_node_samples_[node]}, "
                         f"p = {proba[node][k]:.{decimals}f})")
            return
        t = tree.threshold_[node]
        lines.append(f"{indent}{names[f]} <= {t:.{decimals}f}")
        walk(tree.children_left_[node], depth + 1)
        lines.append(f"{indent}{names[f]} >  {t:.{decimals}f}")
        walk(tree.children_right_[node], depth + 1)

    walk(0, 0)
    return "\n".join(lines)


def plot_tree(tree, feature_names=None, class_names=None, filled=True, proportion=True, impurity=False, fontsize=8,
              ax=None, max_depth=None):
    """Vẽ cây bằng matplotlib: nút trong ghi điều kiện chia, mọi nút ghi tỷ lệ mẫu, phân bố lớp, lớp đa số.
    filled: tô màu theo lớp đa số, càng thuần càng đậm."""
    import matplotlib.pyplot as plt

    ax = ax or plt.gca()
    names = feature_names if feature_names is not None else [f"x{i}" for i in range(tree.n_features_in_)]
    labels = class_names if class_names is not None else [str(c) for c in tree.classes_]
    colors = plt.get_cmap("tab10").colors
    proba = tree.leaf_proba()
    total = tree.n_node_samples_[0]
    limit = np.inf if max_depth is None else max_depth
    pos, next_x = {}, [0.0]

    def layout(node, depth):                                    # lá xếp lần lượt từ trái sang, nút cha ở giữa
        f = tree.feature_[node]
        if f == LEAF or depth >= limit:
            pos[node] = (next_x[0], -depth)
            next_x[0] += 1
            return
        layout(tree.children_left_[node], depth + 1)
        layout(tree.children_right_[node], depth + 1)
        xl, xr = pos[tree.children_left_[node]][0], pos[tree.children_right_[node]][0]
        pos[node] = ((xl + xr) / 2, -depth)

    layout(0, 0)
    for node, (x, yv) in pos.items():
        f = tree.feature_[node]
        is_drawn_internal = f != LEAF and -yv < limit
        if is_drawn_internal:
            for child in (tree.children_left_[node], tree.children_right_[node]):
                cx, cy = pos[child]
                ax.plot([x, cx], [yv, cy], color="0.5", lw=0.8, zorder=1)
        k = int(proba[node].argmax())
        text = [f"{names[f]} <= {tree.threshold_[node]:.3f}"] if is_drawn_internal else []
        if impurity:
            text.append(f"{tree.criterion} = {tree.impurity_[node]:.3f}")
        n = tree.n_node_samples_[node]
        text.append(f"samples = {100 * n / total:.1f}%" if proportion else f"samples = {n}")
        text.append("value = [" + ", ".join(f"{p:.2f}" for p in proba[node]) + "]")
        text.append(f"class = {labels[k]}")
        face = "white"
        if filled:
            purity = (proba[node][k] - 1 / len(labels)) / (1 - 1 / len(labels))
            face = tuple(1 - purity * 0.6 * (1 - c) for c in colors[k % len(colors)])
        ax.text(x, yv, "\n".join(text), ha="center", va="center", fontsize=fontsize, zorder=2,
                bbox={"boxstyle": "round", "fc": face, "ec": "0.3"})
    ax.set_xlim(-0.6, max(next_x[0] - 0.4, 0.6))
    ax.set_ylim(min(y for _, y in pos.values()) - 0.6, 0.6)
    ax.axis("off")
    return ax


def build(task, params=None):
    prep, p = tasks.split_params(task, ALGO, tasks.full_params(task, ALGO, DEFAULTS, params or {}))
    return tasks.pipeline(task, ALGO, DecisionTree(**p), prep)


def luat_rui_ro_huy_leaf_actions(model, X):
    return {"leaf_actions": leaf_table(model, X, tasks.rows("luat_rui_ro_huy", "train")).to_dict(orient="index")}


def train(task, **params):
    return fit.fit_and_save(task, ALGO, build, DEFAULTS, params, luat_rui_ro_huy_leaf_actions if task == "luat_rui_ro_huy" else None)


if __name__ == "__main__":
    # Gọi train qua module src.train_<thuật toán> (không phải __main__) để file .pkl ghi đúng đường dẫn
    # lớp mô hình; nếu không, validate / app sẽ không nạp lại được mô hình.
    import importlib

    from src import runs
    runs.cli(importlib.import_module(f"src.train_{ALGO}").train, ALGO, DEFAULTS)
