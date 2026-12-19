#!/usr/bin/env bash
# Chạy toàn bộ bằng dòng lệnh: dữ liệu -> EDA -> train cả lưới -> validation -> chốt run tốt nhất.
# Tập test KHÔNG tự chạy: sau khi xem docs/validation_summary.md, chạy một lần: python -m src.test
# Dùng: bash run_all.sh            (đầy đủ, ghi vào models/)
#       bash run_all.sh --smoke    (dữ liệu rút gọn, ghi vào thư mục tạm, không đụng models/)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python}
if [ "${1:-}" = "--smoke" ]; then
  export HOTEL_ML_SMOKE=1
  export HOTEL_ML_MODEL_DIR="${HOTEL_ML_MODEL_DIR:-$(mktemp -d)}"
  echo "Smoke: ghi vào $HOTEL_ML_MODEL_DIR"
else
  $PY -m src.download_data
  $PY -m src.eda_booking
  $PY -m src.eda_reviews
  $PY -m src.clean                          # chia cứng train / val / test = 70 / 15 / 15
  $PY -m pytest -q tests
fi

grid() {  # grid <bài> <thuật toán>...: train cả lưới của từng thuật toán rồi chấm validation và chốt
  local task=$1; shift
  for algo in "$@"; do
    $PY -m src.train_$algo --task "$task" --grid
    [ "$algo" = logistic ] || [ "$algo" = softmax ] || [ "$algo" = decision_tree ] || continue
    case $task in M1|M2) $PY -m src.train_$algo --task "$task" --grid --changeable True ;; esac
  done
  $PY -m src.validate --task "$task"
  $PY -m src.finalize --best --task "$task"
}

grid M1 dummy logistic decision_tree      # M1 chốt trước M4 (exp_cancel_k dùng P(hủy) của M1)
grid M2 dummy softmax decision_tree
grid M3 decision_tree
for k in 7 14 30; do grid M4_k$k dummy linear_regression ridge lasso; done
grid M5 dummy bernoulli_nb logistic
grid M6 dummy multinomial_nb softmax
grid M7 dummy linear_regression ridge lasso
grid M8 pca                               # M8 chốt trước M9 (M9 dùng điểm chủ đề của M8)
grid M9 dummy decision_tree logistic
[ -n "${HOTEL_ML_SMOKE:-}" ] || $PY -m src.make_demo
echo "Xong train + validation. Xem docs/validation_summary.md; khi đã chốt xong mới chạy: python -m src.test"
