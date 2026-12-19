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
    case $task in xac_suat_huy|thoi_diem_huy) $PY -m src.train_$algo --task "$task" --grid --changeable True ;; esac
  done
  $PY -m src.validate --task "$task"
  $PY -m src.finalize --best --task "$task"
}

grid xac_suat_huy dummy logistic decision_tree      # xac_suat_huy chốt trước du_bao_phong (exp_cancel_k dùng P(hủy) của xac_suat_huy)
grid thoi_diem_huy dummy softmax decision_tree
grid luat_rui_ro_huy decision_tree
for k in 7 14 30; do grid du_bao_phong_k$k dummy linear_regression ridge lasso; done
grid review_khan dummy bernoulli_nb logistic
grid cam_xuc dummy multinomial_nb softmax
grid so_sao dummy linear_regression ridge lasso
grid chu_de_phan_nan pca                               # chu_de_phan_nan chốt trước luat_chu_de (luat_chu_de dùng điểm chủ đề của chu_de_phan_nan)
grid luat_chu_de dummy decision_tree logistic
[ -n "${HOTEL_ML_SMOKE:-}" ] || $PY -m src.make_demo
echo "Xong train + validation. Xem docs/validation_summary.md; khi đã chốt xong mới chạy: python -m src.test"
