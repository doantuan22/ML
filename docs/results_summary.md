# Kết quả trên tập test (sinh tự động, không sửa tay)
Chạy lúc 2026-12-31 14:13.

## Task 1. Có hủy không (chỉ số chính: f1)
| tập | f1 | f1_macro | precision | recall | specificity | accuracy | balanced_accuracy | roc_auc | pr_auc | brier | log_loss | positive_rate | predicted_positive_rate | n | threshold |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| test | 0.6653 | 0.7762 | 0.7334 | 0.6087 | 0.9158 | 0.8312 | 0.7623 | 0.8932 | 0.7651 | 0.1157 | 0.3624 | 0.2755 | 0.2287 | 13070.0000 | 0.5000 |
| test, theo kết luận của ứng dụng | 0.6653 | 0.7762 | 0.7334 | 0.6087 | 0.9158 | 0.8312 | 0.7623 | 0.8932 | 0.7651 | 0.1157 | 0.3624 | 0.2755 | 0.2287 | 13070.0000 | 0.5000 |
| validation | 0.7014 | 0.7891 | 0.6625 | 0.7450 | 0.8561 | 0.8255 | 0.8005 | 0.8923 | 0.7660 | 0.1222 | 0.3786 | 0.2750 | 0.3092 | 13090.0000 | 0.5000 |

## Task 2. Thời điểm hủy (chỉ số chính: f1_macro)
| tập | f1_macro | f1_weighted | precision_macro | recall_macro | accuracy | balanced_accuracy | log_loss | n | f1_Som | precision_Som | recall_Som | f1_Vua | precision_Vua | recall_Vua | f1_Sat_ngay | precision_Sat_ngay | recall_Sat_ngay |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| test | 0.6830 | 0.7263 | 0.7116 | 0.6667 | 0.7348 | 0.6667 | 0.6256 | 3601.0000 | 0.8324 | 0.7795 | 0.8929 | 0.5840 | 0.6193 | 0.5524 | 0.6326 | 0.7361 | 0.5546 |
| test, theo kết luận của ứng dụng | 0.6832 | 0.7285 | 0.7419 | 0.6583 | 0.7442 | 0.6583 | 0.6256 | 3601.0000 | 0.8385 | 0.7539 | 0.9444 | 0.5843 | 0.6824 | 0.5109 | 0.6267 | 0.7894 | 0.5196 |
| validation | 0.6985 | 0.7379 | 0.7282 | 0.6812 | 0.7464 | 0.6812 | 0.6507 | 3600.0000 | 0.8384 | 0.7827 | 0.9028 | 0.5884 | 0.6360 | 0.5473 | 0.6688 | 0.7658 | 0.5936 |

## Task 3. Số sao (chỉ số chính: mae)
| tập | mae | rmse | r2 | median_ae | max_error | bias | n |
|---|---|---|---|---|---|---|---|
| test | 0.4812 | 0.6354 | 0.7118 | 0.4001 | 4.0000 | 0.0225 | 22500.0000 |
| validation | 0.4805 | 0.6359 | 0.7114 | 0.4023 | 3.6590 | 0.0220 | 22500.0000 |

## Task 4. Cảm xúc (chỉ số chính: f1_macro)
| tập | f1_macro | f1_weighted | precision_macro | recall_macro | accuracy | balanced_accuracy | log_loss | n | f1_Tieu_cuc | precision_Tieu_cuc | recall_Tieu_cuc | f1_Trung_lap | precision_Trung_lap | recall_Trung_lap | f1_Tich_cuc | precision_Tich_cuc | recall_Tich_cuc |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| test | 0.7373 | 0.8408 | 0.7174 | 0.7733 | 0.8275 | 0.7733 | 0.4218 | 22500.0000 | 0.7780 | 0.7515 | 0.8064 | 0.5230 | 0.4379 | 0.6493 | 0.9109 | 0.9629 | 0.8643 |
| validation | 0.7393 | 0.8420 | 0.7191 | 0.7762 | 0.8286 | 0.7762 | 0.4230 | 22500.0000 | 0.7804 | 0.7532 | 0.8097 | 0.5260 | 0.4397 | 0.6546 | 0.9115 | 0.9644 | 0.8642 |

## Task 5. Cần phản hồi gấp (chỉ số chính: pr_auc)
| tập | f1 | f1_macro | precision | recall | specificity | accuracy | balanced_accuracy | roc_auc | pr_auc | brier | log_loss | positive_rate | predicted_positive_rate | n | threshold |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| test | 0.6466 | 0.8131 | 0.7954 | 0.5446 | 0.9903 | 0.9615 | 0.7675 | 0.9786 | 0.7818 | 0.0269 | 0.0914 | 0.0647 | 0.0443 | 22500.0000 | 0.5000 |
| test, theo kết luận của ứng dụng | 0.6672 | 0.8175 | 0.5266 | 0.9100 | 0.9434 | 0.9412 | 0.9267 | 0.9786 | 0.7818 | 0.0269 | 0.0914 | 0.0647 | 0.1118 | 22500.0000 | 0.1366 |
| validation | 0.6472 | 0.8135 | 0.8078 | 0.5398 | 0.9911 | 0.9619 | 0.7655 | 0.9789 | 0.7847 | 0.0269 | 0.0916 | 0.0647 | 0.0432 | 22500.0000 | 0.5000 |
