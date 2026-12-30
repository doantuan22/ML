## Kết quả thực nghiệm

### Kết quả tổng hợp

@bang-ket-qua-tong-hop tổng hợp điểm số trên tập train và tập validation của chín mô hình đã chốt, kèm chỉ số phụ trên validation. @hinh-train-val minh họa tương quan giữa hai tập theo từng nhóm đơn vị đo.

Bảng: Kết quả tổng hợp của chín mô hình đã chốt trên tập train và tập validation {#bang-ket-qua-tong-hop cot=3.5,2.4,2.2,2.4,2.5,3.0}
| Mô hình | Chỉ số chính | Train | Validation | Chênh lệch | Chỉ số phụ (validation) |
|---|---|---:|---:|---:|---|
| Xác suất hủy | F1 | 0,8598 | 0,7014 | 0,1585 | accuracy 0,8255 |
| Thời điểm hủy | macro-F1 | 0,7915 | 0,6985 | 0,0930 | accuracy 0,7464 |
| Cây luật rủi ro | F1 | 0,5838 | 0,5743 | 0,0095 | accuracy 0,7963 |
| Phòng 7 ngày | MAE (phòng) | 6,5311 | 6,3983 | 0,1328 | $R^2$ 0,9696 |
| Phòng 14 ngày | MAE (phòng) | 8,5421 | 8,0841 | 0,4580 | $R^2$ 0,9520 |
| Phòng 30 ngày | MAE (phòng) | 12,5914 | 12,7974 | −0,2060 | $R^2$ 0,8735 |
| Đánh giá khẩn | PR-AUC | 0,9033 | 0,8698 | 0,0334 | accuracy 0,9424 |
| Cảm xúc | macro-F1 | 0,7982 | 0,7393 | 0,0589 | accuracy 0,8286 |
| Số sao | MAE (sao) | 0,4579 | 0,4805 | −0,0226 | $R^2$ 0,7114 |

![Chỉ số chính trên tập train và tập validation của chín mô hình đã chốt](hinh/ket_qua_train_val.png){#hinh-train-val rong=15}

### Nhóm bài toán về đơn đặt phòng

Trên tập validation gồm 13.090 đơn (3.600 đơn hủy), @bang-chi-so-don tổng hợp các chỉ số phân loại nhị phân tại ngưỡng $0{,}5$, còn @hinh-ma-tran-nhi-phan hiển thị ma trận nhầm lẫn của cả ba mô hình nhị phân.

Bảng: Chỉ số phân loại nhị phân trên tập validation ở ngưỡng 0,5 {#bang-chi-so-don cot=3.4,3.1,3.1,3.1,3.3}
| Chỉ số | Xác suất hủy | Cây luật rủi ro | Đánh giá khẩn | Ý nghĩa ngắn |
|---|---:|---:|---:|---|
| precision | 0,6625 | 0,6750 | 0,8365 | Độ chính xác khi gắn cờ |
| recall | 0,7450 | 0,4997 | 0,7092 | Tỷ lệ phát hiện lớp dương |
| F1 | 0,7014 | 0,5743 | 0,7676 | Trung bình điều hòa |
| ROC-AUC | 0,8923 | 0,8300 | 0,9746 | Xếp hạng tổng thể |
| PR-AUC | 0,7660 | 0,6116 | 0,8698 | Xếp hạng lớp dương |
| Brier score | 0,1222 | 0,1418 | 0,0414 | Sai số xác suất |

![Ma trận nhầm lẫn trên tập validation của ba mô hình nhị phân tại ngưỡng 0,5](hinh/ma_tran_nhi_phan.png){#hinh-ma-tran-nhi-phan rong=15}

Từ @hinh-ma-tran-nhi-phan, mô hình xác suất hủy nhận diện đúng 2.682 đơn hủy và bỏ sót 918 đơn. Cây luật rủi ro có 47 nút lá (4 Cao, 29 Trung bình, 14 Thấp), nhận diện đúng 1.799 đơn hủy tại ngưỡng $0{,}5$ (lá số 37 có tỷ lệ hủy đúng $0{,}5000$ trên train, gồm 59 đơn validation, được tính vào lớp Hủy).

Nhóm hiệu chỉnh xác suất của mô hình xác suất hủy bằng Sigmoid Calibration trên chính tập validation, đưa xác suất hủy trung bình từ 0,3419 xuống 0,2750 (bằng tỷ lệ hủy thật). Cũng trên chính tập validation này, hai ngưỡng phân nhóm rủi ro được chọn tại 0,2648 và 0,6457 (nhóm Thấp hủy không quá 7%, nhóm Cao đạt precision tối thiểu 80%): Thấp ($\le 0{,}2648$) có 7.924 đơn (60,5%), hủy 6,99%; Trung bình có 3.106 đơn (23,7%), hủy 45,01%; Cao ($\ge 0{,}6457$) có 2.060 đơn (15,7%), hủy 80,00%, bao phủ 45,8% số đơn hủy.

Đối với mô hình thời điểm hủy trên 3.600 đơn hủy validation, nhãn quyết định theo xác suất thô lớn nhất, còn xác suất hiệu chỉnh trên validation chỉ dùng tính tiền có thể mất. @bang-ket-qua-thoi-diem và @hinh-ma-tran-ba-lop ghi nhận kết quả từng lớp của hai bài toán ba lớp.

Bảng: Kết quả theo từng lớp của mô hình thời điểm hủy trên tập validation {#bang-ket-qua-thoi-diem cot=3.5,3.0,3.0,3.0,3.5}
| Lớp thời điểm | Số đơn thật | precision | recall | F1 |
|---|---:|---:|---:|---:|
| Sớm (> 30 ngày) | 1.923 | 0,7827 | 0,9028 | 0,8384 |
| Vừa (8–30 ngày) | 961 | 0,6360 | 0,5473 | 0,5884 |
| Sát ngày ($\le 7$ ngày) | 716 | 0,7658 | 0,5936 | 0,6688 |

![Ma trận nhầm lẫn trên tập validation của mô hình thời điểm hủy và mô hình cảm xúc](hinh/ma_tran_ba_lop.png){#hinh-ma-tran-ba-lop rong=15}

### Dự báo số phòng có khách

Ba mô hình Ridge Regression được chấm trên cùng 362 cặp khách sạn và đêm của tập validation. Toàn bộ chỉ số sai số và biên an toàn được tổng hợp trong @bang-ket-qua-phong.

Bảng: Kết quả dự báo số phòng có khách trên tập validation (362 quan sát) {#bang-ket-qua-phong cot=5.0,3.5,3.5,4.0}
| Chỉ số | Mốc 7 ngày | Mốc 14 ngày | Mốc 30 ngày |
|---|---:|---:|---:|
| MAE (phòng) | 6,3983 | 8,0841 | 12,7974 |
| RMSE (phòng) | 8,1772 | 10,2831 | 16,6906 |
| Trung vị sai số tuyệt đối (phòng) | 5,2670 | 6,4769 | 9,7369 |
| Sai số tuyệt đối lớn nhất (phòng) | 27,9411 | 30,5633 | 52,3120 |
| Bias (phòng) | −0,8916 | −0,8757 | −1,7115 |
| $R^2$ | 0,9696 | 0,9520 | 0,8735 |
| Biên an toàn (phòng) | 15,96 | 19,36 | 33,76 |

Cả ba mốc đều có bias âm nhẹ. Từ 176, 190 và 172 đêm dự báo thiếu trên tập validation ở ba mốc, nhóm tính biên an toàn ở phân vị 90% ngay trên chính tập validation (15,96; 19,36 và 33,76 phòng) để kết hợp với sức chứa từ tập train (City Hotel 225, Resort Hotel 184 phòng).

### Nhóm bài toán về đánh giá của khách

Ba mô hình văn bản cùng chấm trên 22.500 nhận xét validation. Với bài toán đánh giá khẩn (3.016 mẫu khẩn), kết quả tại ngưỡng $0{,}5$ nằm ở @bang-chi-so-don và @hinh-ma-tran-nhi-phan; ngưỡng vận hành **0,2016** được chọn trên chính tập validation để recall đạt ít nhất 0,90, cho recall 0,9002, precision 0,6722 và gắn cờ 17,95% đánh giá validation.

@bang-ket-qua-cam-xuc liệt kê kết quả từng lớp của mô hình cảm xúc, tương ứng ma trận bên phải của @hinh-ma-tran-ba-lop. Với dự đoán số sao, Lasso cắt đầu ra về $[1; 5]$ đạt MAE 0,4805 sao, RMSE 0,6359 sao, trung vị sai số tuyệt đối 0,4023 sao, $R^2$ 0,7114, bias +0,0220 sao và sai số tuyệt đối lớn nhất 3,6590 sao.

Bảng: Kết quả theo từng lớp của mô hình cảm xúc trên tập validation {#bang-ket-qua-cam-xuc cot=3.5,3.0,3.0,3.0,3.5}
| Lớp cảm xúc | Số mẫu thật | precision | recall | F1 |
|---|---:|---:|---:|---:|
| Tiêu cực (1–2 sao) | 3.016 | 0,7532 | 0,8097 | 0,7804 |
| Trung lập (3 sao) | 3.034 | 0,4397 | 0,6546 | 0,5260 |
| Tích cực (4–5 sao) | 16.450 | 0,9644 | 0,8642 | 0,9115 |
