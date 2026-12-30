## Kết quả thực nghiệm

### Kết quả tổng hợp

@bang-ket-qua ghi chỉ số chính của chín mô hình đã chốt. Với F1, macro-F1 và PR-AUC, giá trị cao hơn là tốt hơn. Với MAE, giá trị thấp hơn là tốt hơn.

Bảng: Chỉ số chính của chín mô hình trên tập train và tập validation {#bang-ket-qua cot=4.4,3.4,2.4,2.6,3.2}
| Mô hình | Chỉ số chính | Train | Validation | Chỉ số phụ (validation) |
|---|---|---:|---:|---|
| Xác suất hủy | F1 | 0,8598 | 0,7014 | accuracy 0,8255 |
| Thời điểm hủy | macro-F1 | 0,7915 | 0,6985 | accuracy 0,7464 |
| Cây luật rủi ro | F1 | 0,5838 | 0,5743 | accuracy 0,7963 |
| Phòng 7 ngày | MAE (phòng) | 6,53 | 6,40 | R² 0,9696 |
| Phòng 14 ngày | MAE (phòng) | 8,54 | 8,08 | R² 0,9520 |
| Phòng 30 ngày | MAE (phòng) | 12,59 | 12,80 | R² 0,8735 |
| Đánh giá khẩn | PR-AUC | 0,9033 | 0,8698 | accuracy 0,9424 |
| Cảm xúc | macro-F1 | 0,7982 | 0,7393 | accuracy 0,8286 |
| Số sao | MAE (sao) | 0,4579 | 0,4805 | R² 0,7114 |

### Nhóm bài toán về đơn đặt phòng

**Xác suất hủy và cây luật rủi ro.** @bang-nhi-phan so các chỉ số của ba mô hình nhị phân ở ngưỡng 0,5. @hinh-ma-tran-nhi-phan cho biết số trường hợp đúng và sai tương ứng. Hai mô hình về hủy đơn được chấm trên 13.090 đơn, mô hình đánh giá khẩn được chấm trên 22.500 đánh giá.

Bảng: Chỉ số của ba mô hình nhị phân trên tập validation, ngưỡng 0,5 {#bang-nhi-phan cot=4,4,4,4}
| Chỉ số | Xác suất hủy | Cây luật rủi ro | Đánh giá khẩn |
|---|---:|---:|---:|
| Precision | 0,6625 | 0,6750 | 0,8365 |
| Recall | 0,7450 | 0,4997 | 0,7092 |
| F1 | 0,7014 | 0,5743 | 0,7676 |
| ROC-AUC | 0,8923 | 0,8300 | 0,9746 |
| PR-AUC | 0,7660 | 0,6116 | 0,8698 |

![Ma trận nhầm lẫn của ba mô hình nhị phân trên tập validation, ngưỡng 0,5](hinh/ma_tran_nhi_phan.png){#hinh-ma-tran-nhi-phan rong=14}

Trong 3.600 đơn hủy của tập validation, mô hình xác suất hủy phát hiện đúng 2.682 đơn, còn cây luật phát hiện 1.799 đơn.

Khi vận hành, ứng dụng dùng xác suất đã hiệu chỉnh để chia đơn thành ba nhóm với hai ngưỡng 0,2648 và 0,6457. @bang-nhom-rui-ro cho thấy nhóm Cao chỉ chiếm 15,7% số đơn nhưng chứa 45,8% số đơn hủy. Hai ngưỡng được chọn trên chính tập validation này.

Bảng: Kết quả chia nhóm rủi ro trên tập validation {#bang-nhom-rui-ro cot=4,4,4,4}
| Nhóm | Số đơn | Tỷ lệ trong tập | Tỷ lệ hủy thực tế |
|---|---:|---:|---:|
| Thấp | 7.924 | 60,5% | 6,99% |
| Trung bình | 3.106 | 23,7% | 45,0% |
| Cao | 2.060 | 15,7% | 80,0% |

**Thời điểm hủy.** Mô hình nhận diện tốt nhất lớp Sớm và kém nhất lớp Vừa (@bang-thoi-diem). Trong ma trận bên trái của @hinh-ma-tran-ba-lop, 340 trong 961 đơn lớp Vừa bị xếp sang lớp Sớm.

Bảng: Kết quả theo lớp của mô hình thời điểm hủy trên tập validation {#bang-thoi-diem cot=4,3,3,3,3}
| Lớp | Số đơn | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Sớm | 1.923 | 0,7827 | 0,9028 | 0,8384 |
| Vừa | 961 | 0,6360 | 0,5473 | 0,5884 |
| Sát ngày | 716 | 0,7658 | 0,5936 | 0,6688 |

![Ma trận nhầm lẫn của mô hình thời điểm hủy và mô hình cảm xúc trên tập validation](hinh/ma_tran_ba_lop.png){#hinh-ma-tran-ba-lop rong=15}

### Dự báo số phòng có khách

@bang-phong ghi sai số trên 362 cặp khách sạn và đêm. Sai số tăng khi dự báo xa hơn. Bias âm ở cả ba mốc cho thấy mô hình có xu hướng dự báo thiếu nhẹ, nên ứng dụng trừ thêm biên an toàn khi tính số đơn có thể nhận.

Bảng: Kết quả dự báo số phòng trên tập validation, đơn vị phòng trừ R² {#bang-phong cot=7,3,3,3}
| Chỉ số | 7 ngày | 14 ngày | 30 ngày |
|---|---:|---:|---:|
| MAE | 6,40 | 8,08 | 12,80 |
| RMSE | 8,18 | 10,28 | 16,69 |
| Sai số lớn nhất | 27,94 | 30,56 | 52,31 |
| Bias | −0,89 | −0,88 | −1,71 |
| R² | 0,9696 | 0,9520 | 0,8735 |
| Biên an toàn | 15,96 | 19,36 | 33,76 |

### Nhóm bài toán về đánh giá của khách

**Đánh giá khẩn.** Ở ngưỡng 0,5, mô hình bỏ sót 877 trong 3.016 đánh giá khẩn. Vì vậy, nhóm hạ ngưỡng xuống 0,2016 để recall trên tập validation đạt 0,9002. Khi đó, precision là 0,6722 và 17,95% số đánh giá bị gắn cờ.

**Cảm xúc.** Lớp Tích cực được nhận diện tốt nhất, lớp Trung lập kém nhất (@bang-cam-xuc). Precision của lớp Trung lập thấp vì 2.000 đánh giá Tích cực bị xếp vào lớp này.

Bảng: Kết quả theo lớp của mô hình cảm xúc trên tập validation {#bang-cam-xuc cot=4,3,3,3,3}
| Lớp | Số đánh giá | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Tiêu cực | 3.016 | 0,7532 | 0,8097 | 0,7804 |
| Trung lập | 3.034 | 0,4397 | 0,6546 | 0,5260 |
| Tích cực | 16.450 | 0,9644 | 0,8642 | 0,9115 |

**Số sao.** Mô hình lệch trung bình 0,48 sao so với số sao khách chấm. RMSE là 0,6359 sao và bias là 0,0220 sao, nghĩa là dự đoán gần như không lệch về một phía. Sai số lớn nhất là 3,66 sao.
