### Dự đoán số sao với Lasso Regression

#### Mô tả dữ liệu đầu vào

Task 3 (Dự đoán số sao) ước lượng `Rating` từ nội dung `Review`. Sáu đánh giá ngắn được chọn theo chỉ số dòng trong tập train của `reviews_clean` để có đủ mức 1–5 sao, có từ lặp và có câu vừa khen vừa chê. Mỗi dòng có ba cột TF-IDF và bốn cột khen chê.

Bảng: Đánh giá nguyên văn và chỉ số dòng sau tiền xử lý {#bang-ss-dl cot=1,2,11,1}
| Mã | Dòng | `Review` | Sao |
|---|---:|---|---:|
| D1 | 4206 | great hotel for the price you pay. very clean, good beds, great service. | 5 |
| D2 | 3268 | room was clean and staff was great. | 4 |
| D3 | 5020 | we had great rooms for price paid. very clean. would stay here again | 4 |
| D4 | 64311 | did not like how they handled my bill -- very questionable | 1 |
| D5 | 119644 | not clean. staff unattentive. rooms are small. will not stay here again. will not recommend. | 2 |
| D6 | 35059 | not great. clean, loud due to tenants, convenient to restaurants...you get what you pay for | 3 |

Bảng: Cấu hình huấn luyện {#bang-ss-ts cot=5,3,3,5}
| Tham số | Mô hình đã chốt | Chạy tay | Ghi chú |
|---|---|---|---|
| Số dòng train | 105.000 | 6 | Đủ các mức nhãn và hai batch. |
| `max_features` | 10.000 | 3 | Giới hạn số tích khi tính tay. |
| `min_df` | 2 | 2 | Giữ nguyên. |
| `ngram_max` | 2 | 2 | Giữ nguyên. |
| `sublinear_tf` | False | False | Giữ nguyên. |
| `them_khen_che` | True | True | Giữ nguyên. |
| `them_phu_dinh` | False | False | Giữ nguyên. |
| `them_do_dai` | False | False | Giữ nguyên. |
| `learning_rate` | 0,1 | 0,1 | Giữ nguyên. |
| `lr_schedule` | constant | constant | Giữ nguyên. |
| `power_t` | 0,5 | 0,5 | Không dùng với lịch này. |
| `epochs` | 200 | 200 | Giới hạn trên. |
| `batch_size` | 256 | 3 | Hai lần cập nhật mỗi epoch. |
| `momentum` | 0,9 | 0,9 | Giữ nguyên. |
| `early_stopping` | False | False | Giữ nguyên. |
| `validation_fraction` | 0,1 | 0,1 | Không tách holdout. |
| `n_iter_no_change` | 5 | 5 | Giữ nguyên. |
| `tol` | 0,001 | 0,001 | Giữ nguyên. |
| `fit_intercept` | True | True | Giữ nguyên. |
| `shuffle` | True | True | Giữ nguyên. |
| `random_state` | 42 | 42 | Giữ nguyên. |
| `alpha` | 0,000001 | 0,000001 | Giữ nguyên. |

Các phép tính dùng số chưa làm tròn. Khi thay số đã hiển thị, chữ số cuối có thể lệch một đơn vị.

Ký hiệu η chỉ learning rate, α chỉ độ mạnh Regularization. So với tài liệu môn học, mã nguồn mở rộng bằng Mini-batch Gradient Descent, xáo trộn trước mỗi epoch và Momentum. Lasso áp dụng Soft-thresholding cho trọng số.

#### Tiền xử lý

**TF-IDF.** Chuyển văn bản sang chữ thường, lấy từ có ít nhất hai ký tự và cặp từ liên tiếp. Với 6 dòng train, giữ các mục có số dòng chứa mục đó (df) từ 2 trở lên. Chọn ba mục có tổng số lần xuất hiện (tf) lớn nhất rồi sắp theo thứ tự chữ cái. Chuẩn hóa L2 riêng phần TF-IDF của từng dòng.

$$f_{ij}=tf_{ij}$$

$$idf_j=1+\ln\frac{1+m}{1+df_j},\quad u_{ij}=f_{ij}\,idf_j,\quad x_{ij}=\frac{u_{ij}}{\sqrt{\sum_{h=1}^{3}u_{ih}^2}}$$

Bảng: Từ vựng học trên sáu đánh giá {#bang-ss-idf}
| Từ | Tổng tf | df | idf |
|---|---:|---:|---:|
| clean | 5 | 5 | 1,1542 |
| great | 5 | 4 | 1,3365 |
| not | 5 | 3 | 1,5596 |

$$f_{12}=2,\quad idf_2=1+\ln\frac{1+6}{1+4}=1{,}3365,\quad u_{12}=2{,}0000\cdot 1{,}3365=2{,}6729$$

$$x_{12}=\frac{2{,}6729}{\sqrt{1{,}1542^2+2{,}6729^2+0^2}}=0{,}9181$$

Val là dòng 10537 của tập validation. Dòng này chỉ dùng để dự đoán; từ vựng, idf và thang đo đều học trên D1–D6.

Bảng: TF-IDF theo thứ tự clean, great, not {#bang-ss-tf cot=1,2,4,4,2,4}
| Mã | tf | f | u | L2 | Ba cột đầu |
|---|---|---|---|---|---|
| D1 | 1; 2; 0 | 1; 2; 0 | 1,1542; 2,6729; 0,0000 | 2,9115 | 0,3964; 0,9181; 0,0000 |
| D2 | 1; 1; 0 | 1; 1; 0 | 1,1542; 1,3365; 0,0000 | 1,7658 | 0,6536; 0,7568; 0,0000 |
| D3 | 1; 1; 0 | 1; 1; 0 | 1,1542; 1,3365; 0,0000 | 1,7658 | 0,6536; 0,7568; 0,0000 |
| D4 | 0; 0; 1 | 0; 0; 1 | 0,0000; 0,0000; 1,5596 | 1,5596 | 0,0000; 0,0000; 1,0000 |
| D5 | 1; 0; 3 | 1; 0; 3 | 1,1542; 0,0000; 4,6788 | 4,8191 | 0,2395; 0,0000; 0,9709 |
| D6 | 1; 1; 1 | 1; 1; 1 | 1,1542; 1,3365; 1,5596 | 2,3560 | 0,4899; 0,5673; 0,6620 |
| Val | 1; 1; 0 | 1; 1; 0 | 1,1542; 1,3365; 0,0000 | 1,7658 | 0,6536; 0,7568; 0,0000 |

**Đặc trưng bổ sung.** Đếm cả từ một ký tự. Gọi N là số từ, n = max(N; 1), a và c là số lần gặp từ khen và từ chê theo từ điển Hu & Liu.

Bảng: Số lần xuất hiện trong từng đánh giá {#bang-ss-dem}
| Mã | N | a | c |
|---|---|---|---|
| D1 | 13 | 4 | 0 |
| D2 | 7 | 2 | 0 |
| D3 | 13 | 2 | 0 |
| D4 | 10 | 1 | 1 |
| D5 | 15 | 2 | 0 |
| D6 | 16 | 3 | 1 |
| Val | 14 | 2 | 0 |

Bảng: Công thức và giá trị thô trên D6 {#bang-ss-ct cot=1,5,4,3,2}
| Cột | Đặc trưng | Công thức | Thay số | Giá trị |
|---|---|---|---|---|
| 4 | `ty_le_khen` | a/n | 3/16 | 0,1875 |
| 5 | `ty_le_che` | c/n | 1/16 | 0,0625 |
| 6 | `lan_lon_khen_che` | min(a; c)/n | 1/16 | 0,0625 |
| 7 | `can_bang_khen_che` | (a − c)/max(a + c; 1) | (3 − 1)/4 | 0,5000 |

**Chuẩn hóa từng cột bổ sung.** Với giá trị thô r, lấy phân vị 99% của trị tuyệt đối trên train. Nếu phân vị bằng 0, dùng 1 làm mẫu số. Cắt thương về [−1; 1] để giới hạn biên độ trước khi ghép vào sau ba cột TF-IDF.

$$q_j=P_{99}(|r_j|),\quad s_j=\begin{cases}q_j & q_j>0 \\ 1 & q_j=0\end{cases},\quad x_{ij}=\min(1;\max(-1;r_{ij}/s_j))$$

$$0{,}99(6-1)=4{,}95,\quad q_4=0{,}2857+0{,}95(0{,}3077-0{,}2857)=0{,}3066$$

$$x_{64}=\min(1;\max(-1;0{,}1875/0{,}3066))=0{,}6116$$

Bảng: Nội suy giữa phần tử thứ 5 và 6 sau khi sắp tăng dần {#bang-ss-q}
| Cột | Thứ 5 | Thứ 6 | Phân vị | Mẫu số |
|---|---|---|---|---|
| 4 | 0,2857 | 0,3077 | 0,3066 | 0,3066 |
| 5 | 0,0625 | 0,1000 | 0,0981 | 0,0981 |
| 6 | 0,0625 | 0,1000 | 0,0981 | 0,0981 |
| 7 | 1,0000 | 1,0000 | 1,0000 | 1,0000 |

Bảng: Giá trị thô {#bang-ss-r}
| Mã | 4 | 5 | 6 | 7 |
|---|---|---|---|---|
| D1 | 0,3077 | 0,0000 | 0,0000 | 1,0000 |
| D2 | 0,2857 | 0,0000 | 0,0000 | 1,0000 |
| D3 | 0,1538 | 0,0000 | 0,0000 | 1,0000 |
| D4 | 0,1000 | 0,1000 | 0,1000 | 0,0000 |
| D5 | 0,1333 | 0,0000 | 0,0000 | 1,0000 |
| D6 | 0,1875 | 0,0625 | 0,0625 | 0,5000 |
| Val | 0,1429 | 0,0000 | 0,0000 | 1,0000 |

Bảng: Các cột bổ sung của X sau chuẩn hóa {#bang-ss-x}
| Mã | 4 | 5 | 6 | 7 |
|---|---|---|---|---|
| D1 | 1,0000 | 0,0000 | 0,0000 | 1,0000 |
| D2 | 0,9319 | 0,0000 | 0,0000 | 1,0000 |
| D3 | 0,5018 | 0,0000 | 0,0000 | 1,0000 |
| D4 | 0,3262 | 1,0000 | 1,0000 | 0,0000 |
| D5 | 0,4349 | 0,0000 | 0,0000 | 1,0000 |
| D6 | 0,6116 | 0,6369 | 0,6369 | 0,5000 |
| Val | 0,4659 | 0,0000 | 0,0000 | 1,0000 |

**Chuẩn hóa nhãn.** Trừ trung bình và chia cho độ lệch chuẩn của sáu nhãn train để learning rate không phụ thuộc thang sao.

$$\bar y=\frac{5+4+4+1+2+3}{6}=3{,}1667,\qquad s_y=\sqrt{\frac{\sum_i(y_i-\bar y)^2}{m}}=\sqrt{\frac{10{,}8333}{6}}=1{,}3437$$

$$y'_i=\frac{y_i-\bar y}{s_y},\quad y'_1=\frac{5-3{,}1667}{1{,}3437}=1{,}3644,\quad y'=[1{,}3644;\; 0{,}6202;\; 0{,}6202;\; -1{,}6125;\; -0{,}8682;\; -0{,}1240]$$

#### Bước 1: Khởi tạo

Khởi tạo bảy trọng số, bias và các vận tốc bằng 0. Mỗi epoch xáo trộn sáu dòng với bộ sinh số ngẫu nhiên khởi tạo từ `random_state = 42`, rồi chia thành hai mini-batch.

$$w=v_w=[0;\; 0;\; 0;\; 0;\; 0;\; 0;\; 0],\qquad b=v_b=0$$

#### Bước 2: Tính giá trị dự đoán

$$\hat y'_i=\sum_{j=1}^7 x_{ij}w_j+b$$

**Epoch 1, mini-batch 1: D4, D3, D6.**

$$\hat y'_{4}=0{,}0000+0{,}0000=0{,}0000$$

$$\hat y'=[0{,}0000;\; 0{,}0000;\; 0{,}0000],\qquad y'=[-1{,}6125;\; 0{,}6202;\; -0{,}1240]$$

#### Bước 3: Tính sai số và hàm mất mát

Mỗi mini-batch B có N dòng. Sai số e dùng để tính đạo hàm ngay trong batch. Mã nguồn tính MSE và hàm mục tiêu J trên toàn bộ m dòng sau mỗi epoch.

$$e_i=\hat y'_i-y'_i,\qquad MSE=\frac{1}{m}\sum_i e_i^2,\qquad J=\frac{MSE}{2}+\alpha\sum_j|w_j|$$

$$Loss=MSE+\lambda\sum_j|w_j|,\quad \lambda=2\alpha=0{,}000002,\quad J=\frac{1}{2}Loss$$

Nhân Loss của tài liệu với 1/2 giữ nguyên điểm cực tiểu và triệt tiêu hệ số 2 khi lấy đạo hàm phần bình phương.

$$e=\hat y'-y'=[1{,}6125;\; -0{,}6202;\; 0{,}1240]$$

#### Bước 4: Tính đạo hàm của một nửa MSE

$$dw=\frac{X_B^Te}{N},\qquad db=\frac{1}{N}\sum_{i\in B}e_i$$

$$dw_{3}=\frac{1{,}0000\cdot 1{,}6125+0{,}6620\cdot 0{,}1240}{3}=0{,}5649,\qquad db=\frac{1{,}6125+(-0{,}6202)+0{,}1240}{3}=0{,}3721$$

#### Bước 5: Cập nhật tham số và áp dụng Soft-thresholding

$$v_w\leftarrow\mu v_w-\eta\,dw,\quad u=w+v_w,\quad v_b\leftarrow\mu v_b-\eta\,db,\quad b\leftarrow b+v_b$$

$$w_j\leftarrow\mathrm{sign}(u_j)\max(|u_j|-\eta\alpha;\,0)$$

Vận tốc v giữ quán tính của bước trước. Với trọng số khác 0, đạo hàm phần L1 là α nhân dấu của trọng số. Mã nguồn xử lý L1 sau bước Momentum: đưa hệ số tạm có trị tuyệt đối không vượt ngưỡng về 0, giữ nguyên vận tốc và không phạt bias.

$$\eta\alpha=0{,}1\cdot 0{,}000001=10^{-7}$$

$$v_1=0{,}9\cdot 0{,}0000-0{,}1\cdot (-0{,}1149)=0{,}0115,\quad u_1=0{,}0000+0{,}0115=0{,}0115$$

$$w_1=1\cdot\max(0{,}01148601-10^{-7};\,0)=0{,}01148591$$

$$v_b=0{,}9\cdot 0{,}0000-0{,}1\cdot 0{,}3721=-0{,}0372,\qquad b=0{,}0000+(-0{,}0372)=-0{,}0372$$

Bảng: Cập nhật ở epoch 1, mini-batch 1 {#bang-ss-cap11 cot=1.5,2,2,2.2,2.2,2,2.2}
| Hệ số | Cũ | Đạo hàm | $v$ cũ | $v$ mới | Tạm | Sau |
|---|---:|---:|---:|---:|---:|---:|
| $w_1$ | 0,0000 | −0,1149 | 0,0000 | 0,0115 | 0,0115 | 0,0115 |
| $w_2$ | 0,0000 | −0,1330 | 0,0000 | 0,0133 | 0,0133 | 0,0133 |
| $w_3$ | 0,0000 | 0,5649 | 0,0000 | −0,0565 | −0,0565 | −0,0565 |
| $w_4$ | 0,0000 | 0,0969 | 0,0000 | −0,0097 | −0,0097 | −0,0097 |
| $w_5$ | 0,0000 | 0,5638 | 0,0000 | −0,0564 | −0,0564 | −0,0564 |
| $w_6$ | 0,0000 | 0,5638 | 0,0000 | −0,0564 | −0,0564 | −0,0564 |
| $w_7$ | 0,0000 | −0,1861 | 0,0000 | 0,0186 | 0,0186 | 0,0186 |
| $b$ | 0,0000 | 0,3721 | 0,0000 | −0,0372 | −0,0372 | −0,0372 |

#### Lặp Bước 2 đến Bước 5 cho mini-batch thứ hai

**Epoch 1, mini-batch 2: D5, D2, D1.**

$$x_{5}w=0{,}2395\cdot 0{,}0115+0{,}9709\cdot (-0{,}0565)+0{,}4349\cdot (-0{,}0097)+1{,}0000\cdot 0{,}0186=-0{,}0377$$

$$\hat y'_{5}=-0{,}0377+(-0{,}0372)=-0{,}0749$$

$$\hat y'=[-0{,}0749;\; -0{,}0101;\; -0{,}0115],\qquad y'=[-0{,}8682;\; 0{,}6202;\; 1{,}3644]$$

$$e=\hat y'-y'=[0{,}7933;\; -0{,}6302;\; -1{,}3759]$$

$$dw_{2}=\frac{0{,}7568\cdot (-0{,}6302)+0{,}9181\cdot (-1{,}3759)}{3}=-0{,}5801,\qquad db=\frac{0{,}7933+(-0{,}6302)+(-1{,}3759)}{3}=-0{,}4043$$

$$v_1=0{,}9\cdot 0{,}0115-0{,}1\cdot (-0{,}2558)=0{,}0359,\quad u_1=0{,}0115+0{,}0359=0{,}0474$$

$$w_1=1\cdot\max(0{,}04740154-10^{-7};\,0)=0{,}04740144$$

$$v_b=0{,}9\cdot (-0{,}0372)-0{,}1\cdot (-0{,}4043)=0{,}0069,\qquad b=-0{,}0372+0{,}0069=-0{,}0303$$

Bảng: Cập nhật ở epoch 1, mini-batch 2 {#bang-ss-cap12 cot=1.5,2,2,2.2,2.2,2,2.2}
| Hệ số | Cũ | Đạo hàm | $v$ cũ | $v$ mới | Tạm | Sau |
|---|---:|---:|---:|---:|---:|---:|
| $w_1$ | 0,0115 | −0,2558 | 0,0115 | 0,0359 | 0,0474 | 0,0474 |
| $w_2$ | 0,0133 | −0,5801 | 0,0133 | 0,0700 | 0,0833 | 0,0833 |
| $w_3$ | −0,0565 | 0,2567 | −0,0565 | −0,0765 | −0,1330 | −0,1330 |
| $w_4$ | −0,0097 | −0,5394 | −0,0097 | 0,0452 | 0,0355 | 0,0355 |
| $w_5$ | −0,0564 | 0,0000 | −0,0564 | −0,0507 | −0,1071 | −0,1071 |
| $w_6$ | −0,0564 | 0,0000 | −0,0564 | −0,0507 | −0,1071 | −0,1071 |
| $w_7$ | 0,0186 | −0,4043 | 0,0186 | 0,0572 | 0,0758 | 0,0758 |
| $b$ | −0,0372 | −0,4043 | −0,0372 | 0,0069 | −0,0303 | −0,0303 |

#### Bước 6: Tính loss sau mỗi epoch và xét điều kiện dừng

Nếu J nhỏ hơn mốc tốt nhất trừ `tol`, cập nhật mốc tốt nhất và đặt lại bộ đếm. Nếu không, tăng bộ đếm lên một. Lịch constant giữ nguyên η và dừng khi bộ đếm đạt `n_iter_no_change`.

$$e=[-1{,}1881;\; -0{,}4475;\; -0{,}4628;\; 1{,}2465;\; 0{,}8114;\; -0{,}0007],\qquad MSE=\frac{4{,}0383}{6}=0{,}6731$$

$$J=\frac{0{,}6731}{2}+0{,}000001\cdot 0{,}5892=0{,}336527$$

Epoch 1: $J = 0{,}336527 < +\infty$, bộ đếm = 0.

#### Kết quả trung gian của epoch 2

**Epoch 2, mini-batch 1: D3, D5, D1.**

Bảng: Dự đoán và sai số trước cập nhật {#bang-ss-du1 cot=2,5,4,4}
| Mã | Nhãn chuẩn hóa | Dự đoán | Sai số |
|---|---:|---:|---:|
| D3 | 0,6202 | 0,1573 | −0,4628 |
| D5 | −0,8682 | −0,0568 | 0,8114 |
| D1 | 1,3644 | 0,1763 | −1,1881 |

Bảng: Cập nhật ở epoch 2, mini-batch 1 {#bang-ss-cap21 cot=1.5,2,2,2.2,2.2,2,2.2}
| Hệ số | Cũ | Đạo hàm | $v$ cũ | $v$ mới | Tạm | Sau |
|---|---:|---:|---:|---:|---:|---:|
| $w_1$ | 0,0474 | −0,1930 | 0,0359 | 0,0516 | 0,0990 | 0,0990 |
| $w_2$ | 0,0833 | −0,4803 | 0,0700 | 0,1110 | 0,1943 | 0,1943 |
| $w_3$ | −0,1330 | 0,2626 | −0,0765 | −0,0951 | −0,2281 | −0,2281 |
| $w_4$ | 0,0355 | −0,3558 | 0,0452 | 0,0763 | 0,1118 | 0,1118 |
| $w_5$ | −0,1071 | 0,0000 | −0,0507 | −0,0457 | −0,1528 | −0,1528 |
| $w_6$ | −0,1071 | 0,0000 | −0,0507 | −0,0457 | −0,1528 | −0,1528 |
| $w_7$ | 0,0758 | −0,2798 | 0,0572 | 0,0794 | 0,1552 | 0,1552 |
| $b$ | −0,0303 | −0,2798 | 0,0069 | 0,0342 | 0,0040 | 0,0040 |

**Epoch 2, mini-batch 2: D2, D4, D6.**

Bảng: Dự đoán và sai số trước cập nhật {#bang-ss-du2 cot=2,5,4,4}
| Mã | Nhãn chuẩn hóa | Dự đoán | Sai số |
|---|---:|---:|---:|
| D2 | 0,6202 | 0,4751 | −0,1450 |
| D4 | −1,6125 | −0,4933 | 1,1192 |
| D6 | −0,1240 | −0,0370 | 0,0871 |

Bảng: Cập nhật ở epoch 2, mini-batch 2 {#bang-ss-cap22 cot=1.5,2,2,2.2,2.2,2,2.2}
| Hệ số | Cũ | Đạo hàm | $v$ cũ | $v$ mới | Tạm | Sau |
|---|---:|---:|---:|---:|---:|---:|
| $w_1$ | 0,0990 | −0,0174 | 0,0516 | 0,0482 | 0,1472 | 0,1472 |
| $w_2$ | 0,1943 | −0,0201 | 0,1110 | 0,1019 | 0,2962 | 0,2962 |
| $w_3$ | −0,2281 | 0,3923 | −0,0951 | −0,1248 | −0,3530 | −0,3530 |
| $w_4$ | 0,1118 | 0,0944 | 0,0763 | 0,0592 | 0,1710 | 0,1710 |
| $w_5$ | −0,1528 | 0,3915 | −0,0457 | −0,0803 | −0,2331 | −0,2331 |
| $w_6$ | −0,1528 | 0,3915 | −0,0457 | −0,0803 | −0,2331 | −0,2331 |
| $w_7$ | 0,1552 | −0,0338 | 0,0794 | 0,0749 | 0,2301 | 0,2301 |
| $b$ | 0,0040 | 0,3537 | 0,0342 | −0,0046 | −0,0006 | −0,0006 |

$$e=[-0{,}6336;\; 0{,}0891;\; 0{,}0155;\; 0{,}8486;\; 0{,}8647;\; 0{,}0527],\qquad MSE=\frac{1{,}8801}{6}=0{,}3133$$

$$J=\frac{0{,}3133}{2}+0{,}000001\cdot 1{,}6636=0{,}156676$$

$$J_2=0{,}156676 < 0{,}336527-0{,}0010=0{,}335527$$

#### Kết quả trung gian đến khi dừng

Bảng: Hàm mất mát trên toàn bộ mẫu train {#bang-ss-lich cot=2,3,3,5,2}
| Epoch | MSE | J | Tốt nhất cũ − `tol` | Đếm |
|---:|---:|---:|---:|---:|
| 1 | 0,673052 | 0,336527 | +∞ | 0 |
| 2 | 0,313350 | 0,156676 | 0,335527 | 0 |
| 3 | 0,132154 | 0,066080 | 0,155676 | 0 |
| 4 | 0,153033 | 0,076520 | 0,065080 | 1 |
| 5 | 0,251710 | 0,125859 | 0,065080 | 2 |
| 6 | 0,264131 | 0,132070 | 0,065080 | 3 |
| 7 | 0,145920 | 0,072964 | 0,065080 | 4 |
| 8 | 0,067677 | 0,033842 | 0,065080 | 0 |
| 9 | 0,046857 | 0,023431 | 0,032842 | 0 |
| 10 | 0,079437 | 0,039721 | 0,022431 | 1 |
| 11 | 0,106214 | 0,053110 | 0,022431 | 2 |
| 12 | 0,084434 | 0,042220 | 0,022431 | 3 |
| 13 | 0,058917 | 0,029461 | 0,022431 | 4 |
| 14 | 0,044624 | 0,022315 | 0,022431 | 0 |
| 15 | 0,047397 | 0,023702 | 0,021315 | 1 |
| 16 | 0,053759 | 0,026883 | 0,021315 | 2 |
| 17 | 0,055269 | 0,027638 | 0,021315 | 3 |
| 18 | 0,043892 | 0,021949 | 0,021315 | 4 |
| 19 | 0,044394 | 0,022200 | 0,021315 | 5 |

Dừng ở epoch 19 (bộ đếm = 5). Không tách holdout và không xảy ra phân kỳ. Mô hình dùng trọng số cuối, quy đổi về đơn vị sao:

$$w=[-0{,}0609;\; 1{,}0302;\; -0{,}9003;\; 0{,}5236;\; -0{,}2565;\; -0{,}2565;\; 0{,}0052],\quad b=-0{,}3861$$

$$w^*=s_yw=[-0{,}0818;\; 1{,}3843;\; -1{,}2098;\; 0{,}7036;\; -0{,}3447;\; -0{,}3447;\; 0{,}0069],\quad b^*=s_y b+\bar y=2{,}6479$$

#### Giải thích cách mô hình tạo ra kết quả đầu ra

Dòng validation 10537: “rooms very clean. service was great. wish they had movies to order on cable.” Nhãn thật là 5 sao. Dùng từ vựng, idf và thang đo của tập train ở phần tiền xử lý (dòng Val):

$$tf=[1;\; 1;\; 0],\quad x_{1:3}=\frac{[1{,}1542;\; 1{,}3365;\; 0{,}0000]}{1{,}7658}=[0{,}6536;\; 0{,}7568;\; 0{,}0000]$$

$$x_{4:7}=[0{,}4659;\; 0{,}0000;\; 0{,}0000;\; 1{,}0000]$$

$$xw^*=0{,}6536\cdot (-0{,}0818)+0{,}7568\cdot 1{,}3843+0{,}4659\cdot 0{,}7036+1{,}0000\cdot 0{,}0069=1{,}3290$$

$$\hat y=xw^*+b^*=1{,}3290+2{,}6479=3{,}9769$$

$$\hat y_{\text{sao}}=\min(5;\,\max(1;\,3{,}9769))=3{,}9769$$

Mô hình nhỏ dự đoán 3,9769 sao, lệch 1,0231 sao.

Trên cùng dòng, mô hình đã chốt `so_sao__lasso` dự đoán 4,5974 sao sau khi cắt về [1; 5], lệch 0,4026 sao.

Đối chiếu với `TextFeatures`, `LassoRegressionGD` và `ClipRegressor` trong mã nguồn cho kết quả trùng khớp về đặc trưng, chuẩn hóa nhãn, trọng số, bias, MSE và J từng epoch, số epoch và dự đoán trước và sau khi cắt.
