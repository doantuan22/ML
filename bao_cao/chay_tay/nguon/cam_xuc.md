### Phân loại cảm xúc với Softmax Regression

#### Mô tả dữ liệu đầu vào

Từ nội dung `Review`, mô hình dự đoán `sentiment`: tích cực, tiêu cực hoặc trung lập. Nhóm chọn có chủ đích sáu đánh giá tiếng Anh ngắn trong tập train của `reviews_clean`. Các câu có từ chung để tính TF-IDF, có từ lặp để thấy tác dụng của logarit và có cả phủ định. Số mẫu ba lớp khác nhau để thấy cách tính trọng số lớp.

Bảng: Đánh giá nguyên văn và chỉ số dòng trong bảng đã tiền xử lý {#bang-cx-dl cot=1,1.7,10,2.5}
| Mã | Dòng | `Review` | `sentiment` |
|---|---|---|---|
| D1 | 4206 | great hotel for the price you pay. very clean, good beds, great service. | Tich_cuc |
| D2 | 3268 | room was clean and staff was great. | Tich_cuc |
| D3 | 5020 | we had great rooms for price paid. very clean. would stay here again | Tich_cuc |
| D4 | 64311 | did not like how they handled my bill -- very questionable | Tieu_cuc |
| D5 | 119644 | not clean. staff unattentive. rooms are small. will not stay here again. will not recommend. | Tieu_cuc |
| D6 | 35059 | not great. clean, loud due to tenants, convenient to restaurants...you get what you pay for | Trung_lap |

Bảng: Tham số huấn luyện và tạo đặc trưng {#bang-cx-ts cot=4.6,3.2,3.2,5}
| Tham số | Mô hình đã chốt | Chạy tay | Ghi chú |
|---|---|---|---|
| `max_features` | 20.000 | 3 | Giới hạn số cột TF-IDF |
| `min_df` | 3 | 2 | Giữ từ có ở hai câu trở lên |
| `ngram_max` | 2 | 2 | Giữ nguyên |
| `sublinear_tf` | True | True | Giữ nguyên |
| Cột bổ sung | Khen, chê, phủ định, độ dài | `ty_le_khen` | Giữ một cột để tính tay |
| `batch_size` | 256 | 3 | Hai lần cập nhật mỗi epoch |
| `learning_rate` | 0,5 | 0,5 | Giữ nguyên |
| `momentum` | 0,9 | 0,9 | Giữ nguyên |
| `alpha` | 0,00002 | 0,00002 | Giữ nguyên |
| `l1_ratio` | 0 | 0 | Giữ nguyên |
| `class_weight` | balanced | balanced | Giữ nguyên |
| `fit_intercept` | True | True | Giữ nguyên |
| `shuffle` | True | True | Giữ nguyên |
| `random_state` | 42 | 42 | Giữ nguyên |
| `lr_schedule` | adaptive | adaptive | Giữ nguyên |
| `tol` | 0,0001 | 0,0001 | Giữ nguyên |
| `n_iter_no_change` | 5 | 5 | Giữ nguyên |
| `early_stopping` | False | False | Giữ nguyên |
| `epochs` | 200 | 1.000 | Tăng trần để thấy lúc dừng theo ngưỡng |

Nhóm tính bằng số chưa làm tròn, trình bày bốn chữ số thập phân hoặc sáu khi cần. Nếu tính lại từ số đã làm tròn, chữ số cuối có thể lệch một đơn vị.

#### Tiền xử lý

**TF-IDF.** Đổi về chữ thường, lấy các từ có ít nhất hai ký tự chữ, số hoặc gạch dưới và các cặp từ liên tiếp. Gọi $tf_{ij}$ là số lần từ hoặc cặp từ $j$ xuất hiện trong câu $i$, $df_j$ là số câu chứa nó. Sau khi loại các mục có $df_j < 2$, giữ ba mục có tổng số lần xuất hiện lớn nhất. Sắp cột theo thứ tự chữ cái.

$$f_{ij}=\begin{cases}1+\ln(tf_{ij}) & tf_{ij}>0 \\ 0 & tf_{ij}=0\end{cases}\qquad idf_j=1+\ln\frac{1+m}{1+df_j}$$

$$u_{ij}=f_{ij}\,idf_j,\qquad x_{ij}=\frac{u_{ij}}{\sqrt{\sum_{h=1}^{3}u_{ih}^2}}$$

Logarit làm giảm ảnh hưởng của từ lặp. Từ có mặt ở nhiều câu được gán idf thấp hơn. Chuẩn hóa L2 đưa độ dài mỗi vector khác không về một.

Bảng: Từ vựng học trên sáu câu train {#bang-cx-idf}
| Từ | Tổng số lần | $df_j$ | $idf_j$ |
|---|---:|---:|---:|
| clean | 5 | 5 | 1,1542 |
| great | 5 | 4 | 1,3365 |
| not | 5 | 3 | 1,5596 |

Ví dụ, trong D1, “great” xuất hiện hai lần:

$$f_{12}=1+\ln 2=1{,}6931,\qquad idf_2=1+\ln\frac{1+6}{1+4}=1{,}3365$$

$$u_{12}=1{,}6931\cdot 1{,}3365=2{,}2628$$

$$x_{12}=\frac{2{,}2628}{\sqrt{1{,}1542^2+2{,}2628^2+0^2}}=0{,}8908$$

Bảng: Tần số và tích trước chuẩn hóa theo thứ tự clean, great, not {#bang-cx-tf cot=1,2,5,5,2.2}
| Mã | $tf_i$ | $f_i$ | $u_i$ | Chuẩn L2 |
|---|---|---|---|---|
| D1 | 1; 2; 0 | 1,0000; 1,6931; 0,0000 | 1,1542; 2,2628; 0,0000 | 2,5402 |
| D2 | 1; 1; 0 | 1,0000; 1,0000; 0,0000 | 1,1542; 1,3365; 0,0000 | 1,7658 |
| D3 | 1; 1; 0 | 1,0000; 1,0000; 0,0000 | 1,1542; 1,3365; 0,0000 | 1,7658 |
| D4 | 0; 0; 1 | 0,0000; 0,0000; 1,0000 | 0,0000; 0,0000; 1,5596 | 1,5596 |
| D5 | 1; 0; 3 | 1,0000; 0,0000; 2,0986 | 1,1542; 0,0000; 3,2730 | 3,4706 |
| D6 | 1; 1; 1 | 1,0000; 1,0000; 1,0000 | 1,1542; 1,3365; 1,5596 | 2,3560 |

**Tỷ lệ từ khen.** Đếm cả từ một ký tự và từng lần lặp. Từ điển Hu & Liu tính cả “great” trong “not great”. Chia tỷ lệ cho phân vị 99% trên train rồi cắt về đoạn $[-1;1]$ để cột này có cùng thang với TF-IDF.

$$r_i=\frac{\text{số lần gặp từ khen}}{\text{số từ}},\quad q=Q_{99\%}(|r|),\quad x_{i4}=\max(-1,\min(1,r_i/q))$$

Vị trí phân vị tính từ 0 là 0,99 × (6 − 1) = 4,95, nên nội suy giữa hai tỷ lệ lớn nhất. D1 có các từ khen: great, clean, good, great.

$$q=0{,}2857+0{,}95(0{,}3077-0{,}2857)=0{,}3066$$

$$r_1=\frac{4}{13}=0{,}3077,\qquad x_{14}=\min(1,0{,}3077/0{,}3066)=1{,}0000$$

Bảng: Ma trận X gồm ba cột TF-IDF và tỷ lệ từ khen đã đổi thang {#bang-cx-x}
| Mã | Khen / số từ | $r_i$ | clean | great | not | $x_{i4}$ |
|---|:---:|---:|---:|---:|---:|---:|
| D1 | 4/13 | 0,3077 | 0,4544 | 0,8908 | 0,0000 | 1,0000 |
| D2 | 2/7 | 0,2857 | 0,6536 | 0,7568 | 0,0000 | 0,9319 |
| D3 | 2/13 | 0,1538 | 0,6536 | 0,7568 | 0,0000 | 0,5018 |
| D4 | 1/10 | 0,1000 | 0,0000 | 0,0000 | 1,0000 | 0,3262 |
| D5 | 2/15 | 0,1333 | 0,3326 | 0,0000 | 0,9431 | 0,4349 |
| D6 | 3/16 | 0,1875 | 0,4899 | 0,5673 | 0,6620 | 0,6116 |

**One-hot Encoding và trọng số lớp.** Các cột của Y theo thứ tự `classes_`: `Tich_cuc`, `Tieu_cuc`, `Trung_lap`. Chỉ cột của nhãn thật bằng 1. Với $m_k$ câu thuộc lớp $k$, mỗi câu của lớp đó nhận trọng số $s_i$ sao cho tổng trọng số mỗi lớp bằng nhau.

$$s_i=\frac{m}{K m_k},\qquad s_{1}=\frac{6}{3\cdot 3}=0{,}6667,\quad s_{4}=\frac{6}{3\cdot 2}=1{,}0000,\quad s_{6}=\frac{6}{3\cdot 1}=2{,}0000$$

Bảng: Nhãn và trọng số từng câu {#bang-cx-y}
| Mã | Lớp | $Y_i$ | $s_i$ |
|---|---|---|---|
| D1 | Tich_cuc | 1; 0; 0 | 0,6667 |
| D2 | Tich_cuc | 1; 0; 0 | 0,6667 |
| D3 | Tich_cuc | 1; 0; 0 | 0,6667 |
| D4 | Tieu_cuc | 0; 1; 0 | 1,0000 |
| D5 | Tieu_cuc | 0; 1; 0 | 1,0000 |
| D6 | Trung_lap | 0; 0; 1 | 2,0000 |

#### Bước 1: Khởi tạo trọng số và bias

Mỗi đặc trưng có một hệ số cho mỗi lớp. Khởi tạo cả trọng số, bias và vận tốc Momentum bằng 0.

$$W=v_W=0_{4\times3},\qquad b=v_b=[0;0;0]$$

So với công thức buổi 8, mã nguồn thêm Mini-batch Gradient Descent, xáo trộn mỗi epoch, trọng số lớp, Regularization L2, Momentum và learning rate thích nghi. Nhóm ký hiệu learning rate là $\eta$, độ mạnh Regularization là $\alpha$. Dùng `np.random.default_rng(42)` và gọi `permutation(6)` ở đầu epoch 1 được chỉ số từ 0: 3; 2; 5; 4; 1; 0. Chia theo thứ tự này thành hai batch, mỗi batch thực hiện các bước 2 đến 5.

#### Bước 2: Tính điểm và xác suất Softmax

$$Z=X_B W+b,\qquad M_i=\max_k z_{ik},\qquad P_{ik}=\frac{e^{z_{ik}}}{\sum_j e^{z_{ij}}}=\frac{e^{z_{ik}-M_i}}{\sum_j e^{z_{ij}-M_i}}$$

Cộng cùng vector bias vào từng dòng của batch B. Trừ điểm lớn nhất trên dòng tương đương nhân tử và mẫu với cùng một số dương. Xác suất không đổi, còn số mũ không dương nên tránh tràn số.

**Epoch 1, batch 1.** Với D4, cả ba lớp đều có điểm bằng 0:

$$z_{4,k}=[0{,}0000;\; 0{,}0000;\; 1{,}0000;\; 0{,}3262]\cdot 0_{4\times1}+0=0,\quad P_{4,k}=\frac{e^0}{3e^0}=0{,}3333$$

Bảng: Điểm, xác suất và Cross-entropy trước cập nhật (epoch 1, batch 1) {#bang-cx-p0 cot=1,6,5.4,2}
| Mã | $z_i$ | $P_i$ | $\ell_i$ |
|---|---|---|---|
| D4 | 0,0000; 0,0000; 0,0000 | 0,3333; 0,3333; 0,3333 | 1,0986 |
| D3 | 0,0000; 0,0000; 0,0000 | 0,3333; 0,3333; 0,3333 | 1,0986 |
| D6 | 0,0000; 0,0000; 0,0000 | 0,3333; 0,3333; 0,3333 | 1,0986 |

#### Bước 3: Tính Cross-entropy có trọng số

Do Y chỉ có một số 1 trên mỗi dòng, chỉ xác suất của lớp thật góp vào mất mát. Mã nguồn chặn xác suất dưới ở $10^{-15}$ trước khi lấy logarit. Nhóm tính thêm mất mát batch để minh họa. Hàm `fit` chỉ ghi mất mát toàn tập train sau mỗi epoch.

$$\ell_i=-\sum_{k=1}^K Y_{ik}\ln P_{ik},\qquad S_B=\sum_{i\in B}s_i,\qquad L_B=\frac{\sum_{i\in B}s_i\ell_i}{S_B}$$

$$\ell_{4}=-\ln 0{,}3333=1{,}0986,\quad S_B=1{,}0000+0{,}6667+2{,}0000=3{,}6667$$

$$L_B=\frac{1{,}0000\cdot 1{,}0986+0{,}6667\cdot 1{,}0986+2{,}0000\cdot 1{,}0986}{3{,}6667}=1{,}0986$$

#### Bước 4: Tính đạo hàm theo trọng số và bias

Đạo hàm Cross-entropy qua Softmax theo điểm là xác suất trừ nhãn One-hot. Nhân từng dòng sai số với trọng số mẫu rồi chia tổng đóng góp cho tổng trọng số batch. Regularization L2 chỉ phạt W nên cộng $\alpha W$ vào đạo hàm theo W.

$$E_i=s_i(P_i-Y_i),\quad dW=\frac{X_B^T E}{S_B}+\alpha W,\quad db=\frac{\sum_{i\in B} E_i}{S_B}$$

$$E_{4}=1{,}0000([0{,}3333;\; 0{,}3333;\; 0{,}3333]-[0;\; 1;\; 0])=[0{,}3333;\; -0{,}6667;\; 0{,}3333]$$

Bảng: Sai số có trọng số (epoch 1, batch 1), tổng trọng số 3,6667, mất mát 1,0986 {#bang-cx-e0}
| Mã | $s_i$ | Tich_cuc | Tieu_cuc | Trung_lap |
|---|---:|---:|---:|---:|
| D4 | 1,0000 | 0,3333 | −0,6667 | 0,3333 |
| D3 | 0,6667 | −0,4444 | 0,2222 | 0,2222 |
| D6 | 2,0000 | 0,6667 | 0,6667 | −1,3333 |

Ví dụ với hệ số của “clean” và bias ở lớp tích cực:

$$R_{11}=\frac{0{,}0000\cdot 0{,}3333+0{,}6536\cdot (-0{,}4444)+0{,}4899\cdot 0{,}6667}{3{,}6667}=0{,}009846$$

$$dW_{11}=R_{11}+0{,}000020\cdot 0{,}0000=0{,}009846$$

$$db_1=\frac{0{,}3333+(-0{,}4444)+0{,}6667}{3{,}6667}=0{,}1515$$

#### Bước 5: Cập nhật tham số bằng Momentum

Với $a$ là W hoặc b, vận tốc giữ lại một phần hướng cập nhật trước, rồi trừ đạo hàm nhân learning rate. Khi $\mu=0$, công thức trở về $a'=a-\eta\,da$ của buổi 8.

$$v'_a=\mu v_a-\eta\,da,\qquad a'=a+v'_a$$

$$v'_{W_{11}}=0{,}9\cdot 0{,}0000-0{,}5\cdot 0{,}009846=-0{,}0049$$

$$W'_{11}=0{,}0000+(-0{,}0049)=-0{,}0049$$

$$v'_{b_1}=0{,}9\cdot 0{,}0000-0{,}5\cdot 0{,}151515=-0{,}0758$$

$$b'_1=0{,}0000+(-0{,}0758)=-0{,}0758$$

Bảng: Đạo hàm, vận tốc và tham số mới theo ba lớp (epoch 1, batch 1) {#bang-cx-h0 cot=1.8,5.6,5.6,5.6}
| Hàng | Đạo hàm | Vận tốc | Tham số |
|---|---|---|---|
| W₁ | 0,0098; 0,1287; −0,1385 | −0,0049; −0,0643; 0,0693 | −0,0049; −0,0643; 0,0693 |
| W₂ | 0,0114; 0,1490; −0,1604 | −0,0057; −0,0745; 0,0802 | −0,0057; −0,0745; 0,0802 |
| W₃ | 0,2113; −0,0615; −0,1498 | −0,1056; 0,0307; 0,0749 | −0,1056; 0,0307; 0,0749 |
| W₄ | 0,0800; 0,0823; −0,1623 | −0,0400; −0,0412; 0,0812 | −0,0400; −0,0412; 0,0812 |
| b | 0,1515; 0,0606; −0,2121 | −0,0758; −0,0303; 0,1061 | −0,0758; −0,0303; 0,1061 |

#### Epoch 1, batch 2: Lặp lại các bước 2 đến 5

**Bước 2.** Dùng W và b vừa cập nhật. Với D5, bỏ tích bằng 0, sau đó lấy hàm mũ của từng điểm đã trừ cực đại và chia cho tổng:

$$z_{51}=0{,}3326\cdot (-0{,}0049)+0{,}9431\cdot (-0{,}1056)+0{,}4349\cdot (-0{,}0400)+(-0{,}0758)=-0{,}1944$$

$$z_{52}=0{,}3326\cdot (-0{,}0643)+0{,}9431\cdot 0{,}0307+0{,}4349\cdot (-0{,}0412)+(-0{,}0303)=-0{,}0406$$

$$z_{53}=0{,}3326\cdot 0{,}0693+0{,}9431\cdot 0{,}0749+0{,}4349\cdot 0{,}0812+0{,}1061=0{,}2350$$

$$M=0{,}2350,\qquad z-M=[-0{,}4295;\; -0{,}2756;\; 0{,}0000]$$

$$P=\frac{[0{,}6509;\; 0{,}7591;\; 1{,}0000]}{2{,}4099}=[0{,}2701;\; 0{,}3150;\; 0{,}4149]$$

Bảng: Điểm, xác suất và Cross-entropy trước cập nhật (epoch 1, batch 2) {#bang-cx-p1 cot=1,6,5.4,2}
| Mã | $z_i$ | $P_i$ | $\ell_i$ |
|---|---|---|---|
| D5 | −0,1944; −0,0406; 0,2350 | 0,2701; 0,3150; 0,4149 | 1,1553 |
| D2 | −0,1206; −0,1671; 0,2877 | 0,2891; 0,2760; 0,4349 | 1,2409 |
| D1 | −0,1231; −0,1671; 0,2901 | 0,2883; 0,2759; 0,4358 | 1,2438 |

**Bước 3.** Trọng số vẫn tính theo số câu từng lớp trong cả sáu câu train.

$$\ell_{5}=-\ln 0{,}3150=1{,}1553,\quad S_B=1{,}0000+0{,}6667+0{,}6667=2{,}3333$$

$$L_B=\frac{1{,}0000\cdot 1{,}1553+0{,}6667\cdot 1{,}2409+0{,}6667\cdot 1{,}2438}{2{,}3333}=1{,}2050$$

**Bước 4.** Lần này W đã khác 0 nên phải tính cả số hạng Regularization L2.

$$E_{5}=1{,}0000([0{,}2701;\; 0{,}3150;\; 0{,}4149]-[0;\; 1;\; 0])=[0{,}2701;\; -0{,}6850;\; 0{,}4149]$$

Bảng: Sai số có trọng số (epoch 1, batch 2), tổng trọng số 2,3333, mất mát 1,2050 {#bang-cx-e1}
| Mã | $s_i$ | Tich_cuc | Tieu_cuc | Trung_lap |
|---|---:|---:|---:|---:|
| D5 | 1,0000 | 0,2701 | −0,6850 | 0,4149 |
| D2 | 0,6667 | −0,4739 | 0,1840 | 0,2899 |
| D1 | 0,6667 | −0,4745 | 0,1839 | 0,2905 |

Ví dụ với hệ số của “clean” và bias ở lớp tích cực:

$$R_{11}=\frac{0{,}3326\cdot 0{,}2701+0{,}6536\cdot (-0{,}4739)+0{,}4544\cdot (-0{,}4745)}{2{,}3333}=-0{,}186649$$

$$dW_{11}=R_{11}+0{,}000020\cdot (-0{,}0049)=-0{,}186649$$

$$db_1=\frac{0{,}2701+(-0{,}4739)+(-0{,}4745)}{2{,}3333}=-0{,}2907$$

**Bước 5.** Giữ vận tốc từ batch 1 khi cập nhật batch 2.

$$v'_{W_{11}}=0{,}9\cdot (-0{,}0049)-0{,}5\cdot (-0{,}186649)=0{,}0889$$

$$W'_{11}=-0{,}0049+0{,}0889=0{,}0840$$

$$v'_{b_1}=0{,}9\cdot (-0{,}0758)-0{,}5\cdot (-0{,}290705)=0{,}0772$$

$$b'_1=-0{,}0758+0{,}0772=0{,}0014$$

Bảng: Đạo hàm, vận tốc và tham số mới theo ba lớp (epoch 1, batch 2) {#bang-cx-h1 cot=1.8,5.6,5.6,5.6}
| Hàng | Đạo hàm | Vận tốc | Tham số |
|---|---|---|---|
| W₁ | −0,1866; −0,0103; 0,1969 | 0,0889; −0,0528; −0,0361 | 0,0840; −0,1171; 0,0331 |
| W₂ | −0,3349; 0,1299; 0,2050 | 0,1623; −0,1320; −0,0303 | 0,1566; −0,2065; 0,0499 |
| W₃ | 0,1092; −0,2769; 0,1677 | −0,1496; 0,1661; −0,0164 | −0,2553; 0,1968; 0,0585 |
| W₄ | −0,3423; 0,0246; 0,3177 | 0,1351; −0,0494; −0,0858 | 0,0951; −0,0905; −0,0046 |
| b | −0,2907; −0,1359; 0,4266 | 0,0772; 0,0407; −0,1178 | 0,0014; 0,0104; −0,0118 |

#### Bước 6: Tính mất mát và kiểm tra mức cải thiện sau mỗi epoch

Sau cả hai lần cập nhật, dùng cùng một bộ W, b mới để tính lại xác suất cho sáu câu. Không lấy trung bình hai mất mát batch vì chúng được tính với hai bộ tham số khác nhau.

$$L=\frac{\sum_i s_i\ell_i}{\sum_i s_i},\qquad J=L+\frac{\alpha}{2}\sum_{j,k}W_{jk}^2$$

Bảng: Tính lại trên cả tập train sau epoch 1 {#bang-cx-ep0 cot=1,6,2,2}
| Mã | $P_i$ | $\ell_i$ | $s_i\ell_i$ |
|---|---|---|---|
| D1 | 0,4260; 0,2358; 0,3381 | 0,8532 | 0,5688 |
| D2 | 0,4223; 0,2388; 0,3389 | 0,8620 | 0,5746 |
| D3 | 0,4082; 0,2500; 0,3419 | 0,8961 | 0,5974 |
| D4 | 0,2632; 0,3928; 0,3440 | 0,9345 | 0,9345 |
| D5 | 0,2791; 0,3722; 0,3487 | 0,9883 | 0,9883 |
| D6 | 0,3395; 0,3042; 0,3562 | 1,0321 | 2,0643 |

$$L=\frac{0{,}5688+0{,}5746+0{,}5974+0{,}9345+0{,}9883+2{,}0643}{6}=0{,}954649$$

$$J=0{,}954649+\frac{0{,}000020}{2}\cdot 0{,}2161=0{,}954652$$

Vì `early_stopping = False`, mã nguồn theo dõi J trên train. Chỉ công nhận cải thiện nếu $J < J_{\text{tốt nhất cũ}}-\text{tol}$. Ban đầu giá trị tốt nhất là dương vô cùng nên nhận J của epoch 1. Khi cải thiện, đặt bộ đếm về 0; ngược lại tăng một. Sau 5 epoch liên tiếp không cải thiện, nếu $\eta/5>10^{-6}$ thì chia $\eta$ cho 5, đặt bộ đếm về 0 và chạy tiếp. Nếu không, dừng.

#### Kết quả trung gian

**Epoch 2.** Tiếp tục dùng bộ sinh số ngẫu nhiên đã khởi tạo. Thứ tự chỉ số từ 0 là 2; 4; 0; 1; 3; 5. Giữ cả tham số và vận tốc cuối epoch 1.

Bảng: Điểm, xác suất và Cross-entropy trước cập nhật (epoch 2, batch 1) {#bang-cx-p2 cot=1,6,5.4,2}
| Mã | $z_i$ | $P_i$ | $\ell_i$ |
|---|---|---|---|
| D3 | 0,2226; −0,2679; 0,0453 | 0,4082; 0,2500; 0,3419 | 0,8961 |
| D5 | −0,1700; 0,1177; 0,0524 | 0,2791; 0,3722; 0,3487 | 0,9883 |
| D1 | 0,2742; −0,3173; 0,0431 | 0,4260; 0,2358; 0,3381 | 0,8532 |

Bảng: Sai số có trọng số (epoch 2, batch 1), tổng trọng số 2,3333, mất mát 0,9234 {#bang-cx-e2}
| Mã | $s_i$ | Tich_cuc | Tieu_cuc | Trung_lap |
|---|---:|---:|---:|---:|
| D3 | 0,6667 | −0,3946 | 0,1666 | 0,2279 |
| D5 | 1,0000 | 0,2791 | −0,6278 | 0,3487 |
| D1 | 0,6667 | −0,3826 | 0,1572 | 0,2254 |

Bảng: Đạo hàm, vận tốc và tham số mới theo ba lớp (epoch 2, batch 1) {#bang-cx-h2 cot=1.8,5.6,5.6,5.6}
| Hàng | Đạo hàm | Vận tốc | Tham số |
|---|---|---|---|
| W₁ | −0,1452; −0,0122; 0,1574 | 0,1526; −0,0414; −0,1112 | 0,2366; −0,1585; −0,0781 |
| W₂ | −0,2741; 0,1141; 0,1600 | 0,2831; −0,1758; −0,1073 | 0,4397; −0,3823; −0,0574 |
| W₃ | 0,1128; −0,2537; 0,1409 | −0,1911; 0,2764; −0,0853 | −0,4464; 0,4732; −0,0268 |
| W₄ | −0,1968; −0,0138; 0,2106 | 0,2200; −0,0375; −0,1825 | 0,3151; −0,1280; −0,1871 |
| b | −0,2135; −0,1303; 0,3437 | 0,1762; 0,1017; −0,2779 | 0,1776; 0,1121; −0,2897 |

Bảng: Điểm, xác suất và Cross-entropy trước cập nhật (epoch 2, batch 2) {#bang-cx-p3 cot=1,6,5.4,2}
| Mã | $z_i$ | $P_i$ | $\ell_i$ |
|---|---|---|---|
| D2 | 0,9587; −0,4002; −0,5585 | 0,6774; 0,1741; 0,1486 | 0,3895 |
| D4 | −0,1660; 0,5435; −0,3775 | 0,2603; 0,5291; 0,2106 | 0,6366 |
| D6 | 0,4402; 0,0525; −0,4927 | 0,4826; 0,3275; 0,1899 | 1,6614 |

Bảng: Sai số có trọng số (epoch 2, batch 2), tổng trọng số 3,6667, mất mát 1,1506 {#bang-cx-e3}
| Mã | $s_i$ | Tich_cuc | Tieu_cuc | Trung_lap |
|---|---:|---:|---:|---:|
| D2 | 0,6667 | −0,2151 | 0,1160 | 0,0990 |
| D4 | 1,0000 | 0,2603 | −0,4709 | 0,2106 |
| D6 | 2,0000 | 0,9652 | 0,6550 | −1,6203 |

Bảng: Đạo hàm, vận tốc và tham số mới theo ba lớp (epoch 2, batch 2) {#bang-cx-h3 cot=1.8,5.6,5.6,5.6}
| Hàng | Đạo hàm | Vận tốc | Tham số |
|---|---|---|---|
| W₁ | 0,0906; 0,1082; −0,1988 | 0,0921; −0,0914; −0,0007 | 0,3286; −0,2499; −0,0788 |
| W₂ | 0,1049; 0,1253; −0,2302 | 0,2023; −0,2209; 0,0186 | 0,6420; −0,6032; −0,0388 |
| W₃ | 0,2452; −0,0102; −0,2351 | −0,2946; 0,2538; 0,0408 | −0,7410; 0,7270; 0,0140 |
| W₄ | 0,1295; 0,0969; −0,2263 | 0,1333; −0,0822; −0,0511 | 0,4484; −0,2102; −0,2382 |
| b | 0,2756; 0,0819; −0,3574 | 0,0208; 0,0506; −0,0714 | 0,1984; 0,1628; −0,3611 |

Bảng: Tính lại trên cả tập train sau epoch 2 {#bang-cx-ep1 cot=1,6,2,2}
| Mã | $P_i$ | $\ell_i$ | $s_i\ell_i$ |
|---|---|---|---|
| D1 | 0,7956; 0,1008; 0,1037 | 0,2287 | 0,1525 |
| D2 | 0,7828; 0,1092; 0,1080 | 0,2448 | 0,1632 |
| D3 | 0,7297; 0,1351; 0,1352 | 0,3151 | 0,2101 |
| D4 | 0,1869; 0,6315; 0,1816 | 0,4597 | 0,4597 |
| D5 | 0,2415; 0,5763; 0,1822 | 0,5511 | 0,5511 |
| D6 | 0,5055; 0,3203; 0,1742 | 1,7476 | 3,4951 |

$$L=\frac{0{,}1525+0{,}1632+0{,}2101+0{,}4597+0{,}5511+3{,}4951}{6}=0{,}838619$$

$$J=0{,}838619+\frac{0{,}000020}{2}\cdot 2{,}3340=0{,}838643$$

$$J_2=0{,}838643<0{,}954652-0{,}0001=0{,}954552$$

Epoch 2 cải thiện nên thay giá trị tốt nhất bằng $J_2$. Các epoch tiếp theo lặp lại bước 2 đến 6. Bảng ghi learning rate dùng trong epoch; mức giảm có hiệu lực từ epoch kế tiếp.

Bảng: Các mốc thay đổi learning rate và kết thúc huấn luyện {#bang-cx-ls cot=1.6,2.8,2.4,2.4,2.4,2.5}
| Epoch | $\eta$ | Mất mát L | Mục tiêu J | Ngưỡng cũ | Sau epoch |
|---|---|---|---|---|---|
| 1 | 0,50000000 | 0,954649 | 0,954652 | ∞ | Cải thiện |
| 2 | 0,50000000 | 0,838619 | 0,838643 | 0,954552 | Cải thiện |
| 200 | 0,50000000 | 0,006798 | 0,010433 | 0,010374 | Chờ |
| 208 | 0,50000000 | 0,006615 | 0,010291 | 0,010273 | Giảm η |
| 216 | 0,10000000 | 0,006543 | 0,010242 | 0,010167 | Giảm η |
| 221 | 0,02000000 | 0,006521 | 0,010225 | 0,010167 | Giảm η |
| 226 | 0,00400000 | 0,006511 | 0,010217 | 0,010167 | Giảm η |
| 231 | 0,00080000 | 0,006508 | 0,010214 | 0,010167 | Giảm η |
| 236 | 0,00016000 | 0,006506 | 0,010213 | 0,010167 | Giảm η |
| 241 | 0,00003200 | 0,006506 | 0,010213 | 0,010167 | Giảm η |
| 246 | 0,00000640 | 0,006505 | 0,010213 | 0,010167 | Giảm η |
| 251 | 0,00000128 | 0,006505 | 0,010213 | 0,010167 | Dừng |

Cuối epoch 251, nếu chia tiếp thì learning rate bằng 0,000000256, không lớn hơn $10^{-6}$. Mô hình dừng và dùng W, b của epoch cuối vì không bật `early_stopping`.

Bảng: Trọng số W và bias b khi dừng {#bang-cx-w}
| Đặc trưng | Tich_cuc | Tieu_cuc | Trung_lap |
|---|---:|---:|---:|
| clean | 2,5296 | −3,6039 | 1,0742 |
| great | 5,1568 | −9,2290 | 4,0723 |
| not | −11,4496 | 7,8632 | 3,5864 |
| `ty_le_khen` | 2,7705 | −2,8916 | 0,1211 |
| Bias | −0,0223 | 1,8472 | −1,8249 |

#### Giải thích cách mô hình tạo ra kết quả đầu ra

Khi giữ các cột khác cố định, tăng “clean”, “great” hoặc `ty_le_khen` làm tăng điểm tích cực và giảm điểm tiêu cực. Với “not”, tác động ngược lại. Cả bốn hệ số của lớp trung lập đều dương, nhưng lớp này chỉ thắng nếu điểm của nó cao nhất.

Chọn dòng 10537 của tập validation vì câu ngắn và chứa hai từ đã học: “rooms very clean. service was great. wish they had movies to order on cable.” Dùng lại từ vựng, idf và phân vị của train. Các từ ngoài từ vựng không góp vào TF-IDF.

$$tf=[1;\; 1;\; 0],\qquad u=[1\cdot 1{,}1542;1\cdot 1{,}3365;0]$$

$$x_{1:3}=\frac{[1{,}1542;\; 1{,}3365;\; 0{,}0000]}{1{,}7658}=[0{,}6536;\; 0{,}7568;\; 0{,}0000]$$

$$x_4=\frac{2/14}{0{,}3066}=0{,}4659,\qquad x=[0{,}6536;\; 0{,}7568;\; 0{,}0000;\; 0{,}4659]$$

Tính điểm $z=xW+b$ theo thứ tự ba lớp:

$$z_{1}=0{,}6536\cdot 2{,}5296+0{,}7568\cdot 5{,}1568+0{,}4659\cdot 2{,}7705+(-0{,}0223)=6{,}8249$$

$$z_{2}=0{,}6536\cdot (-3{,}6039)+0{,}7568\cdot (-9{,}2290)+0{,}4659\cdot (-2{,}8916)+1{,}8472=-8{,}8406$$

$$z_{3}=0{,}6536\cdot 1{,}0742+0{,}7568\cdot 4{,}0723+0{,}4659\cdot 0{,}1211+(-1{,}8249)=2{,}0157$$

$$M=6{,}8249,\qquad z-M=[0{,}0000;\; -15{,}6655;\; -4{,}8092]$$

$$P=\frac{[1{,}0000;\; 0{,}0000;\; 0{,}0082]}{1{,}0082}=[0{,}9919;\; 0{,}0000;\; 0{,}0081]$$

$$\hat{k}=\arg\max_k P_k=1$$

Xác suất lớp tiêu cực rất nhỏ (1,5597 × 10⁻⁷) nên hiển thị là 0. Lớp `Tich_cuc` có xác suất cao nhất (0,9919). Nhãn thật là `Tich_cuc`, nên mô hình nhỏ dự đoán đúng câu này.

Nhóm đã đối chiếu với `TextFeatures` và `SoftmaxRegressionGD` trong mã nguồn. Đặc trưng, learning rate, mất mát và hàm mục tiêu từng epoch, số epoch, W, b và xác suất dự đoán đều khớp khi chạy một epoch, hai epoch và khi chạy đến lúc dừng.
