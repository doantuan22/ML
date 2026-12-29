### Dự báo số phòng có khách với Ridge Regression

#### Mô tả dữ liệu đầu vào

Trước đêm lưu trú 7 ngày, khách sạn cần dự báo số phòng sẽ có khách trong đêm đó ($y$, cột `occupied_rooms`). Nhóm rút ngẫu nhiên 6 dòng không hoàn lại từ tập train của bảng `nightly` đã tiền xử lý (`random_state = 42`), rồi sắp theo chỉ số dòng. Hạt giống này cho mẫu có cả hai khách sạn, có đêm trong và ngoài tháng 8. Cột `otb_7` đếm số phòng đang được giữ cho đêm đó tại thời điểm dự báo.

Bảng: Các đêm train theo chỉ số gốc {#bang-ct-r-du-lieu cot=1,2,4,4,2.5,1.5}
| $i$ | Dòng | Khách sạn | Đêm | `otb_7` | $y$ |
|---:|---:|---|---|---:|---:|
| 0 | 227 | City Hotel | 16/11/2015 | 32 | 42 |
| 1 | 296 | Resort Hotel | 20/12/2015 | 39 | 48 |
| 2 | 336 | Resort Hotel | 09/01/2016 | 42 | 65 |
| 3 | 537 | City Hotel | 19/04/2016 | 169 | 183 |
| 4 | 697 | City Hotel | 08/07/2016 | 218 | 219 |
| 5 | 793 | City Hotel | 25/08/2016 | 219 | 223 |

Trong 33 đặc trưng của mô hình đã chốt, nhóm giữ hai cột số có hệ số lớn nhất về trị tuyệt đối (`otb_7`: 12,1819; `log_otb`: 12,6594) và cột One-hot có hệ số lớn nhất về trị tuyệt đối (`month_August`: 5,0655). Nhóm học lại các hệ số trên mẫu nhỏ.

Bảng: Tham số của mô hình đã chốt và của bản chạy tay {#bang-ct-r-tham-so cot=4.5,3,2.5,6}
| Tham số | Mô hình đã chốt | Chạy tay | Ghi chú |
|---|---|---|---|
| `learning_rate` | 0,01 | 0,01 | Giữ cố định qua các epoch |
| `momentum` | 0,5 | 0,5 | Giữ một phần bước trước |
| `alpha` | 0,05 | 0,05 | Độ mạnh Regularization L2 |
| `batch_size` | 128 | 3 | Chia thành hai nhóm |
| `epochs` | 1.000 | 1.000 | Số epoch tối đa |
| `random_state` | 42 | 42 | Xáo trộn mỗi epoch |
| `tol` | 0,000001 | 0,000001 | Ngưỡng cải thiện |
| `n_iter_no_change` | 5 | 5 | Số epoch chờ |
| `early_stopping` | False | False | Không tách tập giữ lại |

Các phép tính dùng số chưa làm tròn. Kết quả hiển thị 4 chữ số thập phân, hoặc 6 khi cần phân biệt các số gần nhau. Nếu tính lại từ số đã làm tròn, chữ số cuối có thể lệch 1 đơn vị.

#### Tiền xử lý

Đặt $a$ là `otb_7`. Cột `log_otb` dùng logarit tự nhiên để thu hẹp khoảng cách giữa các giá trị lớn. Cộng 1 để tính được cả khi chưa có phòng nào được giữ. One-hot Encoding cho $x_3=1$ nếu đêm thuộc tháng 8, bằng 0 nếu khác. Với dòng đầu:

$$L=\ln(1+a)=\ln(1+32)=3{,}4965,\qquad x_3=0$$

StandardScaler tính riêng cho từng cột số $u$ trên $m=6$ đêm train. Hai cột sau chuẩn hóa là $x_1=z(a)$ và $x_2=z(L)$. Cột One-hot giữ nguyên.

$$\mu_u=\frac{\sum_i u_i}{m},\quad \sigma_u=\sqrt{\frac{\sum_i(u_i-\mu_u)^2}{m}},\quad z(u_i)=\frac{u_i-\mu_u}{\sigma_u}$$

$$\mu_a=\frac{32+39+42+169+218+219}{6}=119{,}8333$$

$$\sigma_a=\sqrt{\frac{42194{,}8333}{6}}=83{,}8598,\quad x_1=\frac{32{,}0000-119{,}8333}{83{,}8598}=-1{,}0474$$

$$\mu_L=\frac{3{,}4965+3{,}6889+3{,}7612+5{,}1358+5{,}3891+5{,}3936}{6}=4{,}4775$$

$$\sigma_L=\sqrt{\frac{4{,}2010}{6}}=0{,}8368,\quad x_2=\frac{3{,}4965-4{,}4775}{0{,}8368}=-1{,}1724$$

Ridge chuẩn hóa cả nhãn để learning rate không phụ thuộc vào đơn vị phòng. Với trung bình và độ lệch chuẩn cũng tính trên sáu đêm, nhãn đầu tiên trở thành:

$$\bar y=\frac{42+48+65+183+219+223}{6}=130,\quad \sigma_y=\sqrt{\frac{38072{,}0000}{6}}=79{,}6576$$

$$y'_0=\frac{y_0-\bar y}{\sigma_y}=\frac{42-130{,}0000}{79{,}6576}=-1{,}1047$$

Bảng: Đầu vào sau biến đổi và nhãn chuẩn hóa {#bang-ct-r-x}
| $i$ | $L$ | $x_1$ | $x_2$ | $x_3$ | $y'$ |
|---:|---:|---:|---:|---:|---:|
| 0 | 3,4965 | −1,0474 | −1,1724 | 0 | −1,1047 |
| 1 | 3,6889 | −0,9639 | −0,9425 | 0 | −1,0294 |
| 2 | 3,7612 | −0,9281 | −0,8561 | 0 | −0,8160 |
| 3 | 5,1358 | 0,5863 | 0,7867 | 0 | 0,6653 |
| 4 | 5,3891 | 1,1706 | 1,0894 | 0 | 1,1173 |
| 5 | 5,3936 | 1,1825 | 1,0948 | 1 | 1,1675 |

#### Bước 1: Khởi tạo tham số

Ba đặc trưng cần ba trọng số. Hệ số chặn $b$ (`fit_intercept = True`) và các vận tốc của Momentum bắt đầu từ 0. Vì vậy dự báo ban đầu trên thang phòng chính là trung bình của sáu nhãn.

$$w=v_w=[0;\; 0;\; 0],\quad b=v_b=0,\quad \eta=0{,}01,\quad \alpha=0{,}05$$

Mã nguồn mở rộng Gradient Descent bằng cách xáo trộn mỗi epoch, dùng Mini-batch Gradient Descent và Momentum. Khởi tạo `np.random.default_rng(42)` một lần, rồi gọi `permutation(6)` ở đầu mỗi epoch. Epoch 1 cho thứ tự $[3;\; 2;\; 5;\; 4;\; 1;\; 0]$. Chạy bước 2 đến 5 trên 3 dòng đầu, rồi dùng ngay tham số mới cho 3 dòng sau.

#### Bước 2: Tính giá trị dự đoán

Mỗi hàng của $X_B$ là một đêm trong nhóm $B$. Nhân từng đặc trưng với trọng số tương ứng, cộng lại rồi cộng hệ số chặn. Ký hiệu $p$ là dự báo trên thang chuẩn hóa.

$$p=X_Bw+b,\qquad p_i=x_{i1}w_1+x_{i2}w_2+x_{i3}w_3+b$$

$$B_1=[3;\; 2;\; 5],\qquad y'_B=[0{,}6653;\; -0{,}8160;\; 1{,}1675]$$

$$p=\left[\begin{matrix}0{,}5863 & 0{,}7867 & 0{,}0000 \\ -0{,}9281 & -0{,}8561 & 0{,}0000 \\ 1{,}1825 & 1{,}0948 & 1{,}0000\end{matrix}\right]\left[\begin{matrix}0{,}0000 \\ 0{,}0000 \\ 0{,}0000\end{matrix}\right]+0{,}0000=\left[\begin{matrix}0{,}0000 \\ 0{,}0000 \\ 0{,}0000\end{matrix}\right]$$

#### Bước 3: Tính sai số, MSE và hàm mục tiêu

Sai số dương nghĩa là dự báo cao hơn thực tế. Với $q$ đêm trong nhóm, MSE lấy trung bình bình phương sai số để các sai số trái dấu không triệt tiêu nhau. Ridge cộng thêm Regularization L2 để hạn chế trọng số lớn.

$$e=p-y'_B,\quad MSE=\frac{1}{q}\sum_{i\in B}e_i^2,\quad J=\frac{1}{2}MSE+\frac{\alpha}{2}\sum_{j=1}^3 w_j^2$$

Với $\lambda=\alpha$, $J$ bằng một nửa Loss trong tài liệu buổi 6. Nhân cả hàm với 1/2 giữ nguyên điểm cực tiểu và triệt tiêu hệ số 2 khi lấy đạo hàm. Ở đây $\eta$ là learning rate, còn $\alpha$ là độ mạnh Regularization.

$$e=[0{,}0000;\; 0{,}0000;\; 0{,}0000]-[0{,}6653;\; -0{,}8160;\; 1{,}1675]$$

$$e=[-0{,}6653;\; 0{,}8160;\; -1{,}1675]$$

$$MSE=\frac{(-0{,}6653)^2+0{,}8160^2+(-1{,}1675)^2}{3}=0{,}8239$$

$$J=\frac{0{,}8239}{2}+\frac{0{,}05}{2}(0{,}0000^2+0{,}0000^2+0{,}0000^2)=0{,}411930$$

#### Bước 4: Tính đạo hàm

Mỗi $dw_j$ lấy trung bình tích của đặc trưng thứ $j$ với sai số, rồi cộng đạo hàm $\alpha w_j$ của phần L2. Hệ số chặn tác động như nhau lên mọi đêm và không chịu Regularization nên $db$ chỉ là sai số trung bình.

$$g=\frac{X_B^Te}{q},\quad dw=g+\alpha w,\qquad db=\frac{\sum_{i\in B}e_i}{q}$$

$$g_1=\frac{0{,}5863\cdot (-0{,}6653)+(-0{,}9281)\cdot 0{,}8160+1{,}1825\cdot (-1{,}1675)}{3}$$

$$dw_1=-0{,}842680+0{,}05\cdot 0=-0{,}8427$$

$$g_2=\frac{0{,}7867\cdot (-0{,}6653)+(-0{,}8561)\cdot 0{,}8160+1{,}0948\cdot (-1{,}1675)}{3}$$

$$dw_2=-0{,}833399+0{,}05\cdot 0=-0{,}8334$$

$$g_3=\frac{0\cdot (-0{,}6653)+0\cdot 0{,}8160+1\cdot (-1{,}1675)}{3}$$

$$dw_3=-0{,}389166+0{,}05\cdot 0=-0{,}3892$$

$$db=\frac{(-0{,}6653)+0{,}8160+(-1{,}1675)}{3}=-0{,}3390$$

#### Bước 5: Cập nhật tham số với Momentum

Momentum giữ lại phần $\mu=0{,}5$ của vận tốc cũ rồi trừ gradient nhân với learning rate. Khi $\mu=0$, ta thu được đúng bước cập nhật trong tài liệu buổi 4.

$$v'_w=\mu v_w-\eta\,dw,\quad w'=w+v'_w,\qquad v'_b=\mu v_b-\eta\,db,\quad b'=b+v'_b$$

$$v'_w=0{,}5\cdot [0{,}0000;\; 0{,}0000;\; 0{,}0000]-0{,}01\cdot [-0{,}8427;\; -0{,}8334;\; -0{,}3892]$$

$$v'_w=[0{,}008427;\; 0{,}008334;\; 0{,}003892]$$

$$v'_b=0{,}5\cdot 0{,}0000-0{,}01\cdot (-0{,}3390)=0{,}003390$$

$$w'=[0{,}0000;\; 0{,}0000;\; 0{,}0000]+[0{,}0084;\; 0{,}0083;\; 0{,}0039]$$

$$w'=[0{,}0084;\; 0{,}0083;\; 0{,}0039]$$

$$b'=0{,}000000+0{,}003390=0{,}003390$$

#### Lặp bước 2 đến 5 cho nhóm thứ hai

**Bước 2.** Trọng số đã khác 0 nên các đêm có thể nhận dự báo khác nhau.

$$B_2=[4;\; 1;\; 0],\qquad y'_B=[1{,}1173;\; -1{,}0294;\; -1{,}1047]$$

$$p=\left[\begin{matrix}1{,}1706 & 1{,}0894 & 0{,}0000 \\ -0{,}9639 & -0{,}9425 & 0{,}0000 \\ -1{,}0474 & -1{,}1724 & 0{,}0000\end{matrix}\right]\left[\begin{matrix}0{,}0084 \\ 0{,}0083 \\ 0{,}0039\end{matrix}\right]+0{,}0034=\left[\begin{matrix}0{,}0223 \\ -0{,}0126 \\ -0{,}0152\end{matrix}\right]$$

**Bước 3.** Lần này phần L2 cũng khác 0.

$$e=[0{,}0223;\; -0{,}0126;\; -0{,}0152]-[1{,}1173;\; -1{,}0294;\; -1{,}1047]$$

$$e=[-1{,}0949;\; 1{,}0168;\; 1{,}0895]$$

$$MSE=\frac{(-1{,}0949)^2+1{,}0168^2+1{,}0895^2}{3}=1{,}1400$$

$$J=\frac{1{,}1400}{2}+\frac{0{,}05}{2}(0{,}0084^2+0{,}0083^2+0{,}0039^2)=0{,}569985$$

**Bước 4.** Dùng trọng số cuối nhóm thứ nhất trong số hạng $\alpha w$.

$$g_1=\frac{1{,}1706\cdot (-1{,}0949)+(-0{,}9639)\cdot 1{,}0168+(-1{,}0474)\cdot 1{,}0895}{3}$$

$$dw_1=-1{,}134339+0{,}05\cdot 0{,}008427=-1{,}1339$$

$$g_2=\frac{1{,}0894\cdot (-1{,}0949)+(-0{,}9425)\cdot 1{,}0168+(-1{,}1724)\cdot 1{,}0895}{3}$$

$$dw_2=-1{,}142840+0{,}05\cdot 0{,}008334=-1{,}1424$$

$$g_3=\frac{0\cdot (-1{,}0949)+0\cdot 1{,}0168+0\cdot 1{,}0895}{3}$$

$$dw_3=0{,}000000+0{,}05\cdot 0{,}003892=0{,}0002$$

$$db=\frac{(-1{,}0949)+1{,}0168+1{,}0895}{3}=0{,}3371$$

**Bước 5.** Vận tốc từ nhóm thứ nhất tiếp tục góp vào lần cập nhật này.

$$v'_w=0{,}5\cdot [0{,}0084;\; 0{,}0083;\; 0{,}0039]-0{,}01\cdot [-1{,}1339;\; -1{,}1424;\; 0{,}0002]$$

$$v'_w=[0{,}015553;\; 0{,}015591;\; 0{,}001944]$$

$$v'_b=0{,}5\cdot 0{,}0034-0{,}01\cdot 0{,}3371=-0{,}001677$$

$$w'=[0{,}0084;\; 0{,}0083;\; 0{,}0039]+[0{,}0156;\; 0{,}0156;\; 0{,}0019]$$

$$w'=[0{,}0240;\; 0{,}0239;\; 0{,}0058]$$

$$b'=0{,}003390+(-0{,}001677)=0{,}001713$$

#### Bước 6: Tính loss sau mỗi epoch và xét điều kiện dừng

Sau cả hai lần cập nhật, nhóm dự báo lại toàn bộ mẫu bằng cùng một bộ hệ số. Không lấy trung bình hai MSE của hai nhóm vì chúng dùng hai bộ hệ số khác nhau.

$$p_0=(-1{,}0474)\cdot 0{,}0240+(-1{,}1724)\cdot 0{,}0239+0\cdot 0{,}0058+0{,}0017=-0{,}0515$$

Bảng: Sai số cuối epoch 1 theo thứ tự ban đầu {#bang-ct-r-e}
| $i$ | $p_i$ | $y'_i$ | $e_i$ | $e_i^2$ |
|---:|---:|---:|---:|---:|
| 0 | −0,0515 | −1,1047 | 1,0533 | 1,1094 |
| 1 | −0,0440 | −1,0294 | 0,9855 | 0,9711 |
| 2 | −0,0410 | −0,8160 | 0,7750 | 0,6006 |
| 3 | 0,0346 | 0,6653 | −0,6308 | 0,3978 |
| 4 | 0,0558 | 1,1173 | −1,0614 | 1,1266 |
| 5 | 0,0621 | 1,1675 | −1,1054 | 1,2219 |

$$MSE_1=\frac{1{,}1094+0{,}9711+0{,}6006+0{,}3978+1{,}1266+1{,}2219}{6}=0{,}9046$$

$$J_1=\frac{0{,}9046}{2}+\frac{0{,}05}{2}(0{,}0240^2+0{,}0239^2+0{,}0058^2)=0{,}452320$$

Mã nguồn ghi MSE vào `loss_train`, nhưng khi `early_stopping = False` lại so sánh $J$ với giá trị tốt nhất đã ghi nhận. Nếu bất đẳng thức sau đúng, thay giá trị tốt nhất bằng $J_t$ và đặt bộ đếm về 0. Nếu sai, tăng bộ đếm lên 1. Dừng khi bộ đếm đạt 5 hoặc hết số epoch cho phép.

$$J_t<J_{\min}-\mathrm{tol},\qquad 0{,}452320<+\infty-0{,}000001$$

Epoch 1 thỏa điều kiện cải thiện nên giá trị tốt nhất là 0,452320 và bộ đếm bằng 0.

#### Kết quả trung gian

Epoch 2 xáo trộn thành $[2;\; 4;\; 0;\; 1;\; 3;\; 5]$. Hai nhóm tiếp tục dùng trọng số và vận tốc từ lần cập nhật liền trước. Các bộ ba dự báo và sai số theo thứ tự dòng trong nhóm; các bộ ba liên quan đến trọng số theo thứ tự đặc trưng.

Bảng: Hai lần cập nhật trong epoch 2 {#bang-ct-r-hai cot=3,6.5,6.5}
| Đại lượng | Nhóm 1 | Nhóm 2 |
|---|---|---|
| Chỉ số dòng $i$ | 2; 4; 0 | 1; 3; 5 |
| $y'_B$ | −0,8160; 1,1173; −1,1047 | −1,0294; 0,6653; 1,1675 |
| $p$ | −0,0410; 0,0558; −0,0515 | −0,0816; 0,0559; 0,1006 |
| $e$ | 0,7750; −1,0614; 1,0533 | 0,9478; −0,6095; −1,0669 |
| MSE | 0,9455 | 0,8027 |
| $J$ | 0,472798 | 0,401427 |
| $dw$ | −1,0205; −1,0170; 0,0003 | −0,8421; −0,8449; −0,3553 |
| $db$ | 0,2556 | −0,2429 |
| $v'_w$ | 0,0180; 0,0180; 0,0010 | 0,0174; 0,0174; 0,0040 |
| $v'_b$ | −0,003394 | 0,000731 |
| $w'$ | 0,0420; 0,0419; 0,0068 | 0,0594; 0,0593; 0,0108 |
| $b'$ | −0,001681 | −0,000950 |

$$MSE_2=\frac{4{,}6415}{6}=0{,}7736,\quad J_2=0{,}386967<0{,}452320-0{,}000001$$

Bảng: Các mốc cuối epoch trên sáu đêm train {#bang-ct-r-lich cot=1.5,2.3,2.8,2,2,2,2,1.5}
| Epoch | MSE | $J$ | $w_1$ | $w_2$ | $w_3$ | $b$ | Đếm |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0,904581 | 0,45232000 | 0,0240 | 0,0239 | 0,0058 | 0,0017 | 0 |
| 2 | 0,773575 | 0,38696674 | 0,0594 | 0,0593 | 0,0108 | −0,0009 | 0 |
| 5 | 0,461792 | 0,23216382 | 0,1578 | 0,1576 | 0,0309 | 0,0010 | 0 |
| 10 | 0,198227 | 0,10292063 | 0,2735 | 0,2732 | 0,0533 | −0,0010 | 0 |
| 20 | 0,040351 | 0,02812358 | 0,3951 | 0,3952 | 0,0748 | −0,0054 | 0 |
| 50 | 0,003451 | 0,01313568 | 0,4735 | 0,4745 | 0,0844 | −0,0110 | 0 |
| 100 | 0,002673 | 0,01303415 | 0,4793 | 0,4817 | 0,0788 | −0,0131 | 2 |
| 124 | 0,002633 | 0,01302785 | 0,4795 | 0,4824 | 0,0765 | −0,0131 | 0 |
| 125 | 0,002634 | 0,01302769 | 0,4795 | 0,4824 | 0,0764 | −0,0132 | 1 |
| 126 | 0,002632 | 0,01302748 | 0,4795 | 0,4824 | 0,0763 | −0,0132 | 2 |
| 127 | 0,002644 | 0,01302726 | 0,4793 | 0,4823 | 0,0762 | −0,0131 | 3 |
| 128 | 0,002644 | 0,01302699 | 0,4793 | 0,4823 | 0,0761 | −0,0129 | 4 |
| 129 | 0,002634 | 0,01302685 | 0,4794 | 0,4825 | 0,0760 | −0,0132 | 5 |

Ở epoch 129, $J$ bằng 0,0130268473, không thấp hơn ngưỡng $0{,}0130278462-0{,}000001=0{,}0130268462$. Bộ đếm đạt 5 nên dừng. Vì `early_stopping = False` và quá trình học không phân kỳ, mã nguồn dùng hệ số của epoch cuối.

Để trả dự báo về đơn vị phòng, nhân với độ lệch chuẩn của nhãn rồi cộng trung bình. Các đặc trưng đầu vào vẫn dùng thang đo ở bước tiền xử lý.

$$\hat y=\sigma_y(Xw+b)+\bar y=Xc+d,\quad c=\sigma_y w,\quad d=\sigma_y b+\bar y$$

$$c=79{,}6576\cdot [0{,}479426;\; 0{,}482453;\; 0{,}076020]=[38{,}1900;\; 38{,}4310;\; 6{,}0556]$$

$$d=79{,}6576\cdot (-0{,}013155)+130{,}0000=128{,}9521$$

Mô hình lưu $c$ vào `coef_` và $d$ vào `intercept_`.

#### Giải thích cách mô hình tạo ra kết quả đầu ra

Nhóm chọn dòng đầu tiên trong tập validation mà mô hình đã chốt cho phép nhận thêm ít nhất một đơn: dòng 829, City Hotel, đêm 12/09/2016. Trước đó 7 ngày có 190 phòng đang được giữ. Dùng lại trung bình và độ lệch chuẩn của sáu đêm train:

$$x_1=\frac{190-119{,}8333}{83{,}8598}=0{,}8367,\quad x_2=\frac{\ln(1+190)-4{,}4775}{0{,}8368}=0{,}9259,\quad x_3=0$$

$$\hat y=0{,}8367\cdot 38{,}1900+0{,}9259\cdot 38{,}4310+0\cdot 6{,}0556+128{,}9521$$

$$\hat y=31{,}9541+35{,}5836+0{,}0000+128{,}9521=196{,}4898$$

Thực tế có 204 phòng có khách. Mô hình nhỏ dự báo thiếu 7,5102 phòng.

Để quyết định nhận thêm đơn cho chính đêm này, nhóm dùng dự báo 200,8577 phòng của mô hình đã chốt ở mốc 7 ngày. Biên an toàn được tính từ sai số của mô hình đó nên không áp dụng cho dự báo của mẫu nhỏ. Sức chứa $C$ là phân vị 99% của số phòng có khách trên tập train theo từng khách sạn. Biên $s$ là phân vị 90% của phần thiếu trên các đêm validation mà mô hình dự báo thấp hơn thực tế.

$$F=C-\hat y_{\text{chốt}}=225-200{,}8577=24{,}1423$$

$$N=\max(0,\lfloor F-s\rfloor)=\max(0,\lfloor 24{,}1423-15{,}9604\rfloor)=8$$

Sau khi trừ biên còn 8,1819 phòng. Làm tròn xuống để chỉ nhận trọn phòng, khách sạn có thể nhận thêm 8 đơn một phòng. Nếu phần còn lại âm, số đơn nhận thêm bằng 0.

Ở mốc 14 và 30 ngày, Ridge vẫn chạy sáu bước trên. Với mốc $k$, ba cột số phòng đang được giữ lấy tại các mốc $k$, $k+7$, $k+14$ ngày trước đêm lưu trú. Cột số đơn hủy kỳ vọng lấy tại mốc $k$. Mỗi mô hình dùng các cột tương ứng để tính lại đặc trưng, học hệ số riêng và có biên an toàn riêng.

Bảng: Cấu hình và biên an toàn của ba mô hình đã chốt {#bang-ct-r-moc cot=1,3,4,1.5,1.8,2,2.2}
| $k$ | Mốc `otb` | Cột hủy kỳ vọng | $\alpha$ | $C$ City | $C$ Resort | Biên |
|---:|---|---|---:|---:|---:|---:|
| 7 | 7; 14; 21 | `exp_cancel_7` | 0,05 | 225 | 184 | 15,9604 |
| 14 | 14; 21; 28 | `exp_cancel_14` | 0,05 | 225 | 184 | 19,3626 |
| 30 | 30; 37; 44 | `exp_cancel_30` | 0,30 | 225 | 184 | 33,7642 |

Nhóm đã đối chiếu với mã nguồn. Đặc trưng sau tiền xử lý và số đơn nhận thêm đều khớp. Khi giới hạn ở 1 epoch, 2 epoch và khi chạy đến lúc dừng, MSE và $J$ từng epoch, số epoch, hệ số, hệ số chặn và dự báo validation đều khớp với `RidgeRegressionGD`.
