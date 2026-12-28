## Minh họa hoạt động của mô hình {#muc-minh-hoa}

Nhóm chủ đích chọn ba trường hợp từ tập validation để minh họa những tình huống các mô hình đưa ra kết quả khác nhau hoặc dự đoán sai. Hai trường hợp đầu cùng khách sạn và ngày đến, nhưng đơn đã hủy có còn được tính vào dự báo đêm hay không lại phụ thuộc vào ngày hủy. Trường hợp cuối là một nhận xét vừa khen vừa chê. Ba ví dụ này không đại diện cho chất lượng chung của mô hình. @muc-ket-qua trình bày kết quả trên toàn tập validation.

Sau khi lọc lấy tập validation của từng bảng, nhóm đánh số dòng từ 0. Trong các ví dụ dưới đây, nhóm tính tổng trước khi làm tròn. Khi cộng lại các số hạng đã in, kết quả có thể lệch vài đơn vị ở chữ số thập phân cuối.

Ba ví dụ đi qua cả chín mô hình: trường hợp đơn đặt phòng dùng cây luật rủi ro và hai mô hình Random Forest; trường hợp đêm lưu trú dùng ba mô hình ở các mốc 7, 14 và 30 ngày; trường hợp nhận xét dùng Logistic Regression, Softmax Regression và Lasso Regression.

### Từ một đơn đặt phòng đến số tiền có thể mất

Đơn ở vị trí 885 của bảng đơn đặt phòng có ngày đến dự kiến là 08/09/2016 tại Resort Hotel. Khách đặt trước 50 ngày, ở 3 đêm, giá trung bình mỗi đêm là 219, không đặt cọc (No Deposit). Trước hết, nhóm dùng thông tin lúc đặt để tính dự đoán, sau đó mới đối chiếu với ngày hủy thực tế.

#### Đường đi trong cây luật rủi ro

Ở mỗi nút trong @bang-duong-di-don, nếu giá trị không vượt ngưỡng thì đi sang trái, ngược lại đi sang phải. Hai điều kiện về phân khúc và quốc gia sử dụng cột chỉ báo sau One-hot Encoding. Giá trị 1 có nghĩa là đơn thuộc đúng nhóm ghi ở dòng đó.

Bảng: Bốn phép so sánh từ nút gốc đến lá của Decision Tree {#bang-duong-di-don cot=2,7,3,2}
| Nút | Đặc trưng | So sánh | Tới nút |
|---|---|---|---|
| 0 | Số ngày đặt trước | 50 > 14,5 | 2 |
| 2 | Phân khúc Online TA | 1 > 0,5 | 18 |
| 18 | Số yêu cầu đặc biệt | 1 > 0,5 | 26 |
| 26 | Mã quốc gia PRT | 1 > 0,5 | 30 |

Lá 30 chứa 1.652 đơn không hủy và 1.652 đơn hủy trên tập train. Tỷ lệ hủy là 1.652/3.304 = 50%. Khi hai lớp bằng nhau, Decision Tree chọn lớp đứng trước, tức lớp 0 (không hủy). Nếu chỉ đọc nhãn này, người dùng sẽ bỏ qua việc có tới một nửa số đơn ở lá đã hủy. Bảng hành động dùng tỷ lệ tại lá, xếp lá vào mức Trung bình và đề xuất gửi email hoặc SMS nhắc xác nhận.

#### Từ phiếu của từng cây đến mức rủi ro của đơn

Random Forest dự đoán xác suất hủy dùng Hard Voting. Trong 100 cây, 15 cây chọn không hủy và 85 cây chọn hủy. Như vậy xác suất thô của hai lớp lần lượt là 0,15 và 0,85. Mỗi cây chỉ đóng góp một phiếu, dù hai lớp trong lá của cây đó chênh lệch nhiều hay ít.

Với xác suất thô $r$, đặt $z=\ln(r/(1-r))$ và $u=1/(1+\exp(az+b))$. Mô hình đã học được hai hệ số $a=-0{,}8786622910$ và $b=0{,}6384653208$. Thay $r=0{,}85$ vào hai công thức, nhóm thu được:

$$z=1{,}7346010554, \qquad p=u=0{,}7079944026$$

Ở đây $p$ là xác suất hủy sau Sigmoid Calibration. Xác suất không hủy bằng $1-p=0{,}2920055974$.

Hai ngưỡng của mô hình xác suất hủy là 0,2556669644 và 0,6537590508. Xác suất sau hiệu chỉnh vượt ngưỡng trên nên ứng dụng hiển thị mức Cao. Mức này và đề xuất nhắc xác nhận có nguồn khác nhau: một bên dựa trên xác suất của cả Random Forest, bên kia tra theo lá 30 của cây luật.

#### Phân biệt nhãn thời điểm với xác suất dùng để tính tiền

Nếu khách hủy thì khả năng hủy sát ngày là bao nhiêu? Random Forest thứ hai dùng Soft Voting. Nhóm cộng các xác suất tại lá của 100 cây theo từng lớp rồi chia cho 100. Chẳng hạn, tổng ở cột Sát ngày là 9,1421023145. Đây là tổng xác suất nên có thể nhận giá trị không nguyên.

Bảng: Xác suất thô và các tham số hiệu chỉnh thời điểm hủy {#bang-tho-thoi-diem cot=3,4,4,4,4}
| Lớp | Tổng từ 100 cây | $r$ | $a$ | $b$ |
|---|---|---|---|---|
| Sát ngày | 9,1421023145 | 0,0914210231 | −1,2657357530 | 0,2777900802 |
| Sớm | 41,1628892307 | 0,4116288923 | −1,2712826702 | −0,6084083712 |
| Vừa | 49,6950084549 | 0,4969500845 | −1,3389574228 | −0,0161849411 |

Áp dụng cùng công thức tính $z$ và $u$ cho từng dòng của @bang-tho-thoi-diem. Ba giá trị $u$ có tổng 1,0782071218. Chia từng giá trị cho tổng này để thu được phân phối thời điểm với điều kiện đơn bị hủy.

Bảng: Các bước hiệu chỉnh xác suất khi biết đơn bị hủy {#bang-hieu-chinh-don}
| Lớp | $z$ | $u$ | Sau chuẩn hóa |
|---|---|---|---|
| Sát ngày | −2,2964063506 | 0,0397557306 | 0,0368720720 |
| Sớm | −0,3572356877 | 0,5384889135 | 0,4994299357 |
| Vừa | −0,0121998131 | 0,4999624777 | 0,4636979923 |

Trước hiệu chỉnh, lớp Vừa đứng đầu. Sau hiệu chỉnh, lớp Sớm vượt lên vì mỗi lớp có một cặp hệ số riêng. Mô hình giữ nhãn từ xác suất thô nên vẫn dự đoán Vừa. Thực tế, khách đã hủy trước ngày đến 50 ngày, thuộc lớp Sớm. Nếu lấy lớp lớn nhất ở cột cuối của @bang-hieu-chinh-don thì kết quả trùng với thực tế, nhưng đó không phải cách mô hình đã chốt trả nhãn.

#### Ba khoản tiền từ cùng một đơn

Xác suất hủy sát ngày khi đã biết đơn bị hủy là $q=0{,}0368720720$. Để tính trên toàn bộ khả năng xảy ra với đơn lúc đặt, cần nhân thêm xác suất hủy. Tích $pq=0{,}0261052206$ mới là xác suất đồng thời khách hủy và hủy sát ngày.

Bảng: Giá trị đơn, doanh thu kỳ vọng và tiền có thể mất theo đơn vị của giá phòng {#bang-tien-don cot=5,8,4}
| Khoản tiền | Phép tính | Kết quả |
|---|---|---|
| Giá trị đơn | 219 × 3 | 657 |
| Doanh thu kỳ vọng | (1 − 0,7079944026) × 657 | 191,8477 |
| Tiền có thể mất | 0,0261052206 × 657 | 17,1511 |

Doanh thu kỳ vọng ở đây chỉ xét khoản thu từ chính đơn không đặt cọc này. Khi tính tiền có thể mất, nhóm giả định khách sạn bán lại được phòng nếu khách hủy Sớm hoặc Vừa. Vì vậy, lấy giá trị đơn trừ doanh thu kỳ vọng sẽ tính cả những trường hợp còn bán lại được phòng. Số tiền ở dòng cuối là ước tính lúc đặt, không cho biết khách sạn thực sự mất bao nhiêu khi khách hủy.

### Dự báo số phòng có khách trong đêm 08/09/2016

Dòng ở vị trí 15 của bảng đêm trên tập validation ghi nhận 182 phòng có khách tại Resort Hotel. Đêm này rơi vào thứ Năm. Nhóm lần lượt lùi về các mốc dự báo trước đêm đó 7, 14 và 30 ngày. Ở mỗi mốc, mô hình còn dùng số đơn giữ phòng trước mốc đó một tuần và hai tuần.

Mốc xa nhất cần tra là 30 + 14 = 44 ngày trước đêm lưu trú. Đơn vừa xét đã hủy trước ngày đến 50 ngày, tức là đã hủy ngay cả ở mốc xa nhất. Do đó, đơn không góp vào số đơn còn giữ phòng hay tổng xác suất hủy ở bất kỳ mốc nào trong ví dụ. Các số liệu dưới đây lấy từ bảng đêm dựng theo lịch sử đặt và hủy của khách sạn, không phải từ việc cộng riêng các đơn thuộc tập validation.

#### Dự báo trước 7 ngày

Tại mốc 7 ngày, có 181 đơn còn giữ phòng cho đêm này. Hai lần đếm trước đó cho kết quả 177 và 176. Tổng xác suất hủy của các đơn thỏa điều kiện tại mốc 7 ngày là 18,06986451. Đại lượng này đi vào Ridge như một đặc trưng riêng; không trừ trực tiếp nó khỏi 181.

Bảng: Các số hạng khác 0 của Ridge tại mốc 7 ngày {#bang-cong-ridge cot=6,4,4,3,4}
| Đặc trưng | Giá trị gốc | Sau biến đổi | Hệ số | Đóng góp |
|---|---|---|---|---|
| Số phòng đang giữ tại mốc 7 ngày | 181 | 0,648825023 | 31,700311 | 20,567955278 |
| Số phòng đang giữ tại mốc 14 ngày | 177 | 0,685200502 | 14,527590 | 9,954312181 |
| Số phòng đang giữ tại mốc 21 ngày | 176 | 0,742256922 | 2,946740 | 2,187237930 |
| Số hủy dự kiến tại mốc 7 ngày | 18,06986451 | −0,281906849 | −1,846511 | 0,520544061 |
| Cuối tuần | 0 | −0,631358470 | −1,242606 | 0,784529663 |
| Năm | 2016 | 0,808510065 | 0,850987 | 0,688031702 |
| Khách sạn | Resort Hotel | 1 | −0,946494 | −0,946494216 |
| Thứ | Thứ Năm | 1 | −0,422983 | −0,422982596 |
| Tháng | Tháng 9 | 1 | 5,092134 | 5,092133967 |

Mỗi số ở cột cuối của @bang-cong-ridge bằng giá trị sau biến đổi nhân với hệ số chưa làm tròn. Sáu dòng đầu dùng thang chuẩn hóa học trên tập train. Chẳng hạn, cờ cuối tuần ban đầu bằng 0 nhưng sau khi trừ trung bình và chia cho độ lệch chuẩn lại âm. Nhân với hệ số âm cho đóng góp dương. Ba dòng cuối là ba cột chỉ báo bằng 1; các cột chỉ báo còn lại đều bằng 0.

Cộng chín số hạng được 38,425267970 phòng. Cộng tiếp hệ số chặn 153,142669591 được 191,567937561 phòng. Dự báo cao hơn số phòng thực tế. Nhóm giữ phần thập phân để tính số đơn có thể nhận thêm.

#### Đối chiếu ba mốc và quyết định nhận thêm

Ở mốc 14 ngày, ba lần đếm tương ứng với 14, 21 và 28 ngày trước đêm lưu trú. Ở mốc 30 ngày, các lần đếm chuyển thành 30, 37 và 44 ngày. Dù hai mốc đều có 177 đơn ở lần đếm gần nhất, hai mô hình dùng thang chuẩn hóa và hệ số khác nhau.

Bảng: Phép cộng của hai mô hình dự báo xa hơn {#bang-ridge-xa cot=7,5,5}
| Đại lượng | 14 ngày | 30 ngày |
|---|---|---|
| Ba lần đếm từ gần đến xa | 177; 176; 178 | 177; 176; 176 |
| Tổng xác suất hủy tại mốc | 22,46905359 | 25,85779336 |
| Đóng góp lần đếm gần nhất | 22,362495903 | 17,917611327 |
| Trước đó một tuần | 8,847015899 | 13,157984824 |
| Trước đó hai tuần | 1,921817059 | 7,137318215 |
| Tổng xác suất hủy đóng góp | 0,149286338 | 0,002452283 |
| Cờ cuối tuần | 1,039207987 | 1,017197944 |
| Năm | 0,618334981 | 1,115891922 |
| Khách sạn | −2,922678965 | −4,538341716 |
| Thứ Năm | −0,189442778 | −0,058314694 |
| Tháng 9 | 7,071168057 | 5,438931303 |
| Tổng chín đóng góp | 38,897204480 | 41,190731407 |
| Hệ số chặn | 153,121823525 | 153,508394376 |
| Dự báo | 192,019028005 | 194,699125783 |

Sức chứa ước tính của Resort Hotel là 184 phòng, lấy từ phân vị 99% số phòng có khách trên tập train. Lấy sức chứa trừ dự báo để tính số phòng còn lại. Sau đó trừ biên an toàn của đúng mốc, làm tròn xuống và lấy giá trị lớn hơn giữa kết quả đó và 0.

Bảng: Số phòng còn lại theo dự báo và số đơn có thể nhận thêm {#bang-nhan-them}
| Mốc (ngày) | Dự báo | Còn lại | Biên an toàn | Nhận thêm |
|---|---|---|---|---|
| 7 | 191,567938 | −7,567938 | 18,779615 | 0 |
| 14 | 192,019028 | −8,019028 | 23,665204 | 0 |
| 30 | 194,699126 | −10,699126 | 35,935595 | 0 |

Ở cả ba mốc, số phòng còn lại đã âm trước khi trừ biên. Ridge có thể dự báo vượt sức chứa ước tính vì mô hình không áp trần này. Kết quả nhận thêm bằng 0 là khuyến nghị tại thời điểm dự báo. Khi đêm đó qua đi, số phòng có khách thực tế vẫn thấp hơn 184.

### Từ lời nhận xét của khách đến ba dự đoán

Đánh giá ở vị trí 5.455 trên tập validation có nội dung: “room was nice, large but extremely noisy. great location”. Khách khen phòng rộng và vị trí tốt, đồng thời phàn nàn phòng rất ồn. Khách chấm 3 sao. Nhãn trong dữ liệu là Trung lập và không khẩn.

#### Đặc trưng văn bản và mức khẩn

Trong từ vựng đã học có chín từ đơn và bốn cụm hai từ xuất hiện trong câu. Mỗi mục xuất hiện đúng một lần nên cả cách đếm trực tiếp lẫn cách dùng $1+\ln(1)$ đều cho TF bằng 1. Do đó, riêng với câu này, ba mô hình có cùng các giá trị TF-IDF khác 0.

Bảng: Trọng số TF-IDF và đóng góp vào điểm Logistic, Lasso {#bang-tu-danh-gia cot=4,4,4,4,4}
| Từ hoặc cụm | IDF | TF-IDF | Logistic | Lasso |
|---|---|---|---|---|
| but | 1,54303044 | 0,13288511 | −0,20934344 | 0,05848930 |
| extremely | 3,67919464 | 0,31685064 | 0,12130692 | 0,06884884 |
| great | 1,82198624 | 0,15690866 | −1,38146216 | 0,21887510 |
| great location | 3,62279988 | 0,31199395 | −0,20419308 | −0,10494416 |
| large | 3,15548910 | 0,27174935 | −0,64715440 | 0,13940474 |
| large but | 6,63746936 | 0,57161597 | 0,09611860 | 0,01863689 |
| location | 1,88977425 | 0,16274654 | −0,42399841 | −0,01811315 |
| nice | 2,12916939 | 0,18336314 | −0,81101589 | 0,01651322 |
| noisy | 4,19396047 | 0,36118205 | 0,63982584 | 0,03088423 |
| room | 1,41149270 | 0,12155714 | 0,19469589 | −0,07212826 |
| room was | 2,22515733 | 0,19162958 | −0,25697629 | 0,02331951 |
| was | 1,21062474 | 0,10425848 | 0,01814935 | −0,01483499 |
| was nice | 3,78880506 | 0,32629024 | −0,59403388 | −0,04557247 |

Lấy căn bậc hai của tổng bình phương 13 giá trị IDF được 11,61176327. Chia từng IDF cho số này để tính cột TF-IDF. Hai cột cuối là tích với hệ số của từng mô hình. Ví dụ, với từ “great”, Logistic nhân 0,15690866 với −8,80424406, còn Lasso nhân cùng trọng số đó với 1,39492041.

Trong cột Logistic, “noisy” làm điểm tăng, nhưng riêng “great” đã kéo điểm xuống nhiều hơn mức tăng đó. Tổng cột bằng −3,45808094. Cộng hệ số chặn −1,93036202 được −5,38844296. Qua Sigmoid, xác suất khẩn bằng 0,00454830, thấp hơn ngưỡng 0,20158450. Ứng dụng không đưa đánh giá này vào danh sách cần phản hồi gấp, phù hợp với nhãn thật.

#### Vì sao Softmax chọn Tích cực?

Mỗi trọng số TF-IDF ở @bang-tu-danh-gia được nhân lần lượt với hệ số của ba lớp. Phải cộng theo cột vì mỗi cột biểu diễn một điểm riêng cho cả câu.

Bảng: Đóng góp từng đặc trưng và xác suất cảm xúc {#bang-cong-cam-xuc cot=5,4,4,4}
| Thành phần | Tích cực | Tiêu cực | Trung lập |
|---|---|---|---|
| but | −0,17870378 | −0,18414042 | 0,36284420 |
| extremely | 0,25669230 | 0,16263032 | −0,41932262 |
| great | 1,11499161 | −1,00568875 | −0,10930286 |
| great location | −0,07567837 | −0,18570155 | 0,26137992 |
| large | 0,58669336 | −0,45607835 | −0,13061501 |
| large but | 0,03902156 | 0,02879193 | −0,06781349 |
| location | −0,05143195 | −0,33100921 | 0,38244116 |
| nice | 0,61828215 | −0,61280031 | −0,00548184 |
| noisy | −0,82694399 | 0,56015980 | 0,26678419 |
| room | −0,20083544 | 0,07615779 | 0,12467765 |
| room was | 0,13842979 | −0,15164353 | 0,01321374 |
| was | −0,19111839 | −0,01424015 | 0,20535854 |
| was nice | −0,02498443 | −0,56910703 | 0,59409147 |
| Tổng đóng góp | 1,20441443 | −2,68266948 | 1,47825505 |
| Hệ số chặn | 0,28614805 | −0,23297445 | −0,05317360 |
| Điểm $z$ | 1,49056248 | −2,91564394 | 1,42508145 |
| Xác suất | 0,51313150 | 0,00626091 | 0,48060759 |

Nếu chỉ cộng các dòng từ và cụm từ, Trung lập có tổng cao nhất. Chính bước cộng hệ số chặn làm Tích cực vượt Trung lập. Lấy $e^z$ của mỗi lớp chia cho tổng ba giá trị $e^z$ cho ra dòng cuối. Mô hình chọn Tích cực dù xác suất của Trung lập khá gần. Đây là dự đoán sai so với nhãn của khách chấm 3 sao.

#### Bốn số hạng bổ sung khi dự đoán số sao

Ngoài cột Lasso ở @bang-tu-danh-gia, mô hình dùng các thống kê từ điển [3], [4]. Trong chín từ có hai lượt khen và một lượt chê. Tỷ lệ lẫn lộn lấy số nhỏ hơn giữa hai lượt đếm chia cho chín. Độ cân bằng lấy hiệu chia cho tổng số lượt khen và chê. Mỗi giá trị được chia cho thang tương ứng trên tập train rồi giới hạn trong đoạn từ −1 đến 1.

Bảng: Phần đóng góp của từ điển vào dự đoán số sao {#bang-cong-tu-dien cot=5,2,4,3,4}
| Thống kê | Gốc | Thang chia | Sau xử lý | Đóng góp |
|---|---|---|---|---|
| Tỷ lệ khen | 2/9 | 0,22222222 | 1 | 0,02116073 |
| Tỷ lệ chê | 1/9 | 0,07894737 | 1 | 0,02969037 |
| Lẫn lộn khen chê | 1/9 | 0,05714286 | 1 | 0,22813646 |
| Cân bằng khen chê | 1/3 | 1 | 1/3 | 0,27138543 |

Cộng 13 số hạng trong cột Lasso với bốn đóng góp ở @bang-cong-tu-dien được 0,86975180. Thêm hệ số chặn 3,24754841 được 4,11730021. Kết quả nằm trong đoạn từ 1 đến 5 nên bước giới hạn số sao giữ nguyên giá trị. Ứng dụng hiển thị 4,1 sao, cao hơn mức 3 sao khách đã cho. Như vậy, trên cùng một câu, mô hình nhận diện đúng mức khẩn nhưng hai mô hình còn lại đều đánh giá cảm nhận của khách tích cực hơn điểm khách chấm.
