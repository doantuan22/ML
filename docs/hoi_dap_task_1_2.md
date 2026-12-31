# Hỏi đáp về task 1 và task 2 (Random Forest)

Ghi lại các câu hỏi đã trao đổi về cách hai mô hình hủy phòng tạo ra kết quả. Các cây và số đơn trong ví dụ là **số minh họa**, chưa tính trọng số lớp. Số đo trên mô hình thật nằm ở mục 9 và được ghi rõ.

## 1. Tóm tắt

| | Task 1: có hủy không | Task 2: thời điểm hủy |
|---|---|---|
| Nhãn | `is_canceled`: Có hủy (1) / Không hủy (0) | `cancel_timing`: Sớm / Vừa / Sát ngày |
| Dữ liệu huấn luyện | Tất cả đơn của tập huấn luyện | Chỉ các đơn đã hủy của tập huấn luyện |
| Mỗi lá lưu | Tỷ lệ 2 lớp | Tỷ lệ 3 lớp |
| Mô hình tính ra | Xác suất hủy | 3 xác suất, cộng lại bằng 100% |
| Cách chọn nhãn | Xác suất hủy ≥ 50% là "Có hủy" | Lớp có xác suất cao nhất |

Quy trình dự đoán một đơn, giống nhau ở cả hai task:

1. Đơn đi qua cả 100 cây, ở mỗi cây rơi vào đúng một lá.
2. Mỗi cây trả về tỷ lệ các lớp đã lưu sẵn ở lá đó.
3. Lấy trung bình 100 cây theo từng lớp.
4. Hiệu chỉnh kết quả trung bình (không hiệu chỉnh từng cây).
5. Chọn nhãn.

## 2. Phần trăm hủy có phải là một nhãn không?

Không. Nhãn của task 1 chỉ có "Có hủy" hoặc "Không hủy". Phần trăm là xác suất mà mô hình tính ra trước, nhãn được suy ra từ xác suất đó.

Ví dụ đơn mặc định trên ứng dụng: xác suất hủy 49,0%, dưới 50% nên nhãn là **Không hủy**.

Xác suất hủy còn được dùng để:

- **Xếp mức rủi ro:** Thấp nếu ≤ 26,5%, Cao nếu ≥ 64,6%, còn lại là Trung bình. Vì vậy đơn 49,0% là "Không hủy" nhưng rủi ro Trung bình.
- **Ghép với task 2:** xem mục 8.

## 3. Lúc huấn luyện, cây làm gì?

1. Mỗi cây nhận một mẫu bốc ngẫu nhiên **có hoàn lại** từ tập huấn luyện (bootstrap). Các đơn này đã biết sẵn nhãn, cây không phải đoán.
2. Cây dùng nhãn để tìm câu hỏi chia nhánh, sao cho mỗi nhóm sau khi chia càng nghiêng về một lớp càng tốt. Mỗi lần chia chỉ xét một phần đặc trưng chọn ngẫu nhiên.
3. Khi ngừng chia, mỗi lá lưu tỷ lệ từng lớp của các đơn rơi vào lá đó.

Hai điểm dễ nhầm:

- Tỷ lệ được lưu ở **lá** (điểm cuối của cây), không phải ở lớp. Mỗi lá lưu tỷ lệ của mọi lớp.
- Mẫu số là số đơn **trong lá đó**, không phải tổng số đơn của cả cây. Cây có 1.000 đơn, lá B có 20 đơn gồm 12 đơn hủy sớm: tỷ lệ sớm ở lá B là 12/20 = 60%, không phải 12/1.000.

## 4. Chỉ có một đơn mới, vậy tỷ lệ lấy ở đâu ra?

Từ các đơn cũ lúc huấn luyện. Tỷ lệ đã được lưu sẵn trong lá và nằm trong file mô hình. Khi dự đoán, đơn mới đi đến một lá và cây chỉ đọc con số ghi ở đó.

Đơn mới dừng ở giữa cây thì chưa nhận tỷ lệ nào, phải đi tiếp đến lá:

```
Có đặt cọc?
├─ Có    → LÁ 1: 30 không hủy, 0 hủy           → 0% hủy
└─ Không → 70 đơn, chưa dừng: Đặt trước hơn 100 ngày?
            ├─ Có    → LÁ 2: 8 không hủy, 22 hủy    → 73% hủy
            └─ Không → LÁ 3: 34 không hủy, 6 hủy    → 15% hủy
```

Đơn không cọc, đặt trước 150 ngày rơi vào lá 2, nên cây này trả về 73% hủy, 27% không hủy.

## 5. Lá thuần là gì? Lá có bắt buộc phải thuần không?

**Lá thuần** là lá mà mọi đơn cũ trong đó cùng một lớp. Lá 1 ở trên là lá thuần, lá 2 và lá 3 thì không.

Thuần hay không là xét **kết quả thật** (hủy hay không hủy), không phải câu trả lời của câu hỏi. "Đặt trước hơn 100 ngày: Có" chỉ xếp đơn vào một nhóm, trong nhóm đó vẫn có khách hủy và khách không hủy. Trả lời "Có" ở câu hỏi cũng không có nghĩa là "hủy".

**Lá không bắt buộc phải thuần.** Lá là chỗ cây dừng chia, khi gặp một trong các trường hợp:

- Nhóm đã thuần.
- Chia tiếp thì lá có quá ít mẫu: task 1 cần ít nhất 7, task 2 ít nhất 2.
- Chạm độ sâu tối đa: task 2 là 12 tầng, task 1 không giới hạn.
- Không tìm được cách chia nào làm nhóm bớt lẫn.

Nếu cứ chia đến khi mọi lá đều thuần, cây dễ học thuộc từng đơn cũ và đoán kém trên đơn mới (overfitting).

## 6. Phiếu cứng và phiếu mềm

Hai cách dùng cùng một kiểu cây, chỉ khác ở **cách đọc lá** lúc dự đoán:

- **Phiếu cứng (hard):** mỗi cây trả về lớp chiếm đa số ở lá, rồi rừng đếm phiếu. Lá không thuần vẫn trả lời được, vì chỉ cần xem lớp nào nhiều hơn.
- **Phiếu mềm (soft):** mỗi cây trả về cả tỷ lệ, rồi rừng lấy trung bình.

| Lá (hủy / không hủy) | Phiếu cứng | Phiếu mềm (% hủy) |
|---|---|---|
| 30 / 0 (thuần) | Hủy | 100% |
| 22 / 8 | Hủy | 73% |
| 16 / 14 | Hủy | 53% |
| 6 / 34 | Không hủy | 15% |

Phiếu cứng không cho biết cây chắc đến đâu: 53% và 100% đều thành một phiếu "Hủy". Phiếu mềm giữ lại mức chắc chắn đó, nên hai cách có thể cho kết luận khác nhau:

| | Tỷ lệ hủy ở lá | Phiếu cứng | Phiếu mềm |
|---|---|---|---|
| Cây 1 | 55% | Hủy | 55% |
| Cây 2 | 52% | Hủy | 52% |
| Cây 3 | 10% | Không hủy | 10% |
| **Cả rừng** | | 2/3 phiếu: **Hủy** | trung bình 39%: **Không hủy** |

**Cả hai mô hình đang chốt đều dùng phiếu mềm** (`voting="soft"`). Giá trị mặc định trong code là `hard`, nên đừng nhầm khi đọc code. Ở lá thuần, hai cách giống nhau. Phiếu mềm giữ nhiều thông tin hơn nhưng không bảo đảm lúc nào cũng đoán đúng hơn.

## 7. Vì sao phải hiệu chỉnh?

Hai mô hình dùng `class_weight="balanced"`: đơn thuộc lớp ít được tính nặng hơn khi tính tỷ lệ ở lá. Ví dụ lá có 4 hủy, 6 không hủy, nếu đơn hủy nặng gấp đôi thì tỷ lệ hủy là 8/14 ≈ 57% thay vì 40%.

Vì vậy xác suất thô bị lệch so với tỷ lệ thật. Khi chốt mô hình có thêm bước hiệu chỉnh sigmoid (Platt), học trên tập validation. Các con số trên ứng dụng là số sau hiệu chỉnh.

## 8. Task 2 khác gì task 1?

**Có 3 lớp.** Mỗi câu hỏi chỉ có hai nhánh nên một câu không tách thẳng được 3 lớp. Muốn có lá thuần cho cả 3 lớp cần ít nhất 2 câu hỏi:

```
Đặt trước hơn 90 ngày? (20 sớm, 20 vừa, 20 sát ngày)
├─ Có    → LÁ 1: 20 sớm
└─ Không → Đặt trước hơn 10 ngày?
            ├─ Có    → LÁ 2: 20 vừa
            └─ Không → LÁ 3: 20 sát ngày
```

**Lá không thuần thì trả về 3 tỷ lệ.** Lá có 25 sớm, 11 vừa, 4 sát ngày trả về 62,5% / 27,5% / 10%. Phiếu cứng chỉ trả về "Sớm".

**Không dùng ngưỡng 50%,** vì có thể không lớp nào đạt 50%, ví dụ 45% / 35% / 20%. Nhãn là lớp cao nhất.

**Xác suất có điều kiện "nếu khách hủy",** vì task 2 chỉ học từ đơn đã hủy. Đơn mặc định có sớm 62,5%, nghĩa là "nếu bị hủy thì 62,5% là hủy sớm", không phải "62,5% sẽ bị hủy sớm". Muốn biết khả năng hủy sát ngày thật sự thì nhân với task 1:

> khả năng hủy sát ngày = 49,0% × 10,5% ≈ 5,1%

## 9. Trong mô hình thật có nhiều lá thuần không?

Đo trên hai mô hình đang chốt ngày 31/12/2026, mỗi mô hình 100 cây:

| | Task 1 | Task 2 |
|---|---|---|
| Số cây có mọi lá đều thuần | 0/100 | 0/100 |
| Số lá trung bình mỗi cây | khoảng 3.666 | khoảng 658 |
| Độ sâu | 35 đến 55 tầng | 12 tầng |
| Tỷ lệ lá thuần | 38,7% | 52,1% |
| Số lần đơn validation rơi vào lá thuần | 62,4% | 19,3% |

- **Task 1:** khoảng 4 trong 10 lần đơn rơi vào lá không thuần, đó là lúc phiếu mềm khác phiếu cứng.
- **Task 2:** khoảng 8 trong 10 lần rơi vào lá không thuần, nên phiếu mềm có tác dụng ở phần lớn trường hợp.

Lá thuần chỉ cho biết các đơn cũ trong lá cùng một kết quả, không có nghĩa là chắc chắn đúng với đơn mới.

## 10. Câu trả lời ngắn khi được hỏi

**Đầu ra của task 1 là gì?**
Nhãn "Có hủy" hoặc "Không hủy". Mô hình tính xác suất hủy bằng trung bình xác suất của 100 cây, hiệu chỉnh, rồi so với ngưỡng 50% để ra nhãn.

**Đầu ra của task 2 là gì?**
Nhãn "Sớm", "Vừa" hoặc "Sát ngày", là lớp có xác suất cao nhất trong 3 lớp, với điều kiện đơn bị hủy.

**Mỗi cây trả về gì?**
Tỷ lệ từng lớp ở lá mà đơn rơi vào. Tỷ lệ này đã được tính và lưu lúc huấn luyện.

**Vì sao dùng phiếu mềm?**
Không cây nào có toàn lá thuần. Ở những lá không thuần, phiếu mềm giữ lại tỷ lệ từng lớp thay vì chỉ trả về lớp chiếm đa số.

## 11. Xem trong code

| Nội dung | File |
|---|---|
| Dựng cây, điều kiện dừng, tỷ lệ ở lá | [train_decision_tree.py](../src/train_decision_tree.py) |
| Bootstrap, phiếu cứng và phiếu mềm | [train_random_forest.py](../src/train_random_forest.py) |
| Hiệu chỉnh, chọn ngưỡng rủi ro | [finalize.py](../src/finalize.py) |
| Chọn nhãn, ghép task 1 và task 2 | [huy_phong.py](../src/huy_phong.py) |
| Tham số của mô hình đang chốt | [task 1](../models/final/xac_suat_huy__random_forest.json), [task 2](../models/final/thoi_diem_huy__random_forest.json) |
