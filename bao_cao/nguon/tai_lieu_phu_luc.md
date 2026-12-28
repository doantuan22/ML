# TÀI LIỆU THAM KHẢO

[1] N. Antonio, A. de Almeida, và L. Nunes, “Hotel booking demand datasets,” Data in Brief, tập 22, tr. 41–49, 2019. [Trực tuyến]. Truy cập tại: https://www.sciencedirect.com/science/article/pii/S2352340918315191.

[2] Kaggle, “Hotel Booking Demand,” không rõ năm. [Trực tuyến]. Truy cập tại: https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand.

[3] M. Hu và B. Liu, “Mining and summarizing customer reviews,” Proceedings of the tenth ACM SIGKDD international conference on Knowledge discovery and data mining, tr. 168–177, ACM, 2004, doi: 10.1145/1014052.1014073.

[4] B. Liu, M. Hu, và J. Cheng, “Opinion observer: analyzing and comparing opinions on the web,” Proceedings of the 14th international conference on World Wide Web - WWW ’05, tr. 342–351, ACM Press, 2005, doi: 10.1145/1060745.1060797.

[5] A. E. Hoerl và R. W. Kennard, “Ridge Regression: Biased Estimation for Nonorthogonal Problems,” Technometrics, tập 12, số 1, tr. 55–67, 1970, doi: 10.1080/00401706.1970.10488634.

[6] R. Tibshirani, “Regression Shrinkage and Selection via the Lasso,” Journal of the Royal Statistical Society: Series B (Methodological), tập 58, số 1, tr. 267–288, 1996.

[7] T. Hastie, R. Tibshirani, và J. Friedman, “The Elements of Statistical Learning: Data Mining, Inference, and Prediction,” ấn bản lần 2, Springer, 2009.

[8] L. Breiman, J. Friedman, R. Olshen, và C. Stone, “Classification and Regression Trees,” Wadsworth, 1984.

[9] L. Breiman, “Random Forests,” Machine Learning, tập 45, số 1, tr. 5–32, Springer Science and Business Media LLC, 2001, doi: 10.1023/a:1010933404324.

# PHỤ LỤC A. SOURCE CODE

## A.1. Cấu trúc thư mục

Hai giao diện nằm trong `app/`, còn các mô-đun xử lý dữ liệu, huấn luyện và đánh giá nằm trong `src/`. Để tra cứu một kết quả, bắt đầu từ mô hình đã chốt trong `models/final/`, tìm lần chạy nguồn trong `models/runs/` theo trường `source_run` rồi đối chiếu nhật ký trong `models/logs/`. Cây dưới đây liệt kê các thành phần chính đang được Git theo dõi.

```
.
├── app/
│   ├── hotel_app.py
│   ├── train_ui.py
│   └── ui_common.py
├── bao_cao/
│   ├── (8 tệp .docx: các chương và bản báo cáo đầy đủ)
│   └── nguon/ (nguồn Markdown, QUY_UOC.md, dung_docx.py, ve_bieu_do.py, ve_so_do.py, mau.docx, hinh/)
├── data/
│   └── raw/
│       ├── hotel_bookings.csv (119.390 dòng × 32 cột)
│       └── tripadvisor_hotel_reviews.csv (150.000 dòng, không lưu trên Git)
├── docs/
│   ├── eda_summary.md
│   ├── ghi_chu_bao_cao.md
│   ├── ly_do_chon_mo_hinh.md
│   ├── tien_xu_ly.md
│   ├── train_12262026.md
│   ├── train_27122026.md
│   └── validation_summary.md
├── models/
│   ├── final/ (9 cặp tệp .pkl và .json)
│   ├── logs/ (85 tệp .log trong 9 thư mục tác vụ)
│   └── runs/ (66 cặp .pkl/.json: 58 lần chạy mô hình, 8 lần chạy baseline)
├── reports/
│   └── figures/ (9 biểu đồ EDA .png)
├── src/
│   ├── 28 mô-đun .py đang sử dụng (vai trò ở mục A.2)
│   ├── lexicon/ (positive.txt: 2.006 từ; negative.txt: 4.783 từ)
│   └── log_run/ (7 tệp .py ghi nhật ký)
├── tests/
│   └── test_no_leakage.py
├── .gitignore
├── README.md
├── RoadMap_ML_final.docx
├── requirements.txt
└── run_all.sh
```

## A.2. Vai trò của các thành phần

Bảng: Vai trò của các thành phần trong mã nguồn {#bang-vai-tro cot=32,68}
| Thành phần | Vai trò |
|---|---|
| app/hotel_app.py | Ứng dụng desktop hỗ trợ vận hành khách sạn. Nạp các mô hình chính đã chốt và tệp minh họa cho 6 màn hình: Đơn sắp đến, Dự báo phòng, Kiểm tra một đơn, Tổng hợp đánh giá, Kiểm tra một đánh giá, Thông tin mô hình. |
| app/train_ui.py | Giao diện huấn luyện – validation: chỉnh tham số, chạy lưới, so sánh điểm train và validation, xem ma trận nhầm lẫn, biểu đồ hàm mất mát, diễn giải và chốt mô hình. Không có nút chạy tập test. |
| app/ui_common.py | Các hàm dùng chung cho hai giao diện: bảng Treeview, chú giải khi trỏ chuột (tooltip), chuyển bảng Markdown thành văn bản, bật DPI trên Windows. |
| src/config.py | Cấu hình đường dẫn, cột, ngưỡng, lưới siêu tham số, quy tắc gắn hành động với lá cây và thuật toán chính của 9 tác vụ. |
| src/clean.py | Làm sạch đơn đặt phòng và nhận xét, tạo cột suy ra, gán nhãn, chia cố định 70/15/15 với seed 42 và ghi bảng sạch vào data/processed/. |
| src/labels.py | Tạo nhãn thời điểm hủy, cờ khẩn và cảm xúc theo quy tắc cố định. |
| src/features.py | Biến đổi đặc trưng trong Pipeline: cắt ngoại lệ theo IQR cho nhánh tuyến tính của bảng đơn, TF-IDF, thống kê từ điển Hu & Liu và chuẩn hóa. Các phép biến đổi chỉ học trên tập train. Cắt dự đoán số sao về [1, 5]. |
| src/tasks.py | Định nghĩa 9 tác vụ, nạp dữ liệu theo tập và tiền xử lý theo từng tác vụ và thuật toán. |
| src/eda_booking.py, src/eda_reviews.py | Tạo bản tóm tắt và biểu đồ khảo sát dữ liệu (EDA) cho hai bộ dữ liệu. |
| src/nightly.py | Dựng bảng theo đêm (khách sạn, đêm) cho các mô hình dự báo phòng: số phòng đang giữ tại mốc k ngày, số hủy dự kiến và đặc trưng lịch. |
| src/train_decision_tree.py, src/train_random_forest.py, src/train_ridge.py, src/train_lasso.py, src/train_logistic.py, src/train_softmax.py, src/train_dummy.py | Cài đặt từng thuật toán và mô hình baseline; huấn luyện trên tập train. |
| src/runs.py | Lưu và nạp các lần chạy, mô hình đã chốt và lưới tham số; tạo giao diện dòng lệnh cho các lệnh huấn luyện. |
| src/fit.py | Huấn luyện mô hình, ghi chỉ số trên tập train và lưu lần chạy. |
| src/validate.py | Chấm các lần chạy trên tập validation, ghi điểm và tổng hợp vào docs/validation_summary.md. |
| src/finalize.py | Chốt lần chạy thành mô hình cuối; tính sức chứa trên tập train; hiệu chỉnh xác suất, chọn ngưỡng rủi ro, ngưỡng khẩn và biên an toàn trên tập validation. |
| src/calibrate.py | Hiệu chỉnh xác suất nhưng giữ nguyên nhãn dự đoán cho mô hình thời điểm hủy. |
| src/actions.py | Thống kê từng lá cây và gán hành động theo quy tắc tương ứng. |
| src/interpret.py | Diễn giải hệ số, odds ratio, từ đặc trưng, luật cây và tầm quan trọng của đặc trưng. |
| src/metrics.py | Tính các chỉ số đánh giá dùng chung cho train, validation và test; báo cáo chỉ dùng điểm train và validation. |
| src/revenue.py | Tính tiền có thể mất, mức rủi ro, số đơn có thể nhận thêm, chọn mô hình theo khoảng cách dự báo và dựng đặc trưng theo đêm từ lô đơn còn hiệu lực. |
| src/make_demo.py | Tạo dữ liệu minh họa cho ứng dụng: 500 đơn mô phỏng và 300 nhận xét từ tập test. |
| src/test.py | Chạy một lần các mô hình đã chốt trên tập test; ghi báo cáo, biểu đồ và tệp test_metrics.json. Báo cáo này không trình bày điểm test. |
| src/report_utils.py | Cung cấp tiện ích ghi bảng Markdown và lưu biểu đồ cho báo cáo. |
| src/__init__.py | Cấu hình in tiếng Việt khi chuyển hướng đầu ra trên Windows. |
| src/lexicon/ | Từ điển cảm xúc Hu & Liu: positive.txt (2.006 từ khen), negative.txt (4.783 từ chê). |
| src/log_run/ | Ghi nhật ký chi tiết cho các lần huấn luyện, validation và chốt mô hình. |
| tests/test_no_leakage.py | Bộ kiểm thử tự động chống rò rỉ dữ liệu: 26 hàm kiểm thử (34 trường hợp). |
| docs/ | Tài liệu EDA, ghi chú báo cáo, lý do chọn mô hình, tiền xử lý, nhật ký huấn luyện và bảng kết quả validation. |
| models/final/ | 9 mô hình đã chốt (.pkl) và 9 tệp siêu dữ liệu (.json). |
| models/runs/ | 66 lần chạy huấn luyện (.pkl và .json), gồm 58 lần chạy mô hình và 8 lần chạy baseline. |
| models/logs/ | 85 tệp nhật ký của các lần huấn luyện, validation và chốt trong 9 thư mục tác vụ. |
| reports/figures/ | 9 biểu đồ EDA (.png). |
| bao_cao/, bao_cao/nguon/ | Bản báo cáo Word, tệp nguồn Markdown, công cụ dựng Word, mẫu Word và thư mục hình vẽ. |
| data/raw/ | Hai tệp dữ liệu đầu vào: hotel_bookings.csv và tripadvisor_hotel_reviews.csv (tệp thứ hai không lưu trên Git). |
| requirements.txt | Danh sách thư viện Python và phiên bản đã ghim. |
| run_all.sh | Kịch bản chạy EDA, làm sạch, kiểm thử, huấn luyện theo lưới, validation, chốt mô hình cho 9 tác vụ và tạo dữ liệu minh họa. |
| RoadMap_ML_final.docx | Tài liệu đề bài và lộ trình của dự án. |
| README.md | Tệp giới thiệu, hiện chưa có nội dung [cần bổ sung]. |
| .gitignore | Quy tắc bỏ qua dữ liệu sinh ra, bộ nhớ đệm, bản sao lưu và thư mục dataset_new. |

# PHỤ LỤC B. LINK GITHUB

## B.1. Kho mã nguồn và nhánh được giới thiệu

Kho mã nguồn của dự án: https://github.com/doantuan22/ML

Nhánh được giới thiệu: https://github.com/doantuan22/ML/tree/tuan

Kho GitHub chứa mã nguồn (app, src, tests), kịch bản run_all.sh, tệp requirements.txt, các mô hình đã chốt, nhật ký và biểu đồ. Git không theo dõi tệp nhận xét. Người cài đặt cần chuẩn bị riêng tệp này theo hướng dẫn ở mục C.1.

# PHỤ LỤC C. HƯỚNG DẪN CÀI ĐẶT VÀ THỰC THI

## C.1. Môi trường và dữ liệu đầu vào

Tệp README.md hiện chưa có nội dung [cần bổ sung]. Các lệnh dưới đây đối chiếu với requirements.txt, run_all.sh, phần đọc tham số dòng lệnh trong src/ và các tệp `app/*.py`. Hệ thống yêu cầu Python 3.14. Từ thư mục gốc của dự án, tạo môi trường ảo, chọn dòng kích hoạt phù hợp với hệ điều hành rồi cài các thư viện đã ghim phiên bản. Phần trong ngoặc ghi tên hệ điều hành.

```
python -m venv .venv
.venv\Scripts\activate (Windows)
source .venv/bin/activate (Linux/macOS)
python -m pip install -r requirements.txt
```

Theo ghi chú trong requirements.txt, tệp .pkl chỉ nạp được với cùng phiên bản scikit-learn. Hai giao diện desktop sử dụng Tkinter có sẵn trong Python.

Bảng: Các thư viện theo requirements.txt {#bang-thu-vien cot=60,40}
| Thư viện | Phiên bản |
|---|---|
| pandas | 3.1.2 |
| numpy | 2.5.5 |
| scikit-learn | 1.10.0 |
| scipy | 1.18.1 |
| matplotlib | 3.11.2 |
| joblib | 1.6.0 |
| pyarrow | 26.0.1 |
| kaggle | 2.2.5 |
| pytest | 9.2.0 |
| pillow | 13.0.0 |

Dữ liệu đầu vào. Đặt hotel_bookings.csv (119.390 dòng × 32 cột) và tripadvisor_hotel_reviews.csv (150.000 dòng × 2 cột) vào data/raw/. Tệp tripadvisor_hotel_reviews.csv có dung lượng khoảng 127 MB, vượt giới hạn 100 MB của GitHub nên Git không theo dõi tệp này. Người cài đặt phải tự đặt tệp vào data/raw/. Nguồn bộ 150.000 đánh giá: [cần bổ sung nguồn].

Khi chạy python -m src.clean, các bảng sạch được ghi vào data/processed/. Mỗi bảng có một bản .parquet để chương trình đọc và một bản .csv để người dùng xem. Bảng theo đêm được lưu tạm ở data/cache/; dữ liệu minh họa được ghi vào data/demo/. Git không theo dõi các thư mục sinh ra này.

Môi trường ghi trong nhật ký. Các lần chạy chính ngày 27/12/2026 ghi Python 3.14.10, NumPy 2.5.5 và Windows 11 bản 10.0.26300. Lần chạy lại ngày 28/12/2026 của mô hình số sao ghi Python 3.14.6, NumPy 2.5.5 và Windows 11 bản 10.0.26100. Sau đó, nhóm dùng Python 3.14.10 để chốt lại mô hình như với các mô hình còn lại. Phiên bản scikit-learn thống nhất là 1.10.0 theo requirements.txt.

## C.2. Chạy toàn bộ bằng run_all.sh

Trên Windows, mở Git Bash hoặc WSL để chạy kịch bản shell. Nếu không có Bash, dùng các lệnh Python ở mục C.3. Chọn một trong hai lệnh dưới đây tùy theo mục đích chạy đầy đủ hay chạy thử:

```
bash run_all.sh
bash run_all.sh --smoke
```

Chạy đầy đủ. Kịch bản lần lượt khảo sát hai bộ dữ liệu bằng src.eda_booking và src.eda_reviews, làm sạch và chia tập bằng src.clean, sau đó chạy kiểm thử tự động bằng python -m pytest -q tests. Với từng tác vụ, kịch bản huấn luyện theo lưới, chấm trên tập validation và chốt riêng lần chạy tốt nhất cho bản chuẩn và bản _alt của từng thuật toán khi tham số `changeable` khác mặc định. Cuối cùng, src.make_demo tạo dữ liệu minh họa. Kịch bản chỉ in lời nhắc chạy python -m src.test sau khi xem docs/validation_summary.md, không tự chấm tập test.

Lệnh huấn luyện trong kịch bản có dạng python -m src.train_<thuật toán> --task <tác vụ> --grid. Hàm grid còn chạy thêm một lượt --grid --changeable True cho Decision Tree, Random Forest, Logistic Regression và Softmax Regression khi tác vụ là xác suất hủy hoặc thời điểm hủy; trong danh sách tác vụ hiện tại, lượt này thuộc về Random Forest. Tiếp theo là python -m src.validate --task <tác vụ> và python -m src.finalize --best --task <tác vụ>. Thứ tự các tác vụ trong kịch bản đặt mô hình xác suất hủy trước các mô hình dự báo phòng.

Chạy thử. Lệnh bash run_all.sh --smoke đặt biến môi trường HOTEL_ML_SMOKE=1 và chuyển thư mục mô hình sang HOTEL_ML_MODEL_DIR (chỉ tạo thư mục tạm bằng mktemp -d nếu biến này chưa đặt), do đó mặc định không ghi vào models/. Kịch bản shell bỏ qua các lệnh gọi khảo sát dữ liệu, làm sạch, kiểm thử và tạo dữ liệu minh họa; tuy nhiên, nếu thiếu tệp .parquet trong data/processed/, chương trình vẫn tự động chạy làm sạch và chia tập trước khi lấy mẫu. Quy trình chạy thử thực hiện đủ lưới, validation và chốt trên 6.000 đơn đặt phòng và mục tiêu 4.000 đánh giá (thực tế lấy 3.999 đánh giá do làm tròn theo từng lớp Rating); riêng bảng theo đêm vẫn được dựng từ dữ liệu gốc đầy đủ.

## C.3. Chạy từng bước và các tùy chọn

Chuẩn bị dữ liệu và kiểm thử.

```
python -m src.eda_booking
python -m src.eda_reviews
python -m src.clean
python -m pytest -q tests
```

Hai lệnh khảo sát ghi tóm tắt vào docs/eda_summary.md và tạo các hình `booking_*.png`, `reviews_*.png` trong reports/figures/. Lệnh clean ghi hai bảng bookings_clean và reviews_clean vào data/processed/ ở cả hai định dạng .parquet và .csv, đồng thời xóa bảng theo đêm đang lưu đệm để tránh dùng dữ liệu cũ.

Huấn luyện, validation và chốt mô hình. Trong các mẫu lệnh, thay phần trong dấu ngoặc nhọn bằng giá trị tương ứng. Dấu ngoặc vuông chỉ phần tùy chọn. Hai dòng finalize là hai cách chốt mô hình: chỉ định lần chạy hoặc chọn theo điểm validation.

```
python -m src.train_<thuật toán> --task <tác vụ> [--grid] [--<tham số> <giá trị>]
python -m src.validate [--task <tác vụ>] [--run <run_id>] [--redo]
python -m src.finalize --task <tác vụ> --run <run_id> [--name <tên>]
python -m src.finalize --best [--task <tác vụ>]
```

Các lệnh huấn luyện gồm train_dummy, train_random_forest, train_decision_tree, train_ridge, train_lasso, train_logistic và train_softmax. Để xem danh sách tham số và giá trị mặc định, dùng --help, chẳng hạn: python -m src.train_logistic --task review_khan --help.

Tham số --task nhận một trong các tên sau: xac_suat_huy, thoi_diem_huy, luat_rui_ro_huy, du_bao_phong_k7, du_bao_phong_k14, du_bao_phong_k30, review_khan, cam_xuc, so_sao. Mỗi cấu hình được huấn luyện tạo một cặp tệp .pkl và .json trong models/runs/<tác vụ>/, còn cả một lần chạy lưới qua giao diện dòng lệnh dùng chung một tệp nhật ký trong models/logs/<tác vụ>/.

Lệnh validate chấm các lần chạy chưa có điểm validation và tổng hợp kết quả vào docs/validation_summary.md. Dùng --run để chỉ định một lần chạy, --redo để chấm lại cả những lần đã có điểm.

Lệnh finalize lưu mô hình tại models/final/<tác vụ>__<tên>.pkl kèm tệp .json. Khi bỏ --name, tên mặc định là tên thuật toán. Tùy chọn --best chốt lần chạy tốt nhất của mỗi thuật toán cho tác vụ được chỉ định bằng --task (hoặc tất cả các tác vụ nếu bỏ --task), đồng thời chọn riêng bản chuẩn và bản _alt khi tham số `changeable` khác mặc định. Với các mô hình chính, bước chốt còn ước tính sức chứa trên tập train; trên tập validation, bước này hiệu chỉnh xác suất hủy và xác suất thời điểm hủy, chọn ngưỡng rủi ro, ngưỡng khẩn và tính biên an toàn.

Thứ tự phụ thuộc. Phải chốt xac_suat_huy trước du_bao_phong_k7, du_bao_phong_k14 và du_bao_phong_k30 vì bảng theo đêm sử dụng xác suất hủy của mô hình xác suất hủy. Các tác vụ còn lại không phụ thuộc nhau.

## C.4. Giao diện, dữ liệu minh họa và tập test

Chọn lệnh theo thao tác cần thực hiện. Lệnh cuối dành riêng cho lần đánh giá trên tập test.

```
python -m src.make_demo
python app/hotel_app.py
python app/train_ui.py
python -m src.test
```

Tạo dữ liệu minh họa. Lệnh python -m src.make_demo tạo data/demo/upcoming_bookings.csv gồm 500 đơn mô phỏng đến trong 30 ngày sau 27/12/2026, data/demo/demo_today.txt và data/demo/reviews_batch.csv gồm 300 nhận xét lấy từ tập test, chỉ giữ cột Review. Các tệp này chỉ dùng để minh họa ứng dụng, không dùng để chấm điểm mô hình.

Mở ứng dụng vận hành. Lệnh python app/hotel_app.py mở ứng dụng “Hỗ trợ vận hành khách sạn”. Ứng dụng kiểm tra sự hiện diện của 9 mô hình chính trong models/final, báo lỗi và dừng nếu thiếu mô hình. Khi chưa có models/final/test_done.json, cảnh báo ở đáy cửa sổ cho biết kết quả chỉ nên dùng để tham khảo. Nếu đã có data/demo, ứng dụng tự nạp lô đơn và lô nhận xét mẫu.

Mở giao diện huấn luyện – validation. Lệnh python app/train_ui.py cho phép chọn tác vụ và thuật toán, chỉnh tham số, huấn luyện một cấu hình hoặc cả lưới, chấm các lần chạy chưa có điểm validation, xem bảng chỉ số, ma trận nhầm lẫn, biểu đồ hàm mất mát và phần diễn giải. Người dùng có thể chốt mô hình và ghi lại docs/validation_summary.md. Giao diện chỉ cho huấn luyện hoặc chốt tác vụ phụ thuộc khi mô hình nguồn đã được chốt. Giao diện không có nút chạy tập test.

Đánh giá trên tập test. Lệnh python -m src.test chạy một lần các mô hình đã chốt trên tập test. Lệnh yêu cầu đủ 9 mô hình chính đã chốt. Nếu models/final/test_done.json đã tồn tại, lệnh từ chối chạy lại trừ khi có --force. Đầu ra gồm docs/results_summary.md, models/final/test_metrics.json, các hình `test_*.png` trong reports/figures/ và nhật ký trong models/logs/test/. Bộ mô hình đang chốt chưa được chấm bằng lệnh này.

## C.5. Điều kiện tái tạo cấu hình đã chốt

Lưới mặc định trong src/config.py chưa bao gồm một số giá trị đã chốt: max_features = 0,33 và voting = soft của Random Forest, learning_rate = 0,5 của Logistic Regression và Softmax Regression, alpha = 0,03 của Ridge Regression, bên cạnh các giá trị khác mặc định như max_depth = 12 của Random Forest, epochs = 1000 và tol = 0,00001 của Ridge Regression, hay sublinear_tf = True, lr_schedule = adaptive và tol = 0,0001 của Logistic Regression và Softmax Regression. Khi dùng --grid, run_all.sh tạo các lần chạy theo lưới mặc định rồi chốt theo chỉ số validation. Vì vậy, ngay cả khi chạy toàn bộ kịch bản, người dùng cũng không chắc sẽ tái tạo được đúng bộ mô hình đang lưu trong models/final.

Để dùng đúng cấu hình đã chốt, tra @bang-tham-so ở mục D.1 và truyền trực tiếp từng tham số bằng cờ --<tên_tham_số> <giá_trị>. Dưới đây là ba lệnh tương ứng với xác suất hủy, thời điểm hủy và đánh giá khẩn:

```
python -m src.train_random_forest --task xac_suat_huy \
  --n_estimators 100 --max_features 0.33 --min_samples_leaf 5 \
  --class_weight balanced --voting hard --them_dai_ly True --them_lich True
python -m src.train_random_forest --task thoi_diem_huy \
  --n_estimators 100 --max_features 0.33 --max_depth 12 \
  --min_samples_leaf 2 --class_weight balanced --voting soft
python -m src.train_logistic --task review_khan --max_features 10000 \
  --min_df 2 --ngram_max 2 --sublinear_tf True --learning_rate 0.5 \
  --lr_schedule adaptive --epochs 200 --tol 0.0001 --alpha 1e-05 \
  --l1_ratio 0.0 --class_weight None
```

# PHỤ LỤC D. KẾT QUẢ THỰC NGHIỆM BỔ SUNG

## D.1. Tham số đã chốt của 9 mô hình

Phụ lục chỉ trình bày điểm train và validation. Các bảng trong phụ lục được sinh và đối chiếu bằng script từ `models/final/*.json` và `models/runs/<tác vụ>/*.json`; các giá trị lấy thêm từ nhật ký chốt trong models/logs/ được ghi rõ nguồn. Thông tin chưa có trong kho mã được ghi [cần bổ sung].

Để xác định cấu hình tạo ra một kết quả, tra trường params trong tệp JSON của mô hình ở models/final/ và dùng trường source_run để tìm lần chạy tương ứng trong models/runs/. Điểm validation nằm trong khối val của 9 tệp JSON đã chốt. Điểm của mô hình baseline lấy từ các lần chạy dummy trong models/runs/. Git lưu cả models/final/, models/runs/ và models/logs/.

@bang-tham-so tóm tắt trường params. Tất cả chín mô hình dùng random_state = 42. Với sáu mô hình học bằng Mini-batch Gradient Descent (ba mô hình Ridge Regression ở mốc 7, 14 và 30 ngày, cùng Logistic Regression, Softmax Regression và Lasso Regression), cấu hình chung là batch_size = 256; momentum = 0,9; early_stopping = False; validation_fraction = 0,1; n_iter_no_change = 5; fit_intercept = True; shuffle = True; power_t = 0,5.

Bảng: Tham số chốt của 9 mô hình (theo `models/final/*.json`) {#bang-tham-so cot=24,15,61}
| Bài toán | Thuật toán | Tham số chốt |
|---|---|---|
| Dự đoán xác suất hủy đơn | Random Forest | n_estimators = 100; max_features = 0,33; criterion = gini; max_depth = None; min_samples_leaf = 5; min_samples_split = 2; min_impurity_decrease = 0,0; class_weight = balanced; voting = hard; them_dai_ly = True; them_lich = True; them_gia = False; them_lich_su = False; country_max_categories = 11; agent_max_categories = 21; changeable = False. |
| Phân loại thời điểm hủy | Random Forest | n_estimators = 100; max_features = 0,33; criterion = gini; max_depth = 12; min_samples_leaf = 2; min_samples_split = 2; min_impurity_decrease = 0,0; class_weight = balanced; voting = soft; them_dai_ly = False; them_lich = False; them_gia = False; them_lich_su = False; country_max_categories = 11; agent_max_categories = 21; changeable = False. |
| Xây dựng luật rủi ro hủy | Decision Tree | max_features = None; criterion = gini; max_depth = 4; min_samples_leaf = 200; min_samples_split = 2; min_impurity_decrease = 0,0; class_weight = None; them_dai_ly = False; them_lich = False; them_gia = False; them_lich_su = False; country_max_categories = 11; agent_max_categories = 21; changeable = False. |
| Dự báo số phòng có khách, mốc 7 ngày | Ridge Regression | learning_rate = 0,01; lr_schedule = constant; alpha = 0,03; epochs = 1000; tol = 0,00001. |
| Dự báo số phòng có khách, mốc 14 ngày | Ridge Regression | learning_rate = 0,01; lr_schedule = constant; alpha = 0,03; epochs = 1000; tol = 0,00001. |
| Dự báo số phòng có khách, mốc 30 ngày | Ridge Regression | learning_rate = 0,01; lr_schedule = constant; alpha = 0,1; epochs = 1000; tol = 0,00001. |
| Nhận diện đánh giá khẩn | Logistic Regression | max_features = 10000; min_df = 2; ngram_max = 2; sublinear_tf = True; learning_rate = 0,5; lr_schedule = adaptive; epochs = 200; tol = 0,0001; alpha = 0,00001; l1_ratio = 0,0; class_weight = None. |
| Phân loại cảm xúc | Softmax Regression | max_features = 10000; min_df = 2; ngram_max = 2; sublinear_tf = True; them_khen_che = False; them_phu_dinh = False; them_do_dai = False; learning_rate = 0,5; lr_schedule = adaptive; epochs = 200; tol = 0,0001; alpha = 0,00001; l1_ratio = 0,0; class_weight = balanced. |
| Dự đoán số sao | Lasso Regression | max_features = 10000; min_df = 2; ngram_max = 2; sublinear_tf = False; them_khen_che = True; them_phu_dinh = False; them_do_dai = False; learning_rate = 0,1; lr_schedule = constant; epochs = 200; tol = 0,001; alpha = 0,000001. |

## D.2. Chỉ số validation và cấu hình hậu xử lý

@bang-chi-so ghi điểm validation, điểm train và điểm baseline theo chỉ số chính của từng mô hình. Dấu “–” biểu thị mô hình chưa có baseline. Cột cuối ghi ngưỡng, hiệu chỉnh và cách chuyển đầu ra mô hình thành thông tin sử dụng trên giao diện.

Bảng: Chỉ số chính trên tập validation, điểm train, baseline và cấu hình hậu xử lý {#bang-chi-so cot=20,12,14,10,11,33}
| Bài toán | Chỉ số | Validation | Train | Mốc dummy | Ngưỡng / hiệu chỉnh |
|---|---|---|---|---|---|
| Dự đoán xác suất hủy đơn | F1 | 0,7029 | 0,8778 | 0,0000 | Hiệu chỉnh Sigmoid (calibrated = true); ngưỡng Thấp 0,2557, Cao 0,6538. |
| Phân loại thời điểm hủy | macro-F1 | 0,6985 | 0,7915 | 0,2321 | Hiệu chỉnh Sigmoid, giữ nhãn theo xác suất thô (calibrated = true). |
| Xây dựng luật rủi ro hủy | F1 | 0,5585 | 0,5595 | – | 16 lá: 1 Cao, 12 Trung bình, 3 Thấp; ngưỡng rủi ro của lá: Cao ≥ 0,80, Thấp ≤ 0,07; quy tắc chấm F1: tỷ lệ hủy tại lá từ 0,5 trở lên tính là hủy. |
| Dự báo số phòng có khách, mốc 7 ngày | MAE | 7,5915 | 8,1548 | 40,4178 | Biên an toàn 18,7796 phòng; sức chứa City Hotel 225, Resort Hotel 184. |
| Dự báo số phòng có khách, mốc 14 ngày | MAE | 9,9171 | 10,1756 | 40,4178 | Biên an toàn 23,6652 phòng. |
| Dự báo số phòng có khách, mốc 30 ngày | MAE | 14,3926 | 14,3954 | 40,4178 | Biên an toàn 35,9356 phòng. |
| Nhận diện đánh giá khẩn | PR-AUC | 0,8698 | 0,9033 | 0,1340 | Ngưỡng triển khai 0,201584. |
| Phân loại cảm xúc | macro-F1 | 0,7325 | 0,8001 | 0,2816 | Không có ngưỡng riêng; lấy lớp có xác suất lớn nhất. |
| Dự đoán số sao | MAE | 0,4805 | 0,4579 | 0,9043 | Dự đoán được cắt về [1, 5]. |

Nguồn: Điểm validation lấy từ khối val trong tệp JSON của mô hình đã chốt. Tệp này cũng cung cấp ngưỡng rủi ro, ngưỡng khẩn, biên an toàn, sức chứa và bảng lá. Trong thư mục models/runs/, nhóm lấy điểm huấn luyện từ khối train của lần chạy nguồn và kết quả đối chứng (baseline) từ lần chạy dummy. Theo nhật ký chốt mô hình trong models/logs/, sau Sigmoid Calibration, xác suất hủy trung bình trên tập validation giảm từ 0,3515 xuống 0,2750. Xác suất hủy sát ngày trung bình giảm từ 0,2566 xuống 0,2041. Tại ngưỡng 0,201584, mô hình nhận diện đánh giá khẩn đạt recall 0,9002, precision 0,6722 và tỷ lệ gắn cờ 17,95%.

## D.3. Ma trận nhầm lẫn trên tập train và tập validation

Phần này ghi ma trận nhầm lẫn trên train và validation của năm mô hình phân loại: ba mô hình nhị phân (xác suất hủy, cây luật rủi ro, đánh giá khẩn) và hai mô hình ba lớp (thời điểm hủy, cảm xúc). Hàng là nhãn thật, cột là nhãn dự đoán. Các ma trận lấy từ trường confusion của lần chạy nguồn trong models/runs/ (khối train) và của tệp JSON đã chốt (khối val). Bốn mô hình còn lại (ba mô hình Ridge Regression và Lasso Regression) là hồi quy nên không có ma trận nhầm lẫn.

Hai mô hình nhị phân dùng dữ liệu đặt phòng quy ước nhãn 0 là không hủy và nhãn 1 là hủy. Trong mô hình nhận diện đánh giá khẩn, hai nhãn này lần lượt tương ứng với không khẩn và khẩn. Cả ba mô hình đều dùng ngưỡng 0,5 để gán nhãn dương. Xác suất hủy dùng ở bước này là xác suất thô trước hiệu chỉnh. Hai mô hình phân loại ba lớp chọn lớp có xác suất lớn nhất. Riêng mô hình dự đoán thời điểm hủy dùng xác suất thô để chọn lớp. Cây luật rủi ro gán nhãn hủy nếu tỷ lệ hủy tại lá đạt từ 0,5 trở lên. Lá số 30 có tỷ lệ hủy đúng bằng 0,5 trên tập huấn luyện nên cũng được gán nhãn hủy.

Bảng: Ma trận nhầm lẫn của mô hình xác suất hủy trên train (n = 61.051) {#bang-mt-xac-train cot=26,37,37}
| Thật \ Đoán | Không hủy | Hủy |
|---|---|---|
| Không hủy | 40.266 | 3.993 |
| Hủy | 535 | 16.257 |

Bảng: Ma trận nhầm lẫn của mô hình xác suất hủy trên validation (n = 13.090) {#bang-mt-xac-val cot=26,37,37}
| Thật \ Đoán | Không hủy | Hủy |
|---|---|---|
| Không hủy | 8.008 | 1.482 |
| Hủy | 846 | 2.754 |

Bảng: Ma trận nhầm lẫn của mô hình thời điểm hủy trên train (n = 16.792) {#bang-mt-thoi-train cot=25,25,25,25}
| Thật \ Đoán | Sớm | Vừa | Sát ngày |
|---|---|---|---|
| Sớm | 8.330 | 555 | 100 |
| Vừa | 1.148 | 3.173 | 172 |
| Sát ngày | 564 | 499 | 2.251 |

Bảng: Ma trận nhầm lẫn của mô hình thời điểm hủy trên validation (n = 3.600) {#bang-mt-thoi-val cot=25,25,25,25}
| Thật \ Đoán | Sớm | Vừa | Sát ngày |
|---|---|---|---|
| Sớm | 1.736 | 152 | 35 |
| Vừa | 340 | 526 | 95 |
| Sát ngày | 142 | 149 | 425 |

Bảng: Ma trận nhầm lẫn của cây luật rủi ro trên train (n = 61.051) {#bang-mt-luat-train cot=26,37,37}
| Thật \ Đoán | Không hủy | Hủy |
|---|---|---|
| Không hủy | 39.254 | 5.005 |
| Hủy | 8.326 | 8.466 |

Bảng: Ma trận nhầm lẫn của cây luật rủi ro trên validation (n = 13.090) {#bang-mt-luat-val cot=26,37,37}
| Thật \ Đoán | Không hủy | Hủy |
|---|---|---|
| Không hủy | 8.423 | 1.067 |
| Hủy | 1.792 | 1.808 |

Bảng: Ma trận nhầm lẫn của mô hình đánh giá khẩn trên train (n = 105.000) {#bang-mt-khan-train cot=26,37,37}
| Thật \ Đoán | Không khẩn | Khẩn |
|---|---|---|
| Không khẩn | 89.354 | 1.570 |
| Khẩn | 3.555 | 10.521 |

Bảng: Ma trận nhầm lẫn của mô hình đánh giá khẩn trên validation (n = 22.500) {#bang-mt-khan-val cot=26,37,37}
| Thật \ Đoán | Không khẩn | Khẩn |
|---|---|---|
| Không khẩn | 19.066 | 418 |
| Khẩn | 877 | 2.139 |

Bảng: Ma trận nhầm lẫn của mô hình cảm xúc trên train (n = 105.000) {#bang-mt-cam-train cot=25,25,25,25}
| Thật \ Đoán | Tiêu cực | Trung lập | Tích cực |
|---|---|---|---|
| Tiêu cực | 12.361 | 1.550 | 165 |
| Trung lập | 1.693 | 11.192 | 1.276 |
| Tích cực | 1.035 | 8.659 | 67.069 |

Bảng: Ma trận nhầm lẫn của mô hình cảm xúc trên validation (n = 22.500) {#bang-mt-cam-val cot=25,25,25,25}
| Thật \ Đoán | Tiêu cực | Trung lập | Tích cực |
|---|---|---|---|
| Tiêu cực | 2.402 | 562 | 52 |
| Trung lập | 581 | 1.942 | 511 |
| Tích cực | 241 | 1.979 | 14.230 |

## D.4. Lịch sử huấn luyện và đối chiếu nguồn kết quả

Tổng cộng có 66 lần chạy huấn luyện trong các tệp JSON, gồm 58 lần chạy mô hình và 8 lần chạy baseline. Thư mục models/runs lưu 66 cặp tệp .json và .pkl (132 tệp); models/logs có 85 tệp .log trong 9 thư mục tác vụ, gồm 66 log train, 18 log chốt và 1 log validation. @bang-lich-su ghi số lần chạy của mô hình chính; số lần chạy baseline đặt trong ngoặc. Mã ở cột thứ tư là mã lần chạy nguồn được chốt, nên ngày trong mã có thể khác ngày chốt lại mô hình.

Bảng: Số epoch thực tế của các mô hình học bằng Mini-batch Gradient Descent {#bang-epoch cot=38,14,14,16,18}
| Mô hình | Epoch chạy | Giới hạn | Epoch tốt nhất | Hội tụ |
|---|---|---|---|---|
| Dự báo số phòng có khách, mốc 7 ngày | 93 | 1.000 | 88 | Có |
| Dự báo số phòng có khách, mốc 14 ngày | 93 | 1.000 | 88 | Có |
| Dự báo số phòng có khách, mốc 30 ngày | 43 | 1.000 | 38 | Có |
| Nhận diện đánh giá khẩn | 103 | 200 | 63 | Có |
| Phân loại cảm xúc | 89 | 200 | 54 | Có |
| Dự đoán số sao | 37 | 200 | 32 | Có |

@bang-epoch lấy từ trường fit của lần chạy nguồn: epochs_run, epochs_max, best_epoch và converged.

Bảng: Lịch sử chạy và mã lần chạy nguồn được chốt của 9 tác vụ {#bang-lich-su cot=19,14,12,29,26}
| Bài toán | Thuật toán chính | Số lần chạy | Mã lần chạy được chốt | Ghi chú |
|---|---|---|---|---|
| Dự đoán xác suất hủy đơn | Random Forest | 6 (+1 baseline) | random_forest_20261227-133716-830283 | Chốt lại ngày 28/12 kèm hiệu chỉnh xác suất và ngưỡng rủi ro. |
| Phân loại thời điểm hủy | Random Forest | 10 (+1 baseline) | random_forest_20261227-143500-938150 | Chọn max_depth = 12 ngày 27/12; chốt lại ngày 28/12 kèm hiệu chỉnh xác suất. |
| Xây dựng luật rủi ro hủy | Decision Tree | 2 | decision_tree_20261227-134345-953861 | Chốt lại ngày 28/12 (gắn ngưỡng lá và hành động). |
| Dự báo số phòng có khách, mốc 7 ngày | Ridge Regression | 6 (+1 baseline) | ridge_20261227-134354-967554 | Chốt lại ngày 28/12 (sức chứa và biên an toàn). |
| Dự báo số phòng có khách, mốc 14 ngày | Ridge Regression | 6 (+1 baseline) | ridge_20261227-134355-701752 | Chốt lại ngày 28/12 (sức chứa và biên an toàn). |
| Dự báo số phòng có khách, mốc 30 ngày | Ridge Regression | 5 (+1 baseline) | ridge_20261227-134356-403390 | Chốt lại ngày 28/12 (sức chứa và biên an toàn). |
| Nhận diện đánh giá khẩn | Logistic Regression | 9 (+1 baseline) | logistic_20261227-135226-301162 | Chốt ngày 27/12; chọn ngưỡng khẩn 0,201584. |
| Phân loại cảm xúc | Softmax Regression | 8 (+1 baseline) | softmax_20261227-140326-220731 | Chốt ngày 27/12. |
| Dự đoán số sao | Lasso Regression | 6 (+1 baseline) | lasso_20261228-122152-009276 | Chạy lại ngày 28/12 (12:21–12:23), chốt lúc 13:19; thay bản 27/12 có MAE 0,4844. |

Đối chiếu hai đợt chốt ngày 27–28/12/2026. Trường source_run và chỉ số validation trong `models/final/*.json` khớp với tệp của lần chạy tương ứng trong models/runs. Nhật ký chốt trong models/logs ghi thời điểm chốt của từng mô hình. Khi tra cứu, cần phân biệt các giá trị còn lưu trong tài liệu ngày 27/12 với các giá trị trong tệp mô hình hiện hành.

Nhật ký docs/train_27122026.md ghi các lần chạy ngày 27/12 từ 13:37 đến 14:36. Bảng “Kết quả chốt” trong nhật ký này còn ghi thoi_diem_huy = 0,6963 và so_sao = 0,4844. Các giá trị tương ứng trong models/final hiện là 0,6985 và 0,4805.

Với thoi_diem_huy, nhóm chốt lại mô hình với max_depth = 12. Với so_sao, nhóm chốt lại từ lần chạy ngày 28/12. Lần chạy này có trong models/runs và models/logs nhưng chưa xuất hiện trong docs/validation_summary.md. Vì vậy, báo cáo và phụ lục dùng kết quả trong các tệp JSON của mô hình đã chốt.

Nhật ký lần chạy lại ngày 28/12 ghi nhận phiên bản Python 3.14.6. Sau đó, nhóm dùng Python 3.14.10 để chốt lại mô hình này, cùng phiên bản đã dùng để chốt các mô hình còn lại. Nhóm chỉ dùng tập train để ước lượng tham số của mô hình và bộ tiền xử lý đặc trưng, còn tập validation được dùng để so sánh, chọn cấu hình, hiệu chỉnh xác suất, chọn ngưỡng và tính biên an toàn. Báo cáo trình bày cả điểm trên tập train và tập validation, chưa công bố điểm trên tập test.
