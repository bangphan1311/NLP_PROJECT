# Kết quả LR-UL, LR-UL+WordNet+CCDB và RNN_ELMo trên VUA-18 All

Ba mô hình được đánh giá trên cùng **50.175 target test** của VUA-18 All-POS, gồm **6.243 metaphor** và **43.932 literal**. Precision, Recall và F1 được tính cho lớp metaphor (`label = 1`). Accuracy được tính trên toàn bộ target. Số liệu lấy từ một lượt chạy với **seed 4**.

## 1. Kết quả trên tập test

| Mô hình | Precision (%) | Recall (%) | F1 metaphor (%) | Accuracy (%) | Thời gian train + dev | Tham số trainable | Phần cứng |
|---|---:|---:|---:|---:|---:|---:|---|
| LR-UL | 45,91 | 83,93 | 59,35 | 85,70 | 1,10 giây | 10.101 | Intel Xeon CPU @ 2,00 GHz |
| LR-UL+WordNet+CCDB | 45,54 | **85,89** | 59,52 | 85,46 | 5,92 giây | 10.205 | Intel Xeon CPU @ 2,00 GHz |
| RNN_ELMo | **74,31** | 70,16 | **72,18** | **93,27** | 98,14 giây | 1.771.802 | NVIDIA Tesla T4 |

Với mỗi mô hình LR, thời gian trong bảng gồm huấn luyện và đánh giá trên dev cho cả ba giá trị `C`. Với RNN_ELMo, 98,14 giây là tổng thời gian huấn luyện BiLSTM và lớp phân loại trong 20 epoch trên Tesla T4, bao gồm đánh giá dev sau mỗi epoch. Đặc trưng LR và đầu vào GloVe/ELMo đã được chuẩn bị trước khi đo. Đánh giá test diễn ra sau khi kết thúc phép đo. [Kết quả đầy đủ và số đếm TP, FP, FN, TN](results/results.csv)

## 2. Chi tiết từng mô hình

### LR-UL

Logistic Regression dùng lemma của target, chuẩn hóa theo từ loại. Tập train có 10.100 đặc trưng. Trong ba giá trị `C` được thử (`0.1`, `1`, `10`), mô hình đạt F1 dev cao nhất **54,13%** tại `C = 0.1`.

Trên test, mô hình nhận diện đúng **5.240/6.243** target ẩn dụ, bỏ sót **1.003** và dự đoán nhầm **6.174** target literal thành metaphor. Số dự đoán dương sai nhiều hơn số dự đoán dương đúng, tương ứng với Precision **45,91%** và Recall **83,93%**. [Kết quả theo từng giá trị C](results/LR-UL_dev.json) · [Dự đoán từng target](results/LR-UL_test_predictions.tsv.gz)

### LR-UL+WordNet+CCDB

Mô hình thêm lớp ngữ nghĩa WordNet và đặc trưng chênh lệch độ cụ thể của từ (CCDB), nâng tổng số đặc trưng lên **10.204**. Các đặc trưng được tạo lại trên token của split AdMul. Trên test, **22.920** target có lớp WordNet và **3.352** target có đặc trưng CCDB. Toàn bộ **50.175** target đều được đánh giá. Cấu hình được chọn là `C = 1`, đạt **54,23% F1** trên dev.

Trên test, mô hình nhận diện đúng **5.362** target ẩn dụ, bỏ sót **881** và dự đoán nhầm **6.413** target literal thành metaphor. So với LR-UL, số ẩn dụ nhận diện đúng tăng **122** và số dương tính giả tăng **239**. F1 test tăng từ **59,35%** lên **59,52%** trong lượt chạy này. [Kết quả theo từng giá trị C](results/LR-UL-WN-CCDB_dev.json) · [Cấu hình và độ phủ CCDB](results/ccdb.json) · [Dự đoán từng target](results/LR-UL-WN-CCDB_test_predictions.tsv.gz)

### RNN_ELMo

Mô hình ghép GloVe **300 chiều** và ELMo **1.024 chiều** làm đầu vào cho BiLSTM có **150 đơn vị ẩn mỗi chiều**. Hai bộ embedding được giữ cố định. Trong 20 epoch, **epoch 16** đạt F1 dev cao nhất (**72,92%**) và được chọn để đánh giá test.

Trên test, mô hình nhận diện đúng **4.380** target ẩn dụ, bỏ sót **1.863** và dự đoán nhầm **1.514** target literal thành metaphor. Mô hình đạt **74,31% Precision**, **70,16% Recall** và **72,18% F1**. [Lịch sử 20 epoch](results/rnn_dev_history.json) · [Dự đoán từng target](results/RNN_ELMo_test_predictions.tsv.gz)

## 3. Giao thức đánh giá và tái lập

- **Dữ liệu.** Dùng ba file `train.tsv`, `val.tsv` và `test.tsv` trong thư mục `VUA_All` của AdMul, lần lượt có **116.622**, **38.628** và **50.175** target. SHA-256 của từng file nằm trong [inputs.json](results/inputs.json).
- **Chọn mô hình.** Huấn luyện trên train và chọn `C` hoặc epoch theo F1 của lớp metaphor trên dev. Cấu hình được chọn cho từng mô hình nằm trong [selection.json](results/selection.json).
- **Đầu ra.** Ba file dự đoán có cùng thứ tự dòng với `test.tsv`. Cột `admul_row_id` đánh số target từ 1. Hai cột `gold` và `pred` cho phép tính lại các chỉ số bằng cùng một script.
- **Chạy lại.** Mở notebook trên Kaggle, bật Internet để tải tài nguyên, chọn GPU để chạy RNN_ELMo rồi chọn **Run All**. [Notebook thực nghiệm](kaggle/nlp-vua18-traditional-and-rnn-baselines.ipynb) · [Cấu hình huấn luyện](results/config.json) · [Môi trường phần cứng và phần mềm](results/hardware.json)
