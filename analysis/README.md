
# PHÂN TÍCH SO SÁNH CHUNG TRÊN VUA-ALL

## 1. Mục đích

Thư mục này chứa các script và kết quả phân tích phục vụ Giai đoạn 2
(so sánh chung bảy mô hình phát hiện ẩn dụ).

Mục tiêu là đánh giá bảy mô hình trên cùng tập kiểm tra VUA-All,
gồm 50.175 vị trí từ đích (target instances).

Phần phân tích này độc lập với Giai đoạn 1 (tái lập ba bài báo
MelBERT, RoPPT và AdMul trên các bộ dữ liệu và giao thức tương ứng).

Đơn vị đánh giá trong Giai đoạn 2 là từng target instance.
Nhãn 1 biểu thị ẩn dụ (metaphor), nhãn 0 biểu thị không ẩn dụ
(non-metaphor).

## 2. Nguồn dữ liệu dự đoán

Bảy file dự đoán được sử dụng:

| Mô hình            | Đường dẫn file dự đoán                                                    |
| ------------------ | ------------------------------------------------------------------------- |
| AdMul              | `AdMul/comparison_results/predictions_test.csv`                           |
| MelBERT            | `MelBERT/results/shared_vua_all/MelBERT_test_predictions.tsv.gz`          |
| RoPPT              | `RoPPT/results/shared_vua_all/RoPPT_test_predictions.tsv.gz`              |
| RNN_HG             | `RNN_HG/comparison_results/RNN_HG_test_predictions.tsv.gz`                |
| LR-UL              | `Traditional_and_Baselines/results/LR-UL_test_predictions.tsv.gz`         |
| LR-UL+WordNet+CCDB | `Traditional_and_Baselines/results/LR-UL-WN-CCDB_test_predictions.tsv.gz` |
| RNN_ELMo           | `Traditional_and_Baselines/results/RNN_ELMo_test_predictions.tsv.gz`      |

Các trường dữ liệu chính trong file dự đoán:

- `admul_row_id`: mã định danh của target instance.
- `sentence`: câu chứa target.
- `target_loc`: vị trí target theo quy ước của dữ liệu nguồn.
- `pos`: từ loại của target.
- `gold`: nhãn thực tế.
- `pred`: nhãn dự đoán của mô hình.

## 3. Căn chỉnh dữ liệu và quy ước ID

File dự đoán của AdMul sử dụng `admul_row_id` bắt đầu từ 0.
Sáu mô hình còn lại sử dụng ID bắt đầu từ 1.

Trong quá trình phân tích, ID của AdMul được chuẩn hóa sang
hệ thống ID chung từ 1 đến 50.175.

Đây là ID của từng target instance, không phải ID của câu.

Việc căn chỉnh giữa các mô hình được kiểm tra dựa trên ID đã chuẩn hóa
và các trường dữ liệu chung:

- `sentence`
- `target_loc`
- `pos`
- `gold`

Không sử dụng riêng tổ hợp `sentence + target_loc` làm khóa ghép,
vì các giá trị này có thể xuất hiện trùng lặp trong dữ liệu.

`target_loc` được giữ nguyên theo file dự đoán. Không tự xác định
từ đích bằng cách lấy `sentence.split()[target_loc]`, bởi cách đánh
chỉ số token trong dữ liệu nguồn cần được xác minh trước.

## 4. Các script phân tích

### 4.1. validate_shared_predictions.py

**Mục đích:** Kiểm tra tính nhất quán và khả năng so sánh của bảy file
dự đoán.

Các nội dung kiểm tra:

- Bảy file dự đoán có tồn tại hay không.
- Mỗi mô hình có đúng 50.175 target hay không.
- ID có duy nhất và nằm trong phạm vi hợp lệ hay không.
- Nhãn gold và pred có thuộc tập giá trị nhị phân {0, 1} hay không.
- Các trường sentence, target_loc, pos và gold có căn chỉnh giữa
  các mô hình hay không.

**File kết quả:** `outputs/validation_report.json`

### 4.2. compute_metrics.py

**Mục đích:** Tính lại các chỉ số đánh giá từ dự đoán gốc của từng mô hình.

Các chỉ số:

- Precision
- Recall
- F1-score
- Accuracy
- TP, FP, FN, TN
- Số lượng và tỷ lệ target được dự đoán là ẩn dụ

Lớp dương (positive class) là lớp ẩn dụ, có nhãn 1.

**File kết quả:** `outputs/metrics.json`

### 4.3. analyze_pos.py

**Mục đích:** Phân tích hiệu quả của các mô hình theo từng từ loại
(Part of Speech - POS).

Các chỉ số được tính cho từng mô hình và từng POS:

- Số lượng target.
- Số lượng target được gán nhãn ẩn dụ trong gold.
- Số lượng target được mô hình dự đoán là ẩn dụ.
- Precision, Recall và F1-score.

Các POS có rất ít mẫu ẩn dụ cần được diễn giải thận trọng.
F1 bằng 0 ở POS không có mẫu ẩn dụ trong gold không có nghĩa là
mô hình thất bại trong việc nhận diện ẩn dụ ở POS đó.

**File kết quả:** `outputs/metrics_by_pos.csv`

### 4.4. analyze_common_errors.py

**Mục đích:** Xác định các target mà cả bảy mô hình đều dự đoán sai,
qua đó tìm cơ sở cho phân tích lỗi định tính.

Hai loại lỗi chung được phân biệt:

- Bỏ sót ẩn dụ (shared false negatives): gold = 1 nhưng cả bảy
  mô hình đều dự đoán 0.
- Nhận nhầm ẩn dụ (shared false positives): gold = 0 nhưng cả bảy
  mô hình đều dự đoán 1.

Script cũng thống kê số lượng lỗi chung theo từng POS và tỷ lệ lỗi
trên tổng số target của POS đó.

**File kết quả:**

- `outputs/common_errors.csv`
- `outputs/common_errors_by_pos.csv`

Các trường hợp này là cơ sở để lựa chọn ví dụ phân tích ngôn ngữ học.
Bản thân dự đoán của mô hình chưa đủ để xác định nguyên nhân gây lỗi.
Việc giải thích cần đối chiếu từ đích, ngữ cảnh và quy tắc chú giải
của bộ dữ liệu.

### 4.5. analyze_sentence_length.py

**Mục đích:** Kiểm tra xem chênh lệch hiệu quả giữa MelBERT và RoPPT
có thay đổi theo độ dài câu hay không.

Ba nhóm độ dài được sử dụng:

- Ngắn: dưới 20 đơn vị phân tách bằng khoảng trắng.
- Trung bình: từ 20 đến 40 đơn vị, bao gồm cả hai mốc.
- Dài: trên 40 đơn vị.

Script tính các chỉ số Precision, Recall, F1, Accuracy và confusion
matrix cho từng mô hình trong mỗi nhóm. Đồng thời, script thống kê
các trường hợp chỉ MelBERT đúng, chỉ RoPPT đúng, cả hai cùng đúng
và cả hai cùng sai.

Độ dài câu được tính bằng cách tách chuỗi `sentence` theo khoảng trắng.
Đây không phải số subword token sau khi đưa câu vào Transformer.

Đơn vị đánh giá vẫn là target instance. Vì vậy, một câu có nhiều target
sẽ đóng góp nhiều quan sát vào nhóm độ dài tương ứng.

Đây là phân tích mô tả, không phải kiểm định ý nghĩa thống kê.

**File kết quả:** `outputs/sentence_length.csv`

## 5. Cách chạy lại toàn bộ phân tích

Thực hiện các lệnh sau tại thư mục gốc của repository bằng môi trường
Python đã thiết lập:

```powershell
.\.venv\Scripts\python.exe analysis\validate_shared_predictions.py
.\.venv\Scripts\python.exe analysis\compute_metrics.py
.\.venv\Scripts\python.exe analysis\analyze_pos.py
.\.venv\Scripts\python.exe analysis\analyze_common_errors.py
.\.venv\Scripts\python.exe analysis\analyze_sentence_length.py
```

Thư viện cần thiết: `pandas`.

Các script đọc những file dự đoán đã được lưu sẵn. Chúng không huấn luyện
lại mô hình và không yêu cầu GPU.

## 6. Các phân tích không đưa vào phạm vi hiện tại

Ba phân tích dưới đây chưa được đưa vào bộ phân tích chính vì chưa có
đủ dữ liệu và bằng chứng để bảo đảm khả năng tái lập.

### Paired bootstrap

Chưa thực hiện vì các file dự đoán hiện tại chưa có sentence_id ổn định
đã được xác minh. `admul_row_id` là ID target instance, không thể dùng
thay cho ID câu khi lấy mẫu theo cụm câu.

### PairScore

Chưa thực hiện vì file dự đoán chưa có lemma và chưa khôi phục được
quy trình lemmatization có thể kiểm chứng. Việc nhóm theo lemma và POS
cần có dữ liệu nguồn cùng quy tắc xử lý nhất quán.

### Majority-label

Chưa thực hiện vì chưa có đầy đủ dữ liệu train và mapping lemma-POS
được xác minh để xác định nhãn đa số.

Các phân tích này chỉ nên được bổ sung khi đã có dữ liệu nguồn,
định nghĩa phương pháp và mã nguồn đủ khả năng tái lập.

## 7. Giới hạn và nguyên tắc diễn giải

- Mọi kết quả so sánh chung chỉ áp dụng cho bảy mô hình trên cùng
  tập kiểm tra VUA-All với 50.175 target.
- Các kết quả theo POS cần được diễn giải cùng số lượng mẫu và số
  lượng metaphor thực tế của từng POS.
- Số lượng lỗi chung không tự chứng minh nguyên nhân ngôn ngữ học
  hoặc hạn chế kiến trúc của mô hình.
- Kết quả theo độ dài câu là kết quả mô tả, không chứng minh độ dài
  câu là nguyên nhân tạo ra chênh lệch hiệu quả.
- Việc xác định từ đích để phân tích định tính phải tuân theo quy ước
  tokenization và vị trí target của dữ liệu VUA gốc.

Nguyên tắc chung: ưu tiên những phân tích có dữ liệu nguồn rõ ràng,
định nghĩa có thể bảo vệ và kết quả có ý nghĩa đối với câu hỏi nghiên cứu.
Không bổ sung chỉ số chỉ nhằm tăng số lượng bảng trong báo cáo.
'@ | Set-Content -Path .\analysis\README.md -Encoding UTF8

Write-Host "Da cap nhat README tieng Viet: analysis\README.md" -ForegroundColor Green
