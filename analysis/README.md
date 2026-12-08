# PHÂN TÍCH SO SÁNH CHUNG TRÊN VUA-ALL

## 1. Phạm vi và mục tiêu

Thư mục `analysis/` chứa mã nguồn và kết quả phân tích phục vụ **Giai đoạn 2 – so sánh chung bảy mô hình** phát hiện ẩn dụ ở cấp độ từ trên cùng tập kiểm tra VUA-All.

Bảy hệ thống được so sánh:

- LR-UL
- LR-UL + WordNet + CCDB
- RNN_ELMo
- RNN_HG
- MelBERT
- RoPPT
- AdMul

Tập kiểm tra chung có **50.175 target instances**. Đơn vị đánh giá là từng vị trí từ đích; nhãn `1` là metaphor và nhãn `0` là non-metaphor.

Phân tích trong thư mục này độc lập với **Giai đoạn 1 – reproduction** của ba paper MelBERT, RoPPT và AdMul. RNN_HG chỉ thuộc phép so sánh chung ở Giai đoạn 2, không phải paper reproduction thứ tư.

Mục tiêu của pipeline:

1. Kiểm tra bảy file dự đoán có cùng tập target và có thể so sánh trực tiếp hay không.
2. Tính lại metric từ prediction files thay vì nhập số thủ công.
3. Khảo sát khác biệt hiệu quả theo POS và độ dài câu.
4. Xác định các target mà cả bảy mô hình cùng dự đoán sai.
5. Kiểm chứng những trường hợp lỗi chung với dữ liệu VUA-All nguồn, sau đó chọn mẫu phục vụ phân tích định tính.

Các script chỉ phân tích prediction đã lưu; **không huấn luyện lại mô hình và không yêu cầu GPU**.

## 2. Nguồn prediction của bảy mô hình

| Mô hình | File dự đoán |
|---|---|
| AdMul | `AdMul/comparison_results/predictions_test.csv` |
| MelBERT | `MelBERT/results/shared_vua_all/MelBERT_test_predictions.tsv.gz` |
| RoPPT | `RoPPT/results/shared_vua_all/RoPPT_test_predictions.tsv.gz` |
| RNN_HG | `RNN_HG/comparison_results/RNN_HG_test_predictions.tsv.gz` |
| LR-UL | `Traditional_and_Baselines/results/LR-UL_test_predictions.tsv.gz` |
| LR-UL + WordNet + CCDB | `Traditional_and_Baselines/results/LR-UL-WN-CCDB_test_predictions.tsv.gz` |
| RNN_ELMo | `Traditional_and_Baselines/results/RNN_ELMo_test_predictions.tsv.gz` |

Các trường cốt lõi: `admul_row_id`, `sentence`, `target_loc`, `pos`, `gold`, `pred`.

## 3. Căn chỉnh dữ liệu và quy ước ID

File AdMul sử dụng ID bắt đầu từ `0`; sáu file còn lại sử dụng ID bắt đầu từ `1`. Khi kiểm tra và so sánh, ID AdMul được chuẩn hóa sang hệ thống ID chung từ `1` đến `50.175`.

ID này định danh **target instance**, không phải câu. Việc căn chỉnh giữa các mô hình dựa trên ID đã chuẩn hóa và kiểm tra chéo các trường `sentence`, `target_loc`, `pos`, `gold`.

Không dùng riêng `sentence + target_loc` làm khóa ghép vì tổ hợp này có thể trùng lặp. Cũng không tự suy ra target word từ prediction file nếu chưa đối chiếu quy ước tokenization và vị trí target của dữ liệu nguồn.

Ở bước kiểm chứng/làm giàu tại Mục 5, target word chỉ được trích xuất sau khi đối chiếu từng bản ghi prediction với file VUA-All test nguồn.

## 4. Phân tích định lượng trên shared benchmark

### 4.1. `validate_shared_predictions.py`

**Mục đích:** xác minh bảy prediction files thuộc cùng một tập đánh giá và có thể so sánh trực tiếp.

Kiểm tra file tồn tại, số lượng 50.175 target, ID duy nhất/hợp lệ, nhãn nhị phân và sự nhất quán của `sentence`, `target_loc`, `pos`, `gold` giữa các mô hình.

**Output:** `outputs/validation_report.json`

### 4.2. `compute_metrics.py`

**Mục đích:** tính lại kết quả đánh giá từ prediction files.

Các chỉ số gồm Precision, Recall, F1-score, Accuracy và confusion matrix (TP, FP, FN, TN). Lớp dương là metaphor (`1`).

**Output:** `outputs/metrics.json`

### 4.3. `analyze_pos.py`

**Mục đích:** khảo sát hiệu quả theo từng từ loại (POS).

Kết quả gồm số target, số gold metaphor, số dự đoán metaphor, Precision, Recall và F1-score theo từng mô hình và POS. Các POS có ít mẫu positive cần được diễn giải thận trọng. F1 bằng 0 khi POS không có gold positive không đồng nghĩa mô hình thất bại trên một nhóm metaphor có dữ liệu đánh giá.

**Output:** `outputs/metrics_by_pos.csv`

### 4.4. `analyze_common_errors.py`

**Mục đích:** xác định các target mà cả bảy mô hình đều dự đoán sai và thống kê theo POS.

- **Shared false negatives (FN):** `gold = 1`, cả bảy mô hình đều dự đoán `0`.
- **Shared false positives (FP):** `gold = 0`, cả bảy mô hình đều dự đoán `1`.

Số lượng lỗi chung là cơ sở chọn trường hợp xem xét sâu hơn; riêng số lượng này không chứng minh nguyên nhân ngôn ngữ học hay giới hạn kiến trúc.

**Outputs:**
- `outputs/common_errors.csv`
- `outputs/common_errors_by_pos.csv`

### 4.5. `analyze_sentence_length.py`

**Mục đích:** kiểm tra mô tả xem chênh lệch giữa MelBERT và RoPPT có thay đổi theo độ dài câu hay không.

Độ dài được tính bằng số đơn vị phân tách bởi khoảng trắng trong `sentence`:

- Ngắn: dưới 20 đơn vị.
- Trung bình: từ 20 đến 40 đơn vị, bao gồm hai mốc.
- Dài: trên 40 đơn vị.

Script tính metric/confusion matrix theo nhóm và đếm trường hợp chỉ MelBERT đúng, chỉ RoPPT đúng, cả hai cùng đúng và cả hai cùng sai. Đây là phân tích mô tả ở cấp target instance, không phải số subword token và không phải kiểm định ý nghĩa thống kê. Một câu chứa nhiều target đóng góp nhiều quan sát.

**Output:** `outputs/sentence_length.csv`

## 5. Kiểm chứng và làm giàu 649 lỗi chung

### 5.1. `verify_and_enrich_common_errors.py`

**Mục đích:** kiểm tra các lỗi chung trên prediction files với dữ liệu VUA-All test nguồn, sau đó bổ sung thông tin cần cho phân tích ngôn ngữ học.

Nguồn đối chiếu là file `data/VUA_All/test.tsv` trong gói dữ liệu AdMul được công bố cùng repository chính thức: <https://github.com/SilasTHU/AdMul>.

Trong lần chạy hiện tại, file nguồn được giải nén tại:

`admul_data_source/data/VUA_All/test.tsv`

Đây là dữ liệu đầu vào cục bộ, **không mặc định commit toàn bộ gói dữ liệu lên repository**. Người tái lập cần lấy dữ liệu từ nguồn chính thức và đặt file đúng vị trí script đang cấu hình; nếu dùng vị trí khác, cập nhật đường dẫn đầu vào trong script. Nên giữ lại nguồn tải và SHA-256 để kiểm tra đúng phiên bản dữ liệu.

Script đối chiếu 50.175 bản ghi của từng mô hình với nguồn, gồm câu, vị trí target, POS và gold label; chuẩn hóa quy ước ID trước khi kiểm tra. Sau khi đối chiếu, script bổ sung target word, lemma và ngữ cảnh lân cận, rồi xác định lại giao lỗi của bảy mô hình.

Kết quả đã xác minh trong lần chạy hiện tại:

- 50.175/50.175 target được đối chiếu cho từng mô hình.
- 649 target là lỗi chung của cả bảy mô hình.
- 333 shared false negatives.
- 316 shared false positives.

Các con số này mô tả tập prediction và dữ liệu nguồn đã kiểm tra; chúng không tự giải thích tại sao mô hình sai.

**Outputs:**
- `outputs/common_errors_verified.csv`: 649 trường hợp đã xác minh, có target word, lemma, POS, gold, câu, ngữ cảnh và dự đoán của các mô hình.
- `outputs/common_errors_verified_by_pos.csv`: thống kê lỗi đã xác minh theo POS.
- `outputs/common_errors_verification.json`: thông tin xác minh nguồn dữ liệu và SHA-256.

### 5.2. `select_qualitative_examples.py`

**Mục đích:** chọn mẫu nhỏ có chủ đích từ 649 lỗi chung để phục vụ phân tích định tính.

Mẫu hiện tại gồm 24 trường hợp, được chọn theo nhóm lỗi và POS với random seed `20261208`; các câu trùng sau chuẩn hóa được hạn chế trong mẫu. Đây là mẫu phân tầng phục vụ khảo sát, **không phải mẫu ngẫu nhiên đại diện thống kê cho toàn bộ 649 lỗi**.

**Output:** `outputs/qualitative_review_sample.csv`

### 5.3. `QUALITATIVE_ERROR_ANALYSIS.md`

Tài liệu này diễn giải các trường hợp trong mẫu, xem xét ngữ cảnh và những hiện tượng ngôn ngữ có thể liên quan đến lỗi mô hình. MIPVU được dùng làm cơ sở tham khảo khi xem xét nghĩa trong ngữ cảnh, nghĩa cơ bản và lexical unit.

Đây là **phân tích định tính có tham khảo MIPVU**, không phải một đợt tái chú giải chính thức toàn bộ 24 trường hợp hoặc toàn bộ VUA-All. Tài liệu không thay đổi gold labels. Những trường hợp thiếu ngữ cảnh hoặc còn nghi vấn về ranh giới lexical unit cần được mô tả thận trọng; không kết luận nhãn gold sai chỉ dựa trên diễn giải của người viết.

## 6. Cách tái lập

Chạy các lệnh tại thư mục gốc repository bằng môi trường Python của dự án:

```powershell
# Phân tích shared benchmark
.\.venv\Scripts\python.exe analysis\validate_shared_predictions.py
.\.venv\Scripts\python.exe analysis\compute_metrics.py
.\.venv\Scripts\python.exe analysis\analyze_pos.py
.\.venv\Scripts\python.exe analysis\analyze_common_errors.py
.\.venv\Scripts\python.exe analysis\analyze_sentence_length.py

# Đối chiếu lỗi chung với VUA-All test nguồn
.\.venv\Scripts\python.exe analysis\verify_and_enrich_common_errors.py

# Chọn mẫu 24 trường hợp từ dữ liệu lỗi đã xác minh
.\.venv\Scripts\python.exe analysis\select_qualitative_examples.py
```

Các script sử dụng `pandas` cùng thư viện chuẩn của Python; không cần tải hoặc huấn luyện model. Riêng `verify_and_enrich_common_errors.py` cần file VUA-All test nguồn như Mục 5.1. Chạy theo thứ tự trên để output đầu vào cho bước tiếp theo đã tồn tại.

## 7. Những phân tích chưa đưa vào bộ kết quả chính

Các phân tích sau chưa được đưa vào pipeline hiện tại vì chưa có đủ dữ liệu hoặc quy trình có thể tái lập để bảo vệ kết luận:

- **Paired bootstrap:** chưa có sentence ID ổn định đã xác minh để lấy mẫu theo cụm câu mà không gộp nhầm câu trùng nội dung.
- **PairScore:** chưa khôi phục đầy đủ mapping lemma–POS và quy trình tạo nhóm để tái lập phép đo.
- **Majority-label:** chưa có mapping lemma–POS và nhãn train đầy đủ được đóng gói cùng script để xác định nhóm thuận/ngược nhãn đa số.

Không sử dụng các con số chưa tái lập được từ những phân tích này như kết quả chính thức trong báo cáo.

## 8. Nguyên tắc diễn giải và giới hạn

- Kết quả so sánh chung chỉ áp dụng cho bảy mô hình trên cùng 50.175 target instances của VUA-All test.
- Không trộn kết quả Phase 1 reproduction với kết quả Phase 2 shared benchmark.
- F1 không nên được diễn giải riêng lẻ mà không xem Precision, Recall và phân bố FP/FN.
- Kết quả theo POS cần được đọc cùng số lượng mẫu và số gold metaphor của từng POS.
- Phân tích theo độ dài câu là mô tả, không chứng minh độ dài gây ra khác biệt hiệu quả.
- 649 lỗi chung không chứng minh bảy mô hình mắc cùng một lỗi nhận thức hoặc cùng một lỗi kiến trúc.
- 24 ví dụ là mẫu định tính có chủ đích; không suy rộng tần suất hiện tượng từ mẫu này ra toàn bộ test.
- Không sửa hoặc tuyên bố gold label sai chỉ dựa trên diễn giải. Trường hợp mơ hồ cần được ghi nhận là giới hạn hoặc trường hợp cần kiểm tra thêm.
