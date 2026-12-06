# AdMul — VUA All results & error analysis

## Test metrics (best-dev checkpoint, full test set)

| Kết quả | Precision | Recall | F1 | Accuracy |
|---|---:|---:|---:|---:|
| **Nhóm tái lập** | 77.93 | 78.52 | **78.23** | 94.56 |
| AdMul (paper, VUA All) | 78.4 | 79.5 | 79.0 | 94.7 |
| Chênh lệch (điểm phần trăm) | -0.47 | -0.98 | -0.77 | -0.14 |

Đơn vị: %. Precision, Recall và F1 tính cho lớp ẩn dụ (`label=1`). Nguồn paper: [Bảng 4, trang 1489](https://aclanthology.org/2023.findings-acl.96.pdf).

Huấn luyện đủ 8 epoch, seed 4; chọn **epoch 8 theo dev F1 cao nhất: 78.42%**. Backbone DeBERTa-v3-base, batch 64, learning rate 3e-5, max length 150, GPU Tesla T4. Runner có đánh giá test mỗi epoch, nhưng tiêu chí chọn checkpoint chỉ dùng dev F1.

F1 thấp hơn paper khoảng **0.77 điểm phần trăm**, với mức giảm recall lớn hơn precision. Chưa có thực nghiệm đối chứng hoặc nhiều seed để xác định nguyên nhân chênh lệch.

## Confusion matrix

Test có **50,175 target token**: 43,932 không ẩn dụ và 6,243 ẩn dụ.

| Nhãn thật | Dự đoán không ẩn dụ (0) | Dự đoán ẩn dụ (1) |
|---|---:|---:|
| Không ẩn dụ (0) | TN = 42,544 | FP = 1,388 |
| Ẩn dụ (1) | FN = 1,341 | TP = 4,902 |

Ma trận hiện đã được tính trực tiếp từ [CSV dự đoán đủ 50.175 target](../comparison_results/predictions_test.csv)
và khớp lịch sử epoch 8 với sai số dưới 1e-12. Xem [kiểm tra đối chiếu](../comparison_results/verification.json).

## False Positives (predicted metaphor, gold literal)

**1,388 FP**, chiếm **50.86% tổng lỗi**. Có **3.16% mẫu không ẩn dụ** bị dự đoán nhầm thành ẩn dụ; trong 6,290 dự đoán ẩn dụ, **22.07% là báo nhầm**. Hai tỷ lệ có mẫu số khác nhau, lần lượt là toàn bộ mẫu âm và toàn bộ dự đoán dương.

Trọng số lớp MD `[1, 4]` ưu tiên lỗi trên lớp ẩn dụ trong hàm mất mát. Đây là yếu tố nên kiểm tra khi phân tích đánh đổi precision–recall; chưa có ablation để kết luận nó gây ra các FP hiện tại.

## False Negatives (missed metaphors)

**1,341 FN**, chiếm **49.14% tổng lỗi**. Mô hình bỏ sót **21.48% số ẩn dụ thật**, tương đương khoảng một phần năm lớp dương.

Ở epoch 5, test recall đạt 83.26% nhưng precision chỉ 72.05%; đến epoch 8, precision tăng lên 77.93% và recall giảm còn 78.52%, trong khi F1 tăng từ 77.25% lên 78.23%. Kết quả cho thấy cần xét đồng thời precision và recall, thay vì chỉ ưu tiên phát hiện nhiều ẩn dụ hơn. Các điểm test này được mô tả hồi cứu, không dùng để chọn checkpoint.

## Nhận xét và các nhóm lỗi cần kiểm tra

- **Mất cân bằng nhãn:** 87.56% test là không ẩn dụ. Baseline luôn dự đoán 0 đã có Accuracy 87.56% nhưng F1 lớp ẩn dụ bằng 0. Vì vậy Accuracy 94.56% cần được đọc cùng F1 78.23% và tỷ lệ bỏ sót 21.48%.
- **Ngữ cảnh bị cắt:** `data_process.py` cắt chuỗi đầu vào ở 150 token. Cần kiểm tra các lỗi ở câu dài và vị trí từ mục tiêu trong phần ngữ cảnh còn lại; chưa đo được số lỗi liên quan đến việc cắt chuỗi.
- **Vị trí từ mục tiêu:** đầu vào dùng `lemma + sentence`; `target_loc` được đọc nhưng không được dùng để đánh dấu vị trí. Cần kiểm tra câu có nhiều lần xuất hiện cùng từ, đặc biệt khi các lần xuất hiện mang nghĩa khác nhau.
- **POS và nghĩa theo ngữ cảnh:** cần thống kê riêng FP/FN theo từ loại và đọc ví dụ trước khi kết luận model thường sai ở động từ, danh từ, giới từ hay các cách dùng đa nghĩa.

Hai nhóm lỗi FP/FN gần cân bằng về số lượng, nhưng tỷ lệ bỏ sót trên lớp ẩn dụ vẫn cao. Các nguyên nhân ngôn ngữ nêu trên là hướng kiểm chứng, chưa phải kết luận từ mẫu lỗi thực tế.

## Ví dụ FP/FN và kiểm tra file dự đoán

Đã inference lại checkpoint `epoch_08.pt`, không train lại. File CSV có đúng 6 cột
`admul_row_id, sentence, target_loc, pos, gold, pred`; ID liên tục 0–50174 và mọi target
khớp `VUA_All/test.tsv` gốc. Đã lấy **15 FP + 15 FN bằng seed 42**, giữ nguyên nhãn và câu nguồn.

- [Phân tích đầy đủ từng trường hợp và thống kê theo POS](../comparison_results/error_analysis.md).
- [30 mẫu có câu đầy đủ và nhận xét](../comparison_results/errors_30_sample.csv).
- [Quy trình lấy mẫu và ID](../comparison_results/sampling_manifest.json).
- [README, timing và lệnh kiểm tra lại](../comparison_results/README.md).

Các nhận xét là cách đọc định tính từ ngữ cảnh, không phải bằng chứng về cơ chế suy luận của model.
Một số gold khó diễn giải từ riêng câu được đánh dấu cần đối chiếu chú giải, không tự sửa nhãn.

## Tệp minh chứng

- [Kết quả cuối](commit3/result.json), [lịch sử 8 epoch](commit3/history.json), [cấu hình](commit3/config.yaml).
- [Số mẫu, phân bố nhãn và hash dữ liệu](commit1/data_check.json).
- [Kiểm tra lịch sử](commit3/verification.json): đối chiếu log/JSON của lần train.
- [Kiểm tra inference và CSV mới](../comparison_results/verification.json): đối chiếu dữ liệu từng dòng và tính lại metric.

Các bản tái lập MelBERT/RoPPT cũ dùng 43.947 target. Với kết quả giao thức chung mới,
đã đối chiếu 50.175 target AdMul với MelBERT và LR-UL. Cần chuẩn hóa ID (AdMul từ 0,
hai file kia từ 1) trước khi ghép. Việc khớp target không thay thế việc thống nhất mọi giao thức
hoặc phạm vi đo thời gian giữa các mô hình.
