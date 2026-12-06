# AdMul VUA All — dự đoán và phân tích lỗi

Inference lại **checkpoint epoch 8**, chọn bằng F1 dev cao nhất **78,42%**, từ lần train 8 epoch, seed 4. Không huấn luyện lại. Kết quả gồm đủ **50.175 target** theo đúng thứ tự `VUA_All/test.tsv`. Nhãn dương là ẩn dụ (`1`); P/R/F1 là binary metric cho lớp này, Accuracy tính trên toàn tập.

## Kết quả tính lại từ CSV

| Precision (%) | Recall (%) | F1 (%) | Accuracy (%) | TP | FP | FN | TN |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 77,93 | 78,52 | 78,23 | 94,56 | 4.902 | 1.388 | 1.341 | 42.544 |

Metric được tính lại từ `gold` và `pred`, khớp kết quả test của epoch 8 trong lịch sử train với sai số dưới `1e-12`. Mỗi dòng cũng đã đối chiếu với câu, vị trí, POS và nhãn của test TSV gốc. Đây là một seed; chưa có khoảng tin cậy hay kiểm định ý nghĩa thống kê. Runner train có chấm test mỗi epoch nhưng chỉ dùng F1 dev để chọn checkpoint.

## Các file

| File | Nội dung |
|---|---|
| [predictions_test.csv](predictions_test.csv) | Dự đoán đầy đủ, UTF-8 BOM, 50.175 dòng dữ liệu, đúng 6 cột |
| [metrics.json](metrics.json) | P/R/F1/Accuracy thang 0–1 từ CSV, checkpoint và SHA-256 |
| [metrics_by_pos.csv](metrics_by_pos.csv) | ALL và mọi POS, số TP/FP/FN/TN và metric thang 0–1 |
| [error_analysis.md](error_analysis.md) | Phân tích 15 FP + 15 FN và thống kê lỗi toàn tập |
| [errors_30_sample.csv](errors_30_sample.csv) | Câu đầy đủ, target, nhãn, loại lỗi và nhận xét cho 30 mẫu |
| [sampling_manifest.json](sampling_manifest.json) | Seed 42, quy trình lấy mẫu và ID được chọn |
| [verification.json](verification.json) | Đối chiếu dữ liệu gốc, metric và các file dự đoán của nhóm |
| [source.json](source.json) | Nguồn Output, seed, config, runtime và cách chọn epoch |
| [training_timing.csv](training_timing.csv), [timing.json](timing.json) | Thời gian từng epoch và tổng, có định nghĩa phạm vi đo |
| [training_timing.log](training_timing.log), [training_history.json](training_history.json) | 8 dòng Timing trích nguyên giá trị từ console và lịch sử epoch |
| [inference.log](inference.log), [evaluate_vua_all_used.py](evaluate_vua_all_used.py) | Log inference và snapshot evaluator đã chạy trên Kaggle |
| [verify_results.py](verify_results.py) | Kiểm tra CSV, metric, mẫu lỗi, POS và timing bằng Python stdlib |

Schema của CSV là `admul_row_id, sentence, target_loc, pos, gold, pred`. ID dòng **0–50174**, không phải ID câu; `target_loc` cũng bắt đầu từ 0. Không chuẩn hóa hoặc sửa lỗi mã hóa trong câu gốc. Các trường chứa dấu phẩy, dấu nháy hay xuống dòng phải được đọc bằng CSV parser, không đếm dòng bằng cách tách newline.

## Thời gian và phần cứng

| Phạm vi đo | Giây | Giờ |
|---|---:|---:|
| Vòng lặp huấn luyện, cộng 8 dòng `Timing:` | 123.946,09 | **34,43** |
| Tổng epoch gồm train + dev/test/BSD-test, cộng `history[].seconds` | 131.833,34 | **36,62** |
| Phần chênh lệch | 7.887,25 | 2,19 |

`Timing:` được đo bên trong `train()` từ trước vòng lặp batch đến sau vòng lặp; gồm lấy batch, chuyển dữ liệu lên GPU, forward, backward và cập nhật optimizer/scheduler. Nó không gồm các lượt đánh giá chạy sau `train()`. Đây là thời gian thực của vòng lặp, không phải phép đo riêng thời gian GPU kernel.

Phần chênh lệch **2,19 giờ gồm đánh giá và chi phí phụ trong epoch**, không được gọi là thời gian đánh giá thuần. Không có phép đo tách riêng từng lượt dev/test/BSD-test. Các tổng trên chỉ tính 8 epoch hoàn tất, chưa tính preprocessing, khởi tạo model, lưu checkpoint, thiết lập/chờ phiên hay epoch dở bị chạy lại.

Phần cứng: **1 Tesla T4**; **184.429.834 tham số**. Môi trường train: Python 3.10.14, PyTorch 1.13.1+cu116, CUDA 11.6, Transformers 4.18.0, NumPy 1.21.3. FP32, gradient checkpointing, batch 64, max length 150. Peak VRAM chưa được ghi cho lượt VUA All này. Không so sánh tốc độ trực tiếp với model khác khi phạm vi đo, preprocessing hoặc lịch đánh giá khác nhau.

## Kiểm tra lại

Từ thư mục gốc repo, không cần torch hay GPU:

```bash
python AdMul/comparison_results/verify_results.py
```

Nếu có dữ liệu test gốc, kiểm tra thêm hash và mọi target:

```bash
python AdMul/comparison_results/verify_results.py --test-tsv /path/to/VUA_All/test.tsv
```

Muốn tạo lại dự đoán: import [notebook đánh giá](../AdMul_VUA_All_Evaluation.ipynb) vào Kaggle, bật GPU T4 và Internet, gắn toàn bộ Output train `AdMulPaper` có `run/epochs/epoch_08.pt`, `features.pt`, `identity.json`, `history.json`, `src`, dữ liệu và pretrained. Chọn Save & Run All. Output ở `/kaggle/working/AdMul/comparison_results/`. Evaluator kiểm tra hash, checkpoint và metric; không train lại. Không đưa checkpoint hoặc dữ liệu pretrained vào repo.

## Đối chiếu dữ liệu của nhóm

SHA-256 train/dev/test đã lưu trong `verification.json`; số target tương ứng là **116.622 / 38.628 / 50.175**. Đã đối chiếu trực tiếp với dự đoán LR-UL và MelBERT theo giao thức chung tại phiên bản repo `22d2703`: khớp 50.175/50.175 dòng ở `sentence`, `target_loc`, `pos`, `gold` sau khi chuẩn hóa ID.

**Chú ý ghép dữ liệu:** các file LR-UL và MelBERT đã kiểm tra dùng ID **1–50175**, còn CSV AdMul dùng **0–50174**. Phải trừ 1 khỏi ID bên kia hoặc cộng 1 vào ID AdMul trước khi join, rồi xác nhận nội dung target. Không join trực tiếp hai cột ID chưa chuẩn hóa. Các file dự đoán gốc được giữ nguyên.

Việc khớp target không chứng minh các model có chi phí đo tương đương hoặc cùng mọi điều kiện huấn luyện; phần này không tạo bảng xếp hạng mới.

Nguồn inference: [Kaggle vua-all](https://www.kaggle.com/code/lminhhinlminhhin/vua-all), tải ngày **06/12/2026**, múi giờ Asia/Saigon. Ngày tải không phải ngày train; số version Output chưa được ghi nhận. Nguồn thuật toán và tái lập: [AdMul README](../README.md), [kết quả huấn luyện gốc](../results/commit3/README.md).
