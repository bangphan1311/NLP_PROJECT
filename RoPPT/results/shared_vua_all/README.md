# RoPPT trên VUA-18 All-POS (Giao thức so sánh chung của nhóm)

Thực nghiệm chạy **RoPPT** (`roberta-base` + `MELBERT_GAT`, `seed = 4`) trên đúng ba file `VUA_All` của AdMul (**116.622 train / 38.628 dev / 50.175 test**), chọn checkpoint hoàn toàn bằng **Binary F1 lớp metaphor trên dev (`val.tsv`)**, và xuất đủ **50.175 dự đoán** theo đúng thứ tự `test.tsv` để chấm bằng script chung của nhóm.

## 1. Kết quả trên tập test (`VUA_All`, 50.175 target)

| Chỉ số | Giá trị |
| :--- | ---: |
| **Precision (metaphor)** | **79,89%** |
| **Recall (metaphor)** | **75,27%** |
| **F1 (metaphor)** | **77,51%** |
| **Accuracy (toàn tập)** | **94,57%** |
| **Best Dev F1 (Epoch 3)** | **77,76%** |
| **Confusion Matrix (TP / FP / FN / TN)** | **4.699 / 1.183 / 1.544 / 42.749** |
| **Thời gian train + chấm dev** | **7.234,0 giây** (~2,01 giờ) |
| **Số tham số trainable** | **127.049.474** (127,05 triệu) |
| **Phần cứng** | **NVIDIA Tesla T4** (1 GPU) |

## 2. So sánh trực tiếp trên cùng 50.175 target test (`VUA_All`)

| Mô hình | Precision (%) | Recall (%) | F1 metaphor (%) | Accuracy (%) | Thời gian train + dev | Tham số trainable | Phần cứng |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| LR-UL | 45,91 | 83,93 | 59,35 | 85,70 | 1,10 giây | 10.101 | Intel Xeon CPU |
| LR-UL+WordNet+CCDB | 45,54 | **85,89** | 59,52 | 85,46 | 5,92 giây | 10.205 | Intel Xeon CPU |
| RNN_ELMo | 74,31 | 70,16 | 72,18 | 93,27 | 98,14 giây | 1.771.802 | Tesla T4 |
| RNN_HG | 77,86 | 70,32 | 73,90 | 93,82 | — | — | Tesla T4 |
| AdMul (8 epoch, seed 4) | 77,93 | **78,52** | 78,23 | 94,56 | 36,62 giờ | 184.429.834 | Tesla T4 |
| MelBERT (3 epoch, seed 4) | **80,19** | 77,53 | **78,83** | **94,82** | 5,41 giờ | 127.011.842 | Tesla T4 |
| **RoPPT (3 epoch, seed 4)** | 79,89 | 75,27 | 77,51 | 94,57 | **2,01 giờ** | 127.049.474 | Tesla T4 |

Trên cùng mặt bằng **50.175 target test** và cùng `seed = 4`, **RoPPT** đạt F1 **77,51%**, xấp xỉ AdMul (78,23%) và MelBERT (78,83%) nhưng **nhanh nhất trong nhóm dùng transformer/GPU**: chỉ **2,01 giờ** train + dev, nhanh hơn MelBERT ~2,7× và AdMul ~18× trên cùng Tesla T4, với số tham số tương đương MelBERT và ít hơn AdMul ~31%.

## 3. Lịch sử huấn luyện & chọn checkpoint theo dev (`val.tsv`, 38.628 target)

| Epoch | Train Loss | Dev Precision (%) | Dev Recall (%) | Dev F1 (%) | Dev Accuracy (%) | Thời gian epoch (giây) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3012,68 | 69,89 | 70,14 | 70,01 | 93,02 | 2.426,0 |
| 2 | 1991,91 | 73,31 | 75,66 | 74,47 | 93,97 | 2.406,0 |
| **3 (được chọn)** | **1238,66** | **78,44** | **77,09** | **77,76** | **94,88** | **2.402,0** |

Checkpoint epoch 3 (dev F1 cao nhất) được nạp lại trước khi suy luận toàn bộ test.

## 4. Kết quả test theo các từ loại chính (`VUA_All`, 50.175 target)

| POS | Số target test | Precision (%) | Recall (%) | F1 (%) | Accuracy (%) |
|---|---:|---:|---:|---:|---:|
| **VERB** | 9.872 | 75,57 | 74,93 | **75,25** | 90,58 |
| **NOUN** | 8.588 | 76,80 | 62,04 | **68,64** | 91,48 |
| **ADJ** | 3.965 | 70,50 | 60,07 | **64,87** | 91,12 |
| **ADV** | 3.393 | 78,65 | 61,89 | **69,27** | 96,05 |
| **ADP** *(giới từ)* | 5.300 | 90,29 | 90,24 | **90,27** | 93,87 |
| **DET** *(từ hạn định)* | 4.118 | 88,44 | 94,99 | **91,60** | 98,23 |

*(Đầy đủ 15 nhóm POS nằm tại [metrics_by_pos_test.csv](metrics_by_pos_test.csv).)*

## 5. Minh chứng và kiểm tra đối chiếu

- **Khớp dữ liệu đầu vào**: SHA-256 cả 3 file `VUA_All` khớp 100% với AdMul và các mô hình khác trong nhóm ([inputs.json](inputs.json)).
- **Khớp từng dòng dự đoán**: [RoPPT_test_predictions.tsv.gz](RoPPT_test_predictions.tsv.gz) chứa đúng 50.175 dòng, cột `admul_row_id` 1-based liên tục, khớp `test.tsv` và các file `*_test_predictions.tsv.gz` khác của nhóm ở 5 cột `admul_row_id`, `sentence`, `target_loc`, `pos`, `gold`.
- **Sửa lỗi thứ tự batch**: `my_collate_melbert` của tác giả sort mỗi batch theo độ dài câu mà không hoàn nguyên; đã sửa để dump đúng thứ tự từng dòng (xem mục 14 trong [CHANGES_DEVIATIONS.md](../../CHANGES_DEVIATIONS.md)).
- **Tệp kết quả đồng bộ nhóm**: [results.csv](results.csv), [RoPPT_test_predictions.tsv.gz](RoPPT_test_predictions.tsv.gz), [roppt_dev_history.json](roppt_dev_history.json), [selection.json](selection.json), [train_dev_seconds.json](train_dev_seconds.json), [trainable_parameters.json](trainable_parameters.json), [config.json](config.json), [hardware.json](hardware.json), [inputs.json](inputs.json).
- **Notebook thực nghiệm**: [notebooks/roppt_vua_all_shared_protocol.ipynb](../../notebooks/roppt_vua_all_shared_protocol.ipynb).
