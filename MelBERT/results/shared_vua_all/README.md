# MelBERT trên VUA-18 All-POS (Giao thức so sánh chung của nhóm)

Thực nghiệm chạy **MelBERT** (`roberta-base`, `seed = 4`) trên đúng ba file `VUA_All` của AdMul (**116.622 train / 38.628 dev / 50.175 test**), chọn checkpoint hoàn toàn bằng **Binary F1 lớp metaphor trên dev (`val.tsv`)**, và xuất đủ **50.175 dự đoán** theo đúng thứ tự `test.tsv` để chấm bằng script chung của nhóm.

## 1. Kết quả trên tập test (`VUA_All`, 50.175 target)

| Chỉ số | Giá trị |
| :--- | ---: |
| **Precision (metaphor)** | **80,19%** |
| **Recall (metaphor)** | **77,53%** |
| **F1 (metaphor)** | **78,83%** |
| **Accuracy (toàn tập)** | **94,82%** |
| **Best Dev F1 (Epoch 3)** | **77,45%** |
| **Confusion Matrix (TP / FP / FN / TN)** | **4.840 / 1.196 / 1.403 / 42.736** |
| **Thời gian train + chấm dev** | **19.471,45 giây** (~5,41 giờ) |
| **Số tham số trainable** | **127.011.842** (127,01 triệu) |
| **Phần cứng** | **NVIDIA Tesla T4** (1 GPU) |

## 2. So sánh trực tiếp trên cùng 50.175 target test (`VUA_All`)

| Mô hình | Precision (%) | Recall (%) | F1 metaphor (%) | Accuracy (%) | Thời gian train + dev | Tham số trainable | Phần cứng |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| LR-UL | 45,91 | 83,93 | 59,35 | 85,70 | 1,10 giây | 10.101 | Intel Xeon CPU |
| LR-UL+WordNet+CCDB | 45,54 | **85,89** | 59,52 | 85,46 | 5,92 giây | 10.205 | Intel Xeon CPU |
| RNN_ELMo | 74,31 | 70,16 | 72,18 | 93,27 | 98,14 giây | 1.771.802 | Tesla T4 |
| RNN_HG | 77,86 | 70,32 | 73,90 | 93,82 | — | — | Tesla T4 |
| AdMul (8 epoch, seed 4) | 77,93 | 78,52 | 78,23 | 94,56 | 36,62 giờ | 184.429.834 | Tesla T4 |
| **MelBERT (3 epoch, seed 4)** | **80,19** | 77,53 | **78,83** | **94,82** | **5,41 giờ** | **127.011.842** | **Tesla T4** |

Trên cùng mặt bằng **50.175 target test** và cùng `seed = 4`, **MelBERT** đạt F1 (**78,83%**), Precision (**80,19%**) và Accuracy (**94,82%**) cao nhất, đồng thời ít tham số hơn 31% và thời gian huấn luyện nhanh hơn **6,8×** so với AdMul (5,41 giờ so với 36,62 giờ trên cùng GPU Tesla T4).

## 3. Lịch sử huấn luyện & chọn checkpoint theo dev (`val.tsv`, 38.628 target)

| Epoch | Train Loss | Dev Precision (%) | Dev Recall (%) | Dev F1 (%) | Dev Accuracy (%) | Thời gian epoch (giây) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1812,56 | 37,50 | 49,72 | 42,76 | 84,53 | 6.711,4 |
| 2 | 915,60 | 73,97 | 75,42 | 74,69 | 94,06 | 6.380,9 |
| **3 (được chọn)** | **488,65** | **76,83** | **78,09** | **77,45** | **94,72** | **6.377,2** |

## 4. Kết quả test theo 4 từ loại chính (`VUA_All`, 50.175 target)

| POS | Số target test | Precision (%) | Recall (%) | F1 (%) | Accuracy (%) |
|---|---:|---:|---:|---:|---:|
| **VERB** | 9.872 | 74,87 | 77,21 | **76,02** | 90,69 |
| **NOUN** | 8.588 | 76,98 | 64,76 | **70,34** | 91,79 |
| **ADJ** | 3.965 | 69,28 | 60,44 | **64,56** | 90,95 |
| **ADV** | 3.393 | 76,06 | 66,39 | **70,90** | 96,08 |
| **ADP** *(giới từ)* | 5.300 | 91,02 | 92,87 | **91,94** | 94,87 |
| **DET** *(từ hạn định)* | 4.118 | 91,10 | 95,23 | **93,12** | 98,57 |

*(Đầy đủ 15 nhóm POS nằm tại [metrics_by_pos_test.csv](metrics_by_pos_test.csv).)*

## 5. Minh chứng và kiểm tra đối chiếu

- **Khớp dữ liệu đầu vào**: SHA-256 cả 3 file `VUA_All` khớp 100% với AdMul và `Traditional_and_Baselines` ([inputs.json](inputs.json)).
- **Khớp từng dòng dự đoán**: Đã kiểm tra đối chiếu trực tiếp [MelBERT_test_predictions.tsv.gz](MelBERT_test_predictions.tsv.gz) với `Traditional_and_Baselines/results/LR-UL_test_predictions.tsv.gz` — khớp tuyệt đối **50.175/50.175 dòng** ở cả 5 cột `admul_row_id`, `sentence`, `target_loc`, `pos`, `gold`.
- **Tệp kết quả đồng bộ nhóm**: [results.csv](results.csv), [MelBERT_test_predictions.tsv.gz](MelBERT_test_predictions.tsv.gz), [melbert_dev_history.json](melbert_dev_history.json), [selection.json](selection.json), [train_dev_seconds.json](train_dev_seconds.json), [trainable_parameters.json](trainable_parameters.json), [config.json](config.json), [hardware.json](hardware.json), [inputs.json](inputs.json).
- **Notebook thực nghiệm**: [notebooks/melbert_vua_all_shared_protocol.ipynb](../../notebooks/melbert_vua_all_shared_protocol.ipynb).
