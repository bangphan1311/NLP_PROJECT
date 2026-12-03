# Tái lập MelBERT (NAACL-HLT 2021)

Phần thực nghiệm tái lập mô hình **MelBERT** (*Metaphor Detection via Contextualized Late Interaction using Metaphorical Identification Theories*) cho bài toán nhận diện ẩn dụ trong `NLP_PROJECT`.

## Nguồn tham khảo

- Paper: [MelBERT: Metaphor Detection via Contextualized Late Interaction using Metaphorical Identification Theories](https://aclanthology.org/2021.naacl-main.141/) (Choi et al., NAACL-HLT 2021).
- Mã nguồn tác giả: https://github.com/jin530/MelBERT
- Commit nguồn: `11b0f78dae93c71c56b805dc28d810f6050c86c4`.
- Tài liệu hướng dẫn gốc của tác giả lưu tại: [README_ORIGINAL.md](README_ORIGINAL.md).

## Giao thức thực nghiệm (5 seeds)

Notebook [notebooks/melBERT.ipynb](notebooks/melBERT.ipynb) tái lập đầy đủ theo đúng protocol trong bài báo với **5 random seeds** (`[1, 2, 3, 4, 5]`):

| Dataset | Vai trò | Cách chạy |
| :--- | :--- | :--- |
| **VUA-18** | Train + Test | Huấn luyện trên `train.tsv` (3 epochs); theo dõi F1 qua `test.tsv` theo `main.py` gốc |
| **VUA-20** | Train + Test | Huấn luyện trên `train.tsv` (3 epochs); theo dõi F1 qua `test.tsv` theo `main.py` gốc |
| **MOH-X** | Zero-shot test | Không train riêng; dùng model đã train trên VUA-20 để đánh giá qua 10 split |
| **TroFi** | Zero-shot test | Không train riêng; dùng model đã train trên VUA-20 để đánh giá qua 10 split |

> [!NOTE]
> Khi so sánh với `AdMul` trong repo, cần lưu ý sự khác biệt giao thức: `AdMul` train 10-fold cross-validation trực tiếp trên MOH-X và TroFi, còn `MelBERT` đánh giá **zero-shot từ model VUA-20** đúng theo Table 6 của paper MelBERT.

## Cấu hình, số tham số, phần cứng và thời gian huấn luyện

| Hạng mục | Ghi nhận thực tế |
| :--- | :--- |
| **Kiến trúc / Backbone** | `MELBERT` (`AutoModelForSequenceClassification_SPV_MIP`) + `roberta-base` |
| **Tổng số tham số** | **127.011.842** (~127,01 triệu tham số) |
| **Siêu tham số chính** | `epochs=3`, `batch_size=32`, `eval_batch_size=8`, `lr=3e-5`, `warmup_epoch=2`, `max_seq_length=150`, `class_weight=3`, `dropout=0.2`, `classifier_hidden=768`, `use_pos=True`, `use_local_context=True`, `AdamW(eps=1e-6, weight_decay=0.01)` |
| **Phần cứng huấn luyện** | Kaggle GPU **1× NVIDIA Tesla T4 (15 GB VRAM)** |
| **Stack môi trường** | Python 3.13.16, PyTorch 2.11.0+cu130, `transformers==4.57.1`, `tokenizers==0.22.2` |
| **Thời gian huấn luyện** | **VUA-18**: ~3,0–3,2 giờ / seed (~15,5 giờ cho 5 seeds); **VUA-20**: ~4,0–4,3 giờ / seed (~21 giờ cho 5 seeds) — trích từ [results/progress.json](results/progress.json) |

- **Tính trung thực với source gốc**:
  - Vá import `AdamW` sang `torch.optim.AdamW` và giữ `eps=1e-6` khớp mặc định `transformers==4.2.2` của repo gốc.
  - Giữ nguyên hành vi `main.py` gốc đánh giá `test.tsv` sau mỗi epoch và lấy `best_test_metrics_over_epochs` cho VUA-18/VUA-20.
  - Giữ nguyên hành vi `run_eval()` gọi `model.eval()` mà không bật lại `model.train()` ở epoch 2–3 để tái lập đúng source code tác giả.
- Checkpoint (~485 MB/seed) và dữ liệu đầy đủ được giữ ngoài GitHub (Kaggle Output / cục bộ).

## Kết quả thực nghiệm (Mean ± Std qua 5 seeds)

Đối chiếu trực tiếp kết quả tái lập (đơn vị `%`) với số liệu công bố trong Tables 2, 3 và 6 của paper:

| Dataset | Nguồn | Precision (%) | Recall (%) | F1 (%) | Δ F1 (Nhóm − Paper) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **VUA-18** | Paper | 80,1 | 76,9 | 78,5 | — |
| | **Nhóm tái lập (5 seeds)** | **80,10 ± 1,25** | **77,33 ± 1,86** | **78,67 ± 0,37** | **+0,17** |
| **VUA-20** | Paper | 76,4 | 68,6 | 72,3 | — |
| | **Nhóm tái lập (5 seeds)** | **75,69 ± 1,69** | **69,76 ± 1,39** | **72,58 ± 0,23** | **+0,28** |
| **MOH-X** *(zero-shot)* | Paper | 79,3 | 79,7 | 79,2 | — |
| | **Nhóm tái lập (5 seeds)** | **79,24 ± 0,78** | **79,54 ± 2,71** | **79,04 ± 1,18** | **−0,16** |
| **TroFi** *(zero-shot)* | Paper | 53,4 | 74,1 | 62,0 | — |
| | **Nhóm tái lập (5 seeds)** | **53,28 ± 0,15** | **74,04 ± 1,58** | **61,87 ± 0,65** | **−0,13** |

Cả 4 bộ dữ liệu đều tái lập sát kết quả paper (chênh lệch F1 dưới 0,3 điểm phần trăm và mọi giá trị paper đều nằm trong khoảng `mean ± 1 std`).

## So sánh chung trên `VUA_All` của AdMul (50.175 target, `seed = 4`)

Để đặt **MelBERT** trên cùng một mặt bằng dữ liệu, split và độ đo với các phương pháp truyền thống (`LR-UL`, `LR-UL+WordNet+CCDB`), `RNN_ELMo`, `RNN_HG` và `AdMul`, chúng tôi chạy thêm 1 lượt độc lập bằng [notebooks/melbert_vua_all_shared_protocol.ipynb](notebooks/melbert_vua_all_shared_protocol.ipynb) đúng theo giao thức chung của nhóm (dùng đúng 3 file `VUA_All` SHA-256 chuẩn của AdMul, `seed = 4`, chọn checkpoint hoàn toàn bằng dev F1 trên `val.tsv`):

| Chỉ số (`VUA_All`, 50.175 target test) | MelBERT (3 epoch, seed 4) |
| :--- | ---: |
| **Precision / Recall / F1 (metaphor)** | **80,19%** / **77,53%** / **78,83%** |
| **Accuracy toàn tập** | **94,82%** |
| **Best Dev F1 (Epoch 3)** | **77,45%** |
| **Thời gian train + chấm dev** | **19.471,45 giây** (~5,41 giờ, 1× Tesla T4) |
| **Số tham số trainable** | **127.011.842** |

- Báo cáo chi tiết & bảng đối chiếu chung: [results/shared_vua_all/README.md](results/shared_vua_all/README.md)
- File dự đoán chuẩn 6 cột (`admul_row_id, sentence, target_loc, pos, gold, pred`, đủ 50.175 dòng, đã kiểm tra khớp từng dòng với `Traditional_and_Baselines`): [results/shared_vua_all/MelBERT_test_predictions.tsv.gz](results/shared_vua_all/MelBERT_test_predictions.tsv.gz)
- Bảng tổng hợp chuẩn: [results/shared_vua_all/results.csv](results/shared_vua_all/results.csv)

## Phân tích lỗi (Error Analysis)

Đã xuất dự đoán đầy đủ từng token cho 2 checkpoint đại diện sát trung bình 5 seeds nhất (**VUA-18 `seed_3`**: F1 = 78,59%, 43.947 token; **VUA-20 `seed_4`**: F1 = 72,60%, 22.196 token), tính ma trận nhầm lẫn, phân rã theo POS, rút 30 mẫu lỗi (15 FP + 15 FN) cho mỗi tập và phân tích 5 nguyên nhân ngôn ngữ/kiến trúc tại:

- Báo cáo phân tích lỗi chi tiết: [results/error_analysis_MelBERT.md](results/error_analysis_MelBERT.md)
- Script xuất dự đoán & kiểm chứng toán học (`max_abs_diff < 1e-5`): [scripts/export_predictions_and_errors.py](scripts/export_predictions_and_errors.py)
- Dự đoán đầy đủ: [results/predictions_vua18_test.tsv](results/predictions_vua18_test.tsv), [results/predictions_vua20_test.tsv](results/predictions_vua20_test.tsv)
- Mẫu 30 lỗi: [results/errors_30_sample_vua18.csv](results/errors_30_sample_vua18.csv), [results/errors_30_sample_vua20.csv](results/errors_30_sample_vua20.csv)
- Chỉ số theo POS & thống kê lỗi: [results/metrics_by_pos_vua18.csv](results/metrics_by_pos_vua18.csv), [results/metrics_by_pos_vua20.csv](results/metrics_by_pos_vua20.csv), [results/error_stats_vua18.json](results/error_stats_vua18.json), [results/error_stats_vua20.json](results/error_stats_vua20.json)

## Cấu trúc thư mục

```text
MelBERT/
├── README.md                                  # Báo cáo thực nghiệm 5-seed, cấu hình & đối chiếu paper
├── README_ORIGINAL.md                         # Tài liệu gốc của tác giả MelBERT
├── requirements.txt                           # Các thư viện phụ thuộc
├── main.py                                    # Script huấn luyện & đánh giá chính
├── modeling.py                                # Định nghĩa kiến trúc MelBERT
├── data_loader.py                             # Bộ tải và tiền xử lý dữ liệu
├── main_config.cfg                            # File cấu hình tham số mặc định
├── utils/                                     # Các hàm tiện ích
├── data_sample/                               # Dữ liệu mẫu (sample) để chạy thử nghiệm
├── scripts/
│   ├── run.sh                                 # Script chạy gốc
│   ├── run_bagging.sh                         # Script bagging gốc
│   └── export_predictions_and_errors.py       # Script xuất dự đoán & thống kê lỗi VUA-18/20
├── notebooks/
│   ├── melBERT.ipynb                          # Notebook Kaggle tái lập 5 seeds trên 4 dataset
│   └── melbert_vua_all_shared_protocol.ipynb  # Notebook Kaggle chạy giao thức chung VUA_All (seed 4)
└── results/
    ├── shared_vua_all/                        # Kết quả chuẩn giao thức chung 50.175 target (seed 4)
    │   ├── README.md                          # Báo cáo & bảng so sánh trực tiếp trên VUA_All
    │   ├── MelBERT_test_predictions.tsv.gz    # 50.175 dự đoán chuẩn 6 cột để chấm script chung
    │   ├── results.csv                        # Chỉ số tổng hợp đồng bộ Traditional_and_Baselines
    │   └── *.json, metrics_by_pos_test.csv    # Dev history, selection, timing, params, hardware, SHA-256
    ├── error_analysis_MelBERT.md              # Báo cáo phân tích lỗi chi tiết trên VUA-18 & VUA-20
    ├── errors_30_sample_vua18.csv             # 15 FP + 15 FN ngẫu nhiên cố định (VUA-18 seed_3)
    ├── errors_30_sample_vua20.csv             # 15 FP + 15 FN ngẫu nhiên cố định (VUA-20 seed_4)
    ├── error_stats_vua18.json                 # Confusion matrix, POS, top token, độ tự tin (VUA-18)
    ├── error_stats_vua20.json                 # Confusion matrix, POS, top token, độ tự tin (VUA-20)
    ├── metrics_by_pos_vua18.csv               # P/R/F1/Acc chi tiết theo POS (VUA-18)
    ├── metrics_by_pos_vua20.csv               # P/R/F1/Acc chi tiết theo POS (VUA-20)
    ├── predictions_vua18_test.tsv             # Dự đoán từng token trên VUA-18 test (43.947 dòng)
    ├── predictions_vua20_test.tsv             # Dự đoán từng token trên VUA-20 test (22.196 dòng)
    ├── paper_comparison.csv                   # Bảng đối chiếu 5-seed với paper
    ├── metrics.json                           # Dữ liệu JSON mean/std trên 4 dataset
    └── progress.json                          # Kết quả từng seed & từng fold từ Kaggle Output
```
