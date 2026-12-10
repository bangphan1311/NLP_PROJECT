# Streamlit Demo — Nhận diện ẩn dụ (`NLP_PROJECT`)

Ứng dụng web tương tác (mục điểm cộng của đồ án) được thiết kế gọn nhẹ, trực quan phục vụ trình diễn trực tiếp mô hình **MelBERT** và đối chiếu kết quả các thế hệ mô hình trên cùng tập chuẩn **`VUA_All` (50.175 target)**.

## Chức năng chính (3 tab)

1. **Phát hiện ẩn dụ (Live)**:
   - Chọn nhanh câu ví dụ đối chiếu nghĩa đen/ẩn dụ hoặc nhập câu tiếng Anh bất kỳ, điều chỉnh trực tiếp thanh **Ngưỡng nhận diện ẩn dụ** để chạy suy luận tức thì (có cache theo câu và POS) bằng checkpoint **MelBERT**.
   - Tách dạng rút gọn (`n't`, `'s`, `'re`, `'ve`, ...) và gán nhãn 15 lớp POS chuẩn `VUA_All`, đồng thời bảo vệ an toàn khi câu vượt giới hạn 150 BPE token.
   - Tô màu highlight trực quan các từ ẩn dụ theo xác suất `P(metaphor)`.
   - Mục mở rộng chi tiết kỹ thuật: bảng xác suất + `Δlogit` từng từ, biểu đồ đóng góp tuyến tính **SPV vs MIP** (kèm chú thích thành phần `bias`) và thử thay đổi nhãn **POS** trực tiếp để quan sát độ nhạy của mô hình.
2. **So sánh mô hình**:
   - Tự động đọc số liệu đã kiểm chứng từ repo cho đủ cả **7 mô hình** trên cùng chuẩn `VUA_All` (50.175 target, `seed = 4`): `LR-UL`, `LR-UL+WordNet+CCDB`, `RNN_ELMo`, `RNN_HG`, `RoPPT`, `AdMul`, và `MelBERT`.
   - Chuyển nhanh giữa 3 góc nhìn: **F1 tổng thể**, **Theo từ loại (POS)** (4 thực từ + tùy chọn thêm hư từ `ADP`, `DET`, `PART`), và **Hiệu năng vs Thời gian**, kèm bảng tóm tắt định dạng gọn và mục mở rộng xem **Ma trận nhầm lẫn / Tỷ lệ đồng thuận** giữa 7 mô hình.
3. **Soi lỗi thực tế (50.175 target)**:
   - Lọc đối xứng theo nhóm điển hình (`MelBERT ↔ RNN_HG`, `MelBERT ↔ AdMul`, `MelBERT ↔ RoPPT`, `MelBERT đúng — LR-UL sai`, `MelBERT báo nhầm (FP)`, `MelBERT bỏ sót (FN)`, `Cả 7 mô hình cùng sai` — 649 mẫu), theo POS hoặc từ khóa.
   - Hỗ trợ xem theo thứ tự hoặc xáo trộn ngẫu nhiên và phân trang, hiển thị thẻ câu có highlight từ mục tiêu kèm nhãn dự đoán xanh/đỏ của đủ 7 mô hình cạnh nhau.

## Nguồn mã & phần tự viết

- **Mã mô hình gốc được sử dụng lại**: Kiến trúc `AutoModelForSequenceClassification_SPV_MIP` và hàm chuyển đổi đặc trưng từ [jin530/MelBERT](https://github.com/jin530/MelBERT) (NAACL-HLT 2021, commit `11b0f78dae93c71c56b805dc28d810f6050c86c4`) nằm trong `MelBERT/`.
- **Phần tự viết trong `demo/`**:
  - `demo/app.py`: Giao diện Streamlit 3 tab tối giản, biểu đồ Plotly, thẻ soi lỗi 50.175 dòng cho đủ 7 mô hình.
  - `demo/melbert_infer.py`: Engine suy luận nhanh (dynamic padding + chuẩn hóa `/max_seq_length`), gán nhãn UPOS offline từ từ vựng VUA + hình thái học, và tách đóng góp tuyến tính `SPV` vs `MIP`.
  - `demo/repo_data.py`: Tự động tổng hợp bảng chỉ số 7 mô hình, hợp nhất các file dự đoán 50.175 dòng (`.tsv.gz` và `.csv`, chuẩn hóa `admul_row_id` về 1-based) và tính chỉ số theo từ loại.

## Cách chạy cục bộ

Từ thư mục gốc repo `NLP_PROJECT/`:

```bash
pip install -r demo/requirements.txt
streamlit run demo/app.py
```

- **Tab 2 & Tab 3** chạy ngay 100% từ các file kết quả nhỏ đã có sẵn trong repo (không cần tải checkpoint).
- **Tab 1 (Live Demo)** tự dò checkpoint cục bộ hoặc trỏ đường dẫn tới file checkpoint (`melbert_best_dev.pt` / `pytorch_model.bin`, lưu ngoài GitHub) qua mục **Cài đặt nâng cao** ở thanh bên trái hoặc biến môi trường `MELBERT_CKPT`.
