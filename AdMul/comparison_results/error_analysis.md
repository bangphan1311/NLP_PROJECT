# AdMul VUA All — phân tích lỗi từ dự đoán epoch 8

Chọn checkpoint bằng F1 dev cao nhất (78,42%), seed 4. Inference lại checkpoint epoch 8; không train lại. Metric và các ví dụ dưới đây được tính trực tiếp từ [predictions_test.csv](predictions_test.csv), không suy ma trận lỗi từ các số đã làm tròn.

| P (%) | R (%) | F1 (%) | Accuracy (%) | TP | FP | FN | TN |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 77,93 | 78,52 | 78,23 | 94,56 | 4.902 | 1.388 | 1.341 | 42.544 |

Test gồm 6.243 target ẩn dụ và 43.932 target không ẩn dụ. Tổng 2.729 lỗi: FP chiếm 50,86%, FN chiếm 49,14%. Tỷ lệ báo nhầm trên lớp âm là 3,16%; tỷ lệ bỏ sót trên lớp dương là 21,48%.

## Cách lấy mẫu và đọc ví dụ

Lấy ngẫu nhiên 15 FP rồi 15 FN bằng cùng một `random.Random(42)`, từ mỗi nhóm lỗi theo thứ tự CSV gốc; sau đó sắp từng nhóm theo `admul_row_id`. [Manifest](sampling_manifest.json) lưu seed và ID; [CSV mẫu](errors_30_sample.csv) chứa câu đầy đủ, target, vị trí, POS, gold/pred và nhận xét. `target_loc` và `admul_row_id` đều bắt đầu từ 0. Target hiển thị được lấy bằng `sentence.split()[target_loc]` và đã đối chiếu cho cả 30 mẫu.

Nhận xét là cách đọc định tính từ văn bản, không phải bằng chứng về suy luận bên trong model. Giữ nguyên gold và POS của dữ liệu, kể cả trường hợp không hiển nhiên hoặc có nhiễu mã hóa. Mẫu 30 lỗi không đại diện cho tỷ lệ từng nguyên nhân trên toàn tập.

## 15 FP — gold=0, pred=1

| Row ID | Target / POS | Ngữ cảnh quanh target | Nhận xét |
|---:|---|---|---|
| 1424 | pass / VERB | You sort of **pass** it without realising , going | pass it nói về đi qua một địa điểm khi tới Dordogne. Trong câu trích dẫn có cách đọc chuyển động vật lý phù hợp gold=0; không có bằng chứng để xác định vì sao model gán 1. |
| 1758 | of / ADP | One **of** the region 's strangest townlets | of trong One of biểu thị quan hệ bộ phận/tập hợp. Target là of, không phải sits; việc phân tích toàn câu như ẩn dụ sẽ bỏ qua đơn vị được chấm. |
| 1961 | in / ADP | its hillock overlooking a bend **in** the Charente and , almost | in nằm trong a bend in the Charente, chỉ vị trí khúc uốn trên sông. Những từ giàu hình ảnh ở phần còn lại của câu không làm target này tự động thành ẩn dụ. |
| 6256 | help / NOUN | stuff , but not much **help** to the millions who fear | help nói tới sự trợ giúp đối với người lo ngại về Hong Kong. Câu không cho thấy phép chuyển nghĩa rõ ở chính help; gold=0 và model=1 cần được đọc ở cấp target. |
| 7249 | hammer / VERB | hold as it sought to **hammer** out a debt ceiling increase | hammer out a debt ceiling increase có cách đọc thành ngữ là thương lượng/đạt thỏa thuận, nên gold=0 không hiển nhiên từ câu. Giữ nguyên nhãn và đánh dấu cần xem hướng dẫn chú giải, không kết luận nhãn sai. |
| 8121 | growth / NOUN | involvement in a rather uncomfortable **growth** industry The security guard at | growth industry nói về ngành đang phát triển; người đọc có thể liên hệ tăng trưởng sinh học với kinh tế. Đây là ranh giới nghĩa quy ước/ẩn dụ cần đối chiếu chú giải vì corpus gán 0. |
| 9980 | to / ADP | could then refuse to give **to** the Third World , or | to trong give to the Third World biểu thị bên nhận. Cần tách target này khỏi food mountains ở cùng câu, vốn có hình ảnh rõ hơn. |
| 14791 | bit / NOUN | to buy a feel a **bit** of , I feel a | Câu nói có lặp và tự sửa, target nằm trong feel a bit of. Cụm chưa hoàn chỉnh khiến cách hiểu của bit khó xác định chỉ từ câu này; gold vẫn là 0. |
| 16744 | this / DET | How far back does **this** go , I suppose early | this quy chiếu tới điều được nói trước đó. Hình ảnh thời gian trong far back/go không đồng nghĩa đại từ this là ẩn dụ; ngữ cảnh trước câu chưa có trong mẫu. |
| 18691 | on / PART | was n't much to put **on** , although they left , | on thuộc put on trong một câu hội thoại dài có nhiều mệnh đề. Nghĩa chính xác của put on phụ thuộc ngữ cảnh; chưa đo tokenization nên không quy lỗi này cho truncation. |
| 28118 | short-handed / ADJ | and , though we were **short-handed** , I reckoned that a | short-handed chỉ thiếu người trên thuyền, có thể gợi liên hệ hand/người lao động. Gold=0 cho thấy cần phân biệt cách dùng từ vựng hóa với trực giác chuyển nghĩa của người đọc. |
| 37664 | in / ADP | ' and boys ' behaviour **in** the classroom , is removed | in trong behaviour in the classroom có cách đọc địa điểm trực tiếp. Câu chứa masculine packaging nhưng đó không phải target đang chấm. |
| 39908 | negativity / NOUN | In the context of the **negativity** of this formulation , Sartre | negativity là thuật ngữ trong lập luận triết học về negation. Target có gold=0; tính trừu tượng của nội dung tự nó không đủ chứng minh cách dùng ẩn dụ. |
| 42657 | that / ADP | If we agree **that** in that case women should | that trong agree that nối mệnh đề; POS ADP được giữ theo dữ liệu. Không dùng ẩn dụ embraced ở phần sau để giải thích như thể target là embraced. |
| 45076 | lacks / VERB | deliberative faculty but that it **lacks** full authority . | lacks full authority biểu thị thiếu thẩm quyền. Corpus gán lacks=0; cần phân biệt động từ quan hệ này với các hình ảnh khác có thể có trong câu. |

## 15 FN — gold=1, pred=0

| Row ID | Target / POS | Ngữ cảnh quanh target | Nhận xét |
|---:|---|---|---|
| 1387 | look / VERB | PEOPLE tend to **look** vague when you mention Poitou | look vague mang nghĩa trông/có vẻ mơ hồ, khác hoạt động nhìn bằng mắt. Đây là một cách đọc chuyển từ tri giác sang biểu hiện phù hợp gold=1 nhưng bị bỏ sót. |
| 5544 | means / NOUN | it is n't by any **means** clear what the bill will | means nằm trong not by any means clear, nhấn mạnh hoàn toàn không rõ. Target không chỉ một phương tiện cụ thể; cụm quy ước dễ che khuất sự phân biệt nghĩa ở cấp từ. |
| 10400 | back / NOUN | stick a knife in my **back** . | stick a knife in my back có cách đọc phản bội, không phải vết đâm được mô tả trực tiếp trong câu. Giữ nguyên các ký tự lỗi mã hóa của nguồn; chưa chứng minh chúng gây lỗi model. |
| 11789 | got / VERB | 've got , they 've **got** the bar in a far | got trong they have got the bar có cách đọc sở hữu/có, khác hành động nhận hoặc lấy vật. Câu hội thoại bị ngắt; lời giải thích này chỉ là cách đọc khả dĩ của gold=1. |
| 11943 | into / ADP | we do wan na get **into** cocktail and | get into cocktail gợi tham gia/chuyển sang một hoạt động thay vì đi vào vật chứa. Câu chưa hoàn chỉnh nên cần thêm ngữ cảnh để xác định hoạt động cụ thể. |
| 13231 | bit / NOUN | We 're actually going a **bit** over we were going forty | a bit over nói tới mức chênh lệch, không phải mảnh vật thể. Cách dùng lượng hóa quy ước có thể khiến người đọc không nhận ra quan hệ chuyển nghĩa mà corpus gán 1. |
| 18261 | say / INTJ | **say** , there 's so many | say ở đầu câu đóng vai trò dẫn nhập/thu hút chú ý hơn là mô tả một phát ngôn cụ thể. POS INTJ và gold=1 được giữ nguyên; cần xem tiêu chí chú giải cho trường hợp này. |
| 28183 | next / ADJ | you any grief in the **next** few days , he said | next trong next few days chỉ thời gian sắp tới, có thể liên hệ nghĩa kề nhau trong không gian. Đây là cách đọc theo gold=1, không phải bằng chứng về cơ chế quyết định của model. |
| 32529 | from / ADP | Her face is shaded **from** him in the failing light | shaded from him có thể mô tả việc khuôn mặt bị che khỏi tầm nhìn. Gold=1 ở from không hiển nhiên từ câu; cần đối chiếu chú giải trước khi khẳng định loại ánh xạ ngữ nghĩa. |
| 35964 | changes / NOUN | how pupils might react to **changes** in school science curriculum and | changes in school science curriculum nói về thay đổi chương trình. Cách đọc trừu tượng này chưa đủ để giải thích chắc gold=1; giữ nhãn và đánh dấu trường hợp cần kiểm tra nguồn. |
| 38069 | intimately / ADV | action and personal life was **intimately** bound up with the conditions | intimately bound up with mô tả quan hệ chặt chẽ giữa điều kiện và đời sống, thay vì sự thân mật giữa người. Target là trạng từ intimately trong cả cụm này. |
| 39739 | products / NOUN | Dialectical reason encounters such **products** as undecidables : | products như undecidables là kết quả/sản phẩm của tư duy hay lý luận, không phải hàng hóa vật chất. Cách đọc này phù hợp gold=1 bị model bỏ sót. |
| 41994 | congenitally / ADV | , not because men are **congenitally** or even incorrigibly narrow , | congenitally narrow chuyển đặc tính bẩm sinh sang nhận xét về độ hẹp hòi. Cần đọc cả cụm narrow/libertine/selfish thay vì hiểu đây là chẩn đoán y khoa. |
| 42407 | false / ADJ | between men and women is **false** or irrelevant , immediately commits | false đánh giá một ground for distinguishing, tức cơ sở lập luận không đúng. Quan hệ với nghĩa cơ bản phải dựa tiêu chí chú giải; từ riêng câu chưa đủ xác định vì sao corpus chọn 1. |
| 44966 | indistinguishable / ADJ | in which children are politically **indistinguishable** from adults and it rests | politically indistinguishable chuyển sự phân biệt sang địa vị/quyền chính trị thay vì khác biệt có thể quan sát trực tiếp. Đây là cách đọc khả dĩ phù hợp gold=1. |


## Phân bố lỗi theo POS trên toàn bộ test

Bảng này dùng đủ 50.175 target, không dùng riêng mẫu 30 lỗi. FNR = FN/(TP+FN). Số lỗi tuyệt đối phụ thuộc số target và phân bố nhãn từng POS.

| POS | n | FP | FN | F1 (%) | FNR (%) |
|---|---:|---:|---:|---:|---:|
| ADJ | 3965 | 139 | 189 | 68.22 | 34.94 |
| ADP | 5300 | 216 | 116 | 90.35 | 6.95 |
| ADV | 3393 | 57 | 71 | 73.00 | 29.10 |
| CCONJ | 1581 | 0 | 0 | 0.00 | — |
| DET | 4118 | 43 | 30 | 91.42 | 7.16 |
| INTJ | 398 | 0 | 2 | 0.00 | 100.00 |
| NOUN | 8588 | 270 | 411 | 72.10 | 31.84 |
| NUM | 543 | 0 | 0 | 0.00 | — |
| PART | 1463 | 183 | 57 | 43.40 | 38.26 |
| PRON | 3955 | 3 | 6 | 0.00 | 100.00 |
| PROPN | 1905 | 7 | 22 | 38.30 | 70.97 |
| PUNCT | 5084 | 1 | 2 | 40.00 | 66.67 |
| SYM | 2 | 0 | 0 | 0.00 | — |
| VERB | 9872 | 468 | 435 | 76.28 | 23.05 |
| X | 8 | 1 | 0 | 0.00 | — |


## Nhận xét và giới hạn

- Một số FN có cách đọc chuyển nghĩa rõ trong ngữ cảnh: `look vague` (1387), `knife in my back` (10400), `products` của lý luận (39739). Các cách dùng quy ước cũng xuất hiện: `by any means`, `a bit over`.

- Nhiều FP trong mẫu là từ chức năng hoặc cách đọc địa điểm như `of`, `in`, `to`, `this`. Phải phân tích đúng target, không gán tính ẩn dụ của từ khác trong câu cho target.

- Các mẫu `hammer out` (7249), `short-handed` (28118), `from` (32529), `changes` (35964) cần đối chiếu tiêu chí chú giải. Không đổi gold chỉ vì cách đọc ban đầu khác corpus.

- Đầu vào tác giả là `lemma + sentence`; `target_loc` không dùng để đánh dấu vị trí, và chuỗi được cắt ở 150 token. Đây là đặc điểm triển khai cần kiểm chứng bằng thí nghiệm, chưa chứng minh là nguyên nhân của bất kỳ lỗi nào trong mẫu. Chưa đo truncation theo tokenizer cho từng mẫu.

- Chỉ có một seed và không có ablation hay đánh giá lại của người gán nhãn. Không quy chênh lệch với paper cho kiến trúc, trọng số lớp hoặc GPU chỉ từ bảng lỗi. Không suy mức tự tin từ nhãn dự đoán nhị phân.


Kiểm tra lại bằng [verify_results.py](verify_results.py); dữ liệu và hash trong [verification.json](verification.json). Giao thức, timing và cách chạy inference nằm trong [README](README.md).
