# Phân tích lỗi MelBERT trên VUA-18 và VUA-20

Báo cáo phân tích lỗi chi tiết cho mô hình **MelBERT** (`roberta-base`, 127.011.842 tham số) được trích xuất trực tiếp từ hai checkpoint đại diện (có F1 sát trung bình 5 seeds nhất) bằng script [scripts/export_predictions_and_errors.py](../scripts/export_predictions_and_errors.py):

- **VUA-18 (`seed_3`)**: Đánh giá toàn bộ **43.947 target token** (0 mẫu bị bỏ qua). Kết quả tính lại khớp tuyệt đối với `progress.json` (`max_abs_diff = 1,43e-6`): **P = 80,36% / R = 76,89% / F1 = 78,59% / Acc = 94,05%** (5-seed mean: F1 = 78,67 ± 0,37%; paper: 78,5%).
- **VUA-20 (`seed_4`)**: Đánh giá toàn bộ **22.196 target token** (0 mẫu bị bỏ qua). Kết quả tính lại khớp tuyệt đối với `progress.json` (`max_abs_diff = 4,77e-6`): **P = 77,05% / R = 68,63% / F1 = 72,60% / Acc = 90,71%** (5-seed mean: F1 = 72,58 ± 0,23%; paper: 72,3%).

---

## 1. Ma trận nhầm lẫn (Confusion Matrix) & Độ tự tin của lỗi

### 1.1. VUA-18 (`seed_3`, 43.947 token — 6.243 ẩn dụ / 14,21%)

| Nhãn thật \ Dự đoán | Nghĩa đen (0) | Ẩn dụ (1) | Tổng |
|---|---:|---:|---:|
| **Nghĩa đen (0)** | TN = **36.531** | FP = **1.173** | 37.704 |
| **Ẩn dụ (1)** | FN = **1.443** | TP = **4.800** | 6.243 |

- Tổng số lỗi: **2.616** (5,95%), trong đó **FN chiếm 55,16%** (bỏ sót 23,11% số ẩn dụ thật) và **FP chiếm 44,84%**.
- **Overconfidence**: **629 / 1.173 (53,6%) FP** có xác suất dự đoán `prob_metaphor >= 0,90`; **881 / 1.443 (61,1%) FN** có `prob_metaphor <= 0,10`.

### 1.2. VUA-20 (`seed_4`, 22.196 token — 3.982 ẩn dụ / 17,94%)

| Nhãn thật \ Dự đoán | Nghĩa đen (0) | Ẩn dụ (1) | Tổng |
|---|---:|---:|---:|
| **Nghĩa đen (0)** | TN = **17.400** | FP = **814** | 18.214 |
| **Ẩn dụ (1)** | FN = **1.249** | TP = **2.733** | 3.982 |

- Tổng số lỗi: **2.063** (9,29%), trong đó **FN chiếm 60,54%** (bỏ sót 31,37% số ẩn dụ thật) và **FP chiếm 39,46%**.
- **Overconfidence**: **446 / 814 (54,8%) FP** có `prob_metaphor >= 0,90`; **837 / 1.249 (67,0%) FN** có `prob_metaphor <= 0,10`.

---

## 2. Phân tích lỗi theo từ loại (POS) và lý giải chênh lệch VUA-18 vs VUA-20

| POS | VUA-18 (`n`) | VUA-18 P / R / F1 (%) | VUA-18 FP / FN | VUA-20 (`n`) | VUA-20 P / R / F1 (%) | VUA-20 FP / FN |
|---|---:|---:|---:|---:|---:|---:|
| **VERB** | 9.247 | 74,25 / 76,26 / **75,24** | 499 / 448 | 5.528 | 78,50 / 73,23 / **75,77** | 329 / 439 |
| **NOUN** | 8.583 | 77,97 / 64,99 / **70,89** | 237 / 452 | 8.503 | 77,39 / 66,95 / **71,79** | 277 / 468 |
| **ADJ** | 3.965 | 71,90 / 61,00 / **66,00** | 129 / 211 | 2.804 | 75,17 / 62,45 / **68,22** | 111 / 202 |
| **ADV** | 3.054 | 78,74 / 66,80 / **72,28** | 44 / 81 | 1.843 | 79,46 / 71,71 / **75,38** | 38 / 58 |
| **ADP** *(giới từ)* | 5.300 | 91,19 / 91,74 / **91,46** | 148 / 138 | 38 | 60,00 / 60,00 / 60,00 | 2 / 2 |
| **DET** *(từ hạn định)* | 4.118 | 89,86 / 95,23 / **92,47** | 45 / 20 | 1 | — | 0 / 0 |
| **PART** *(tiểu từ)* | 1.257 | 61,49 / 61,07 / **61,28** | 57 / 58 | 4 | — | 0 / 0 |
| **PROPN** *(danh từ riêng)* | 1.905 | 31,58 / 19,35 / **24,00** | 13 / 25 | 2.543 | 64,75 / 56,83 / **60,54** | 43 / 60 |

**Phát hiện quan trọng từ phân rã POS:**
1. **Tại sao F1 tổng của VUA-20 (72,60%) thấp hơn VUA-18 (78,59%) tới ~6 điểm?** Không phải do mô hình yếu hơn trên VUA-20 — thực tế trên cả 4 nhóm thực từ (`VERB`, `NOUN`, `ADJ`, `ADV`), F1 trên VUA-20 đều **cao hơn** VUA-18 (+0,5 đến +3,1 điểm). Sự chênh lệch hoàn toàn do **thành phần dữ liệu**: VUA-18 chứa lượng lớn giới từ (`ADP`: 1.670 ẩn dụ, F1 = **91,46%**) và từ hạn định (`DET`: 419 ẩn dụ, F1 = **92,47%**) — chiếm tới **33,5%** tổng số ẩn dụ và kéo điểm tổng lên cao; trong khi VUA-20 loại bỏ gần hết hư từ và chỉ giữ lại các thực từ khó hơn.
2. **Recall trên `NOUN` và `ADJ` thấp rõ rệt (61%–67%)**: Số lượng `FN` gấp gần đôi `FP` ở danh từ (VUA-18: 452 FN vs 237 FP; VUA-20: 468 FN vs 277 FP) và tính từ (211 FN vs 129 FP; 202 FN vs 111 FP).
3. **Suy giảm trên câu dài (`>= 80` từ)**:
   - VUA-18: tỷ lệ lỗi câu `< 80` từ = **5,94%** → câu `>= 80` từ = **7,76%** (+1,82 điểm).
   - VUA-20: tỷ lệ lỗi câu `< 80` từ = **9,24%** → câu `>= 80` từ = **13,61%** (+4,37 điểm).

---

## 3. Top từ vựng mắc lỗi nhiều nhất

- **VUA-18 — Top FP**: `with` (28), `at` (24), `to` (23), `get` (22), `in` (21), `on` (19), `that` (16), `up` (14), `got` (14), `that's` (14), `have` (13), `go` (10), `this` (10), `back` (9), `out` (9).
- **VUA-18 — Top FN**: `in` (38), `with` (21), `to` (16), `up` (15), `on` (14), `at` (13), `that` (11), `out` (10), `plant` (10), `got` (9), `from` (8), `negation` (8), `next` (7), `interest` (7), `go` (7), `back` (7), `pupils` (7), `foreclosure` (7).
- **VUA-20 — Top FP**: `go` (12), `get` (12), `take` (8), `got` (8), `back` (7), `see` (7), `great` (6), `little` (6), `bit` (6), `place` (6), `friendly` (6), `power` (5), `make` (5), `put` (5), `way` (5).
- **VUA-20 — Top FN**: `got` (16), `plant` (14), `get` (13), `back` (12), `go` (12), `foreclosure` (9), `autonomy` (9), `say` (8), `pupils` (8), `interests` (8), `negation` (8), `interest` (7), `said` (7), `call` (7), `world` (6), `inherited` (6).

---

## 4. Giải thích nguyên nhân ngôn ngữ và hạn chế kiến trúc MelBERT

Dựa trên 60 mẫu lỗi rút ngẫu nhiên cố định (`seed=42`: 30 mẫu VUA-18 tại [errors_30_sample_vua18.csv](errors_30_sample_vua18.csv) và 30 mẫu VUA-20 tại [errors_30_sample_vua20.csv](errors_30_sample_vua20.csv)), các lỗi của MelBERT tập trung vào **5 nhóm nguyên nhân chính**:

### Nhóm 1: Ẩn dụ quy ước / Ẩn dụ chết (Conventionalized & Dead Metaphors) & Thuật ngữ học thuật → *False Negative chiếm đa số*
- **Biểu hiện**: Mô hình bỏ sót với xác suất cực thấp (`prob < 0,10`) các danh từ/động từ/tính từ có nguồn gốc ẩn dụ theo chuẩn MIPVU nhưng đã trở nên hoàn toàn quen thuộc trong văn viết hiện đại hoặc văn bản học thuật:
  - *VUA-18*: `FN04` (`suggesting`, `prob=0,0017`: *"theories **suggesting** a link..."* — nhân hóa chủ ngữ vô tri *theories*), `FN07` (`skeleton`, `prob=0,0773`: *"**skeleton** façade and nave"* — ẩn dụ kiến trúc), `FN01` (`part`), `FN09` (`pure`), `FN10` (`political`), `FN11` (`extensive`), `FN14` (`motifs`), `FN15` (`able`).
  - *VUA-20*: `FN01` (`growth`, `prob=0,0236`: *"model of organic **growth**"* trong triết học Sartre), `FN04` (`achieved`, `prob=0,1003`), `FN07` (`indicate`, `prob=0,0086`), `FN08` (`false`, `prob=0,0370`), `FN12` (`masses`, `prob=0,2552`), `FN13` (`occurs`, `prob=0,0102`), `FN14` (`negation`, `prob=0,0138`), `FN15` (`QUESTION`, `prob=0,0047`).
  - Lặp lại hệ thống ở Top FN trên cả hai tập: `plant` (*nhà máy công nghiệp* mở rộng từ *thực vật* — 10 lần ở VUA-18, 14 lần ở VUA-20), `pupils`, `foreclosure`, `interests`, `autonomy`, `negation`.
- **Nguyên nhân từ kiến trúc MelBERT**: Nhánh **MIP** dùng vector của từ đứng cô lập (`input_ids_2` qua RoBERTa) để xấp xỉ *nghĩa cơ bản/nghĩa đen* (basic meaning). Tuy nhiên, RoBERTa biểu diễn từ theo **tần suất phân bố trong corpus pretraining** chứ không phải nghĩa gốc từ nguyên theo từ điển MIPVU. Với *plant (nhà máy)*, *theories suggesting*, *masses*, *occurs*, nghĩa trừu tượng/quy ước đã thống trị sẵn trong vector cô lập, khiến khoảng cách ngữ nghĩa `MIP(target_isolated, target_contextual)` rất nhỏ → mô hình phân loại nhầm thành nghĩa đen.

### Nhóm 2: Động từ nhẹ (Light Verbs) & Cụm động từ (Phrasal Verbs / MWE) → *Gây lỗi ở cả FP và FN*
- **Biểu hiện**: Các từ `get/got`, `go`, `take`, `make`, `put`, `back`, `have`, `out`, `up`, `about` đồng thời đứng đầu cả bảng FP lẫn FN.
  - *VUA-18*: `FP03` (`get`: *"**get** that done"*), `FP04` (`lost`: *"**lost** out"*), `FP05` (`about`, PART: *"bring **about**"*), `FP06` (`out`, PART: *"sounding him **out**"*), `FN03` (`presents`: *"**presents** us with"*), `FN08` (`fetch`: *"**fetch** them in"*), `FN12` (`clean`: *"**clean** up"*).
  - *VUA-20*: `FP06` (`set`: *"**set** about imitating"*), `FN02` (`go`: *"rather than **go** second"*), `FN03` (`made`: *"**made** out it got lost"*), `FN05` (`fetch`: *"**fetch** them in"*).
- **Nguyên nhân từ kiến trúc MelBERT**:
  1. MelBERT gán nhãn độc lập từng token (`target_mask` chỉ phủ 1 từ), trong khi nghĩa ẩn dụ của cụm động từ (*bring about, sound out, make out, clean up*) là nghĩa không hợp thành (non-compositional) trải trên cả cụm.
  2. Trong hội thoại khẩu ngữ (`kb7`, `kbh`), câu rất ngắn hoặc bị lắp lặp (`VUA-18 FN05`, `FN13`: *"Struggled **with** it a little"*; `VUA-20 FN02`: *"rather than **go** second"*), khiến `pooled_output` của nhánh **SPV** thiếu ngữ cảnh để phân biệt đối tượng cụ thể hay trừu tượng.

### Nhóm 3: Giới từ không gian–trừu tượng & Ranh giới gán nhãn mơ hồ (Chủ yếu trên VUA-18)
- **Biểu hiện**: `with, in, on, to, at, up, out, under` chiếm phần lớn số lỗi tuyệt đối trên VUA-18 (`FP08` `to`, `FP09` `under`, `FP10` `up`, `FP13` `in`, `FN02` `down`, `FN13` `with`).
- **Nguyên nhân**: Hư từ không có một nghĩa vật lý cô lập ổn định để nhánh MIP khai thác; đồng thời ở ranh giới giữa không gian vật lý và ẩn dụ (như `FP09`: *"alone **under** the careless profusion of the stars"* — nghĩa đen về vị trí *dưới bầu trời sao*, nhưng cụm danh từ đi sau mang tính ẩn dụ), nhánh SPV dễ bị đánh lừa.

### Nhóm 4: Nghĩa đen trong ngữ cảnh ít gặp & Lan truyền ẩn dụ xung quanh (Context Contamination & Lexical Prior) → *False Positive độ tự tin cao*
- **Biểu hiện**: Mô hình gán nhầm nhãn ẩn dụ với `prob > 0,87` cho những từ hoàn toàn mang nghĩa đen:
  - *VUA-20 `FP02`* (`bull`, `prob=0,9437`): *"He was supposed to deliver a **bull** to the district officer..."* — Con bò đực thật, nhưng cụm *deliver a bull to the district officer* hiếm gặp trong corpus hiện đại khiến nhánh **SPV** coi là vi phạm chọn lọc ngữ nghĩa.
  - *VUA-20 `FP11`* (`passes`, `prob=0,8917`): *"This piece of wood **passes** right through Turnbull, so that he is skewered."* — Xuyên qua về mặt vật lý, nhưng collocation *passes through [người]* thường là ẩn dụ trong dữ liệu huấn luyện.
  - *VUA-20 `FP13`* (`fought`, `prob=0,9654`): *"Our people also **fought** the Germans."* — Nghĩa đen chiến đấu quân sự, nhưng từ *fight/fought* bị thiên lệch nhãn ẩn dụ cao trong tập train VUA (*fight inflation/crime/disease*).
  - *VUA-18 `FP12`* (`guard`, `prob=0,8763`): *"Now they **guard** the body, which is motionless in a lake of blood... drunk by the thirsty, insatiable soil."* — Động từ `guard` mang nghĩa đen, nhưng các ẩn dụ đậm đặc ở vế sau (*lake of blood, drunk by the thirsty, insatiable soil*) làm nhiễu vector câu `pooled_output` của nhánh SPV.

### Nhóm 5: Nhiễu tiền xử lý / Nhãn POS gốc & Hạn chế của `use_local_context`
- **Nhiễu nhãn POS đầu vào (`use_pos=True`)**: MelBERT nối trực tiếp nhãn POS vào chuỗi đầu vào (`segment_ids=3`). Trong mẫu rút ngẫu nhiên của VUA-20 có tới **3/15 mẫu FP bị gán sai POS ngay trong tập dữ liệu gốc**:
  - `FP04`: `underlie` bị gán `ADJ` (thực tế là VERB: *"assumptions which **underlie** such theorizing"*).
  - `FP10`: `poses` bị gán `NOUN` (thực tế là VERB: *"when he **poses** the question"*).
  - `FP15`: `palls` bị gán `NOUN` (thực tế là VERB: *"Such writing rapidly **palls**"*).
- **Dính dấu câu ở token VUA-18**: Ví dụ `FP14` (`divide.` dính dấu chấm) làm tách subtoken BPE khác với từ cô lập chuẩn `divide`.
- **Cắt ngữ cảnh cục bộ bằng dấu phẩy**: `use_local_context=True` tách biên ngữ cảnh cục bộ (`segment_ids=2`) chỉ dựa trên dấu phẩy `,`. Trong câu học thuật dài nhiều mệnh đề (`cty-fragment03`, `ecv-fragment05`), dấu phẩy thường ngăn cách mệnh đề phụ/chêm xen chứ không phản ánh cấu trúc vị ngữ–tham tố, dẫn đến tỷ lệ lỗi tăng rõ rệt ở câu `>= 80` từ.
- **Overconfidence**: `class_weight=3` kết hợp với hành vi tắt dropout (`model.eval()`) từ epoch 2–3 trong `main.py` gốc khiến phân phối xác suất đầu ra quá sắc (overconfident) trên cả những ca dự đoán sai.

---

## 5. Danh sách 30 mẫu lỗi VUA-18 (`seed_3`, `sample_seed=42`)

Chi tiết đầy đủ nằm tại [errors_30_sample_vua18.csv](errors_30_sample_vua18.csv).

### 15 False Positives (dự đoán ẩn dụ, nhãn thật nghĩa đen)
- **FP01** (`then`, ADV, `p=0.943`): *It is **then** a matter of preference whether you say...* — Hư từ/trạng từ suy luận logic, ranh giới gán nhãn.
- **FP02** (`supplement`, VERB, `p=0.628`): *...on which the interest would help **supplement** their pensions.* — Nghĩa đen bổ sung tài chính; bị nhầm do đứng cạnh ẩn dụ `nest-egg`.
- **FP03** (`get`, VERB, `p=0.985`): *...carry on trussing and **get** that done.* — Light verb `get` trong khẩu ngữ.
- **FP04** (`lost`, VERB, `p=0.980`): *...why the ambulance workers have **lost** out.* — Phrasal verb `lose out` & ranh giới gán nhãn.
- **FP05** (`about`, PART, `p=0.955`): *...continually bring **about** the unity...* — Tiểu từ trong phrasal verb `bring about`.
- **FP06** (`out`, PART, `p=0.952`): *...worth sounding him **out** as to how far he'll take* — Tiểu từ trong phrasal verb `sound out`.
- **FP07** (`creates`, VERB, `p=0.800`): *The dialectic is the law of totalization which **creates** several collectivities...* — Chủ ngữ trừu tượng (`law of totalization`) kích hoạt SPV.
- **FP08** (`to`, ADP, `p=0.977`): *...refuse to give **to** the Third World...* — Giới từ hướng đích chuẩn, bị nhiễu bởi ẩn dụ `food mountains` trước đó.
- **FP09** (`under`, ADP, `p=0.592`): *I like to be alone **under** the careless profusion of the stars...* — Nghĩa không gian đen nhưng đứng cạnh cụm từ ẩn dụ `careless profusion`.
- **FP10** (`up`, ADP, `p=0.930`): *...even **up** to getting himself killed by a lion.* — Giới từ/cụm cố định `up to`.
- **FP11** (`means`, VERB, `p=0.593`): *That **means** both that there is a dialectical meaning...* — Câu triết học trừu tượng dài.
- **FP12** (`guard`, VERB, `p=0.876`): *Now they **guard** the body, which is motionless in a lake of blood... drunk by the thirsty, insatiable soil.* — Lan truyền ẩn dụ từ phần sau câu.
- **FP13** (`in`, ADP, `p=0.988`): *...a tram that has more **in** common with...* — Cụm cố định `in common`.
- **FP14** (`divide.`, NOUN, `p=0.979`): *...narrower than even the sex **divide.*** — Dính dấu câu + thiên lệch từ vựng `divide`.
- **FP15** (`have`, VERB, `p=0.947`): *Taylors **have** a certain amount of stock...* — Light verb sở hữu nghĩa đen.

### 15 False Negatives (bỏ sót ẩn dụ thật)
- **FN01** (`part`, NOUN, `p=0.292`): *...the whole is entirely present in the **part** as its present meaning...* — Ẩn dụ quy ước trong triết học, câu rất dài.
- **FN02** (`down`, ADV, `p=0.282`): *...parading slowly up and **down** in front of the clients...* — Cụm hướng không gian `up and down` dùng bóng/cách điệu.
- **FN03** (`presents`, VERB, `p=0.101`): *What Andrew Motion **presents** us with here is a static and humourless mood-piece...* — Ẩn dụ quy ước của `present` (trình bày tác phẩm nghệ thuật).
- **FN04** (`suggesting`, VERB, `p=0.002`): *...problem faced by theories **suggesting** a link...* — Nhân hóa học thuật quá quen thuộc khiến MIP không thấy độ lệch.
- **FN05** (`feel`, VERB, `p=0.247`): *...I do have to buy a **feel** a bit of, I feel a bit dizzy...* — Câu hội thoại lắp lặp/nhiễu ngữ pháp.
- **FN06** (`moving`, VERB, `p=0.058`): *But if he was **moving** to London his new fashion house would soon be a talking point.* — Nghĩa chuyển địa điểm kinh doanh/sinh sống quy ước.
- **FN07** (`skeleton`, NOUN, `p=0.077`): *...the **skeleton** façade and nave of a rather pompous and unfinished 18th-century abbey.* — Ẩn dụ kiến trúc (bộ khung công trình).
- **FN08** (`fetch`, VERB, `p=0.073`): *...he'd already said he'd **fetch** them in on Tuesday.* — Cụm động từ hội thoại `fetch in`.
- **FN09** (`pure`, ADJ, `p=0.441`): *...irreducible to a **pure** abstract unity...* — Ẩn dụ quy ước `pure` (thuần túy trừu tượng vs tinh khiết vật lý).
- **FN10** (`political`, ADJ, `p=0.005`): *...history constitutes, we might say today, a **political** unconscious.* — Kết hợp khái niệm trừu tượng học thuật.
- **FN11** (`extensive`, ADJ, `p=0.230`): *...unexposed through movies or **extensive** TV interviews...* — Ẩn dụ quy ước từ không gian vật lý sang mức độ/tần suất.
- **FN12** (`clean`, VERB, `p=0.116`): *...acting as a disincentive for companies to **clean** up.* — Cụm động từ `clean up` (dọn sạch/khắc phục ô nhiễm).
- **FN13** (`with`, ADP, `p=0.477`): *Struggled **with** it a little* — Câu quá ngắn, thiếu ngữ cảnh phân giải `it`.
- **FN14** (`motifs`, NOUN, `p=0.059`): *Biblical **motifs** recur — some art-experts call them sermons in stone...* — Thuật ngữ nghệ thuật quy ước.
- **FN15** (`able`, ADJ, `p=0.131`): *The crews are **able** to resuscitate heart attack patients...* — Tính từ rất phổ biến, ẩn dụ hóa nhẹ theo MIPVU.

---

## 6. Danh sách 30 mẫu lỗi VUA-20 (`seed_4`, `sample_seed=42`)

Chi tiết đầy đủ nằm tại [errors_30_sample_vua20.csv](errors_30_sample_vua20.csv).

### 15 False Positives
- **FP01** (`constituted`, VERB, `p=0.544`): *...within such a **constituted** social system...* — Câu triết học dài, xác suất sát ngưỡng 0,5.
- **FP02** (`bull`, NOUN, `p=0.944`): *...supposed to deliver a **bull** to the district officer...* — Nghĩa đen (bò đực) nhưng collocation hiếm làm SPV báo nhầm.
- **FP03** (`contrast`, NOUN, `p=0.978`): *The **contrast** between the two American girls was almost painful...* — Từ trừu tượng đứng cạnh tính từ ẩn dụ `painful`.
- **FP04** (`underlie`, **POS sai: ADJ**, `p=0.894`): *...basic ideas and assumptions which **underlie** such theorizing.* — Nhiễu POS gốc (động từ bị gán ADJ) + ranh giới gán nhãn.
- **FP05** (`present`, ADJ, `p=0.959`): *...used to explain **present** patterns of crime.* — Nghĩa thời gian thông thường nhưng bị nhầm do `present` có nhiều nghĩa không gian/trừu tượng.
- **FP06** (`set`, VERB, `p=0.559`): *...and **set** about imitating it...* — Phrasal verb `set about`.
- **FP07** (`attend`, VERB, `p=0.981`): *...he is able to **attend** to his own refinement.* — Thiên lệch từ vựng của `attend to` với đối tượng trừu tượng `refinement`.
- **FP08** (`hoardings`, NOUN, `p=0.872`): *...a set which resembles a pile-up of roadside **hoardings**...* — So sánh hiển ngôn (*resembles* — simile/literal target) nhưng MelBERT gán ẩn dụ.
- **FP09** (`easier`, ADJ, `p=0.509`): *...returns instead to the much **easier** case of sub-groups.* — Câu triết học dài, sát ngưỡng 0,5.
- **FP10** (`poses`, **POS sai: NOUN**, `p=0.994`): *...when he **poses** the question...* — Nhiễu nhãn POS gốc (VERB bị gán NOUN).
- **FP11** (`passes`, VERB, `p=0.892`): *This piece of wood **passes** right through Turnbull, so that he is skewered.* — Chuyển động vật lý nghĩa đen nhưng collocation *passes through [người]* bị thiên lệch ẩn dụ.
- **FP12** (`far`, ADV, `p=0.990`): *...there was **far** more bitchiness... and Paula was **far** from popular.* — Trạng từ chỉ mức độ `far` (ranh giới nhãn MIPVU).
- **FP13** (`fought`, VERB, `p=0.965`): *Our people also **fought** the Germans.* — Nghĩa đen chiến tranh nhưng `fought` bị thiên lệch ẩn dụ mạnh trong tập train.
- **FP14** (`tricks`, NOUN, `p=0.902`): *There were new **tricks** of modelling to be learned too...* — Nghĩa quy ước (*mẹo nghề nghiệp*), ranh giới nhãn.
- **FP15** (`palls`, **POS sai: NOUN**, `p=0.982`): *Such writing rapidly **palls**...* — Nhiễu nhãn POS gốc (VERB bị gán NOUN) + từ hiếm.

### 15 False Negatives
- **FN01** (`growth`, NOUN, `p=0.024`): *...model of organic **growth** or process...* — Ẩn dụ sinh học dùng trong lý thuyết lịch sử, câu rất dài.
- **FN02** (`go`, VERB, `p=0.093`): *rather than **go** second ,* — Câu khẩu ngữ siêu ngắn (4 từ), thiếu ngữ cảnh.
- **FN03** (`made`, VERB, `p=0.052`): *...I kind of **made** out it got lost in the post.* — Phrasal verb `make out` (bịa chuyện/làm ra vẻ).
- **FN04** (`achieved`, VERB, `p=0.100`): *...his company **achieved** destruction of at least 99.9999 per cent...* — Ẩn dụ quy ước (`achieve` đi với `destruction`).
- **FN05** (`fetch`, VERB, `p=0.100`): *...he'd **fetch** them in on Tuesday.* — Cụm động từ hội thoại `fetch in` (trùng với VUA-18 FN08).
- **FN06** (`long`, ADV, `p=0.186`): *...feeling the **long** hard pressure of ocean waves...* — Chuyển nghĩa không gian → thời lượng (`long`).
- **FN07** (`indicate`, VERB, `p=0.009`): *She is the child of this paper unless I **indicate** otherwise.* — Ẩn dụ quy ước học thuật (`indicate` = chỉ ra).
- **FN08** (`false`, ADJ, `p=0.037`): *...some ground for distinguishing between men and women is **false** or irrelevant...* — Câu triết học rất dài (75+ từ).
- **FN09** (`sheer`, ADJ, `p=0.023`): *...by **sheer** chance and law of averages...* — Cụm cố định `sheer chance` (nghĩa đen của *sheer* là mỏng/dốc đứng).
- **FN10** (`message`, NOUN, `p=0.016`): *...only if a clear **message** can be communicated to the Hong Kong people...* — Ẩn dụ quy ước chính trị (`clear message`).
- **FN11** (`top`, NOUN, `p=0.377`): *...a seat at the **top** table at the European Community...* — Ẩn dụ vị trí quyền lực (`top table`).
- **FN12** (`masses`, NOUN, `p=0.255`): *...prevented any clear self-consciousness among the **masses**.* — Ẩn dụ chết/quy ước (`masses` = quần chúng nhân dân), câu dài 70+ từ.
- **FN13** (`occurs`, VERB, `p=0.010`): *The degeneration **occurs**...* — Động từ học thuật quy ước quá phổ biến.
- **FN14** (`negation`, NOUN, `p=0.014`): *...the threat that the **negation** of a negation may produce...* — Thuật ngữ triết học lặp lại 8 lần trong Top FN.
- **FN15** (`QUESTION`, NOUN, `p=0.005`): *THE **QUESTION** of just who would even want to be a partner with the US was underlined...* — Viết hoa toàn bộ (`QUESTION`) + ẩn dụ hóa khái niệm (*the question was underlined*).

---

## 7. Tệp minh chứng đã xuất

- Script suy luận & trích xuất lỗi (đã kiểm chứng tương đương toán học `max_abs_diff < 1e-5`): [scripts/export_predictions_and_errors.py](../scripts/export_predictions_and_errors.py)
- Dự đoán từng dòng đầy đủ: [predictions_vua18_test.tsv](predictions_vua18_test.tsv) (43.947 dòng), [predictions_vua20_test.tsv](predictions_vua20_test.tsv) (22.196 dòng)
- Bảng điểm theo POS: [metrics_by_pos_vua18.csv](metrics_by_pos_vua18.csv), [metrics_by_pos_vua20.csv](metrics_by_pos_vua20.csv)
- Thống kê lỗi đầy đủ (JSON): [error_stats_vua18.json](error_stats_vua18.json), [error_stats_vua20.json](error_stats_vua20.json)
- 30 mẫu lỗi từng tập: [errors_30_sample_vua18.csv](errors_30_sample_vua18.csv), [errors_30_sample_vua20.csv](errors_30_sample_vua20.csv)
