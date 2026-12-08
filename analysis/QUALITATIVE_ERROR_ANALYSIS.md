# Qualitative Error Analysis: Shared Errors in VUA-All

> **Trạng thái:** Bản phân tích làm việc để chuẩn bị báo cáo. Đây là phân tích định tính có định hướng dựa trên 24 trường hợp được chọn từ 649 lỗi chung; **không phải** một đợt tái gán nhãn corpus chính thức hoặc một nghiên cứu độ tin cậy liên đánh giá viên.

## 1. Mục tiêu và phạm vi

Phần này xem xét các trường hợp mà cả bảy hệ thống trong shared benchmark đều dự đoán sai trên cùng target. Trong 24 ví dụ được chọn, 12 trường hợp là false positive (gold = 0, cả bảy mô hình dự đoán 1) và 12 trường hợp là false negative (gold = 1, cả bảy mô hình dự đoán 0).

Mục tiêu không phải xác định lại nhãn của VUA-All, cũng không phải suy ra nguyên nhân nội tại của từng kiến trúc. Mục tiêu là dùng ví dụ ngôn ngữ cụ thể để nhận diện những thách thức có thể quan sát được đối với word-level metaphor detection: ranh giới đơn vị từ vựng, nghĩa của biểu thức đa từ, nghĩa quy ước/polysemy, việc suy ra miền quy chiếu và các trường hợp cần ngữ cảnh rộng hơn.

Mẫu 24 trường hợp được chọn có phân tầng theo loại lỗi và POS từ tập 649 lỗi chung, với các câu đã chọn không trùng nội dung sau chuẩn hóa. Đây là mẫu phục vụ khảo sát định tính, không phải mẫu ngẫu nhiên đại diện để ước lượng tần suất các hiện tượng trong toàn bộ test set. Vì vậy, các quan sát dưới đây không được diễn giải thành tỷ lệ phổ biến trong VUA-All.

## 2. Cơ sở phân tích ngôn ngữ

MIPVU yêu cầu xác định lexical unit, diễn giải nghĩa trong ngữ cảnh, xác định nghĩa cơ bản hơn trong những ngữ cảnh khác, rồi xem hai nghĩa có đủ khác biệt nhưng vẫn có thể được hiểu thông qua so sánh hay không. MIPVU còn bổ sung nhóm direct metaphor-related uses, vì thế không phải mọi nhãn metaphor đều đòi hỏi một tương phản basic–contextual sense giống indirect metaphor. Không thể đánh dấu một token là ẩn dụ chỉ vì nghĩa của nó trừu tượng hoặc xuất hiện trong một cụm có sắc thái bóng.

Một vấn đề đặc biệt quan trọng với bài toán word-level là đơn vị dùng để đánh giá. MIPVU lấy lexical unit làm cấp độ phân tích, nhưng việc gom một chuỗi nhiều từ thành một lexical unit không tự động áp dụng cho mọi idiom hay collocation. Các biểu thức đủ quy ước hóa có thể được gom thành một đơn vị theo những tiêu chí như một referent thống nhất, POS/dictionary entry; nhiều chuỗi không-compositional khác vẫn được tách thành các lexeme để đánh giá. Riêng hướng dẫn VUA Amsterdam Metaphor Corpus ghi rõ một khác biệt thực hành: quy trình MIPVU dùng cho corpus xem phrasal verbs, conventionalized compounds và polywords là một đơn vị, nhưng phiên bản corpus trực tuyến theo phân đoạn BNC nên một số trường hợp vẫn được thể hiện thành nhiều token. Vì vậy, với `take place`, `swallow up`, `in your own right` và `get rid of`, cần kiểm tra đúng quy tắc phân đoạn/annotation của dữ liệu trước khi kết luận target token và lexical unit trùng hay không.

MIPVU cũng phân biệt indirect metaphor với direct metaphor-related uses. Ở direct metaphor, nghĩa cơ bản của từ có thể vẫn được giữ, nhưng từ/cụm được đặt vào một so sánh hoặc chuyển miền trực tiếp, nên không nhất thiết có tương phản basic–contextual sense như indirect metaphor. Q19 (`heifers`) gợi một chuyển miền động vật–con người, nhưng để gán chính xác nhãn MIPVU (direct MRW hay loại khác) cần xem ngữ cảnh đầy đủ và các quy tắc annotation cụ thể.

## 3. Rà soát 24 trường hợp

### 3.1 False positives: gold = non-metaphor, cả bảy mô hình dự đoán metaphor

| ID | Target / POS | Ngữ cảnh được ghi nhận | Diễn giải thận trọng | Giá trị sử dụng |
|---|---|---|---|---|
| Q01 | `little` / ADJ | `a little letter` trong câu/đoạn lời ca | `little` có thể chỉ kích thước hoặc sắc thái thân mật/đánh giá. Chưa thấy tương phản nghĩa cơ bản–ngữ cảnh đủ rõ để xem đây là ẩn dụ. | Thấp; ví dụ âm tính tương đối trực tiếp, không giải thích được nhiều về giới hạn mô hình. |
| Q02 | `with` / ADP | Câu bị cắt ở đoạn `As with a new one you'll probably ... get four, five, six, seven` | Ngữ cảnh bị thiếu làm khó xác định quan hệ cú pháp-ngữ nghĩa của giới từ. Không nên diễn giải như một hiện tượng ẩn dụ độc lập. | Loại khỏi ví dụ chính; thiếu ngữ cảnh. |
| Q03 | `at` / ADP | Cụm `guns at you` | `at` biểu thị quan hệ hướng/đích trong cấu trúc không gian hoặc hành động; bản thân target chưa cho thấy chuyển nghĩa. Có thể là một false positive khó hiểu, nhưng không đủ bằng chứng để gắn với một cơ chế cụ thể. | Dự phòng nếu cần minh họa lỗi false positive ở function word. |
| Q04 | `this` / DET | Demonstrative `this` trong ngữ cảnh diễn ngôn | Đại từ chỉ định chỉ trở thành implicit metaphor-related word trong những quan hệ hồi chỉ thích hợp với một ẩn dụ trước đó; không thể đánh giá riêng `this` khi thiếu tiền ngữ và diễn ngôn rộng. | Loại khỏi phân tích chính; cần antecedent. |
| Q05 | `closing` / NOUN | `record closing level` trong ngữ cảnh tài chính | `closing` thuộc cách gọi quy ước cho mức đóng cửa/đóng phiên. Đây có thể là nghĩa chuyên ngành hoặc chuyển nghĩa đã lexicalize, nhưng phần ngữ cảnh hiện có chưa chứng minh một phép ánh xạ ẩn dụ đang hoạt động. | Dự phòng; hữu ích nếu báo cáo muốn nêu thách thức của ngôn ngữ chuyên ngành. |
| Q06 | `power` / NOUN | `borrowing power` | `power` biểu thị năng lực/khả năng vay vốn. Nghĩa này có thể có quan hệ lịch sử/khái niệm với sức mạnh, nhưng không nên mặc định mọi nghĩa trừu tượng của `power` đều là ẩn dụ theo MIPVU. | Dự phòng; có thể minh họa ranh giới giữa polysemy quy ước và ẩn dụ đang hoạt động. |
| Q07 | `place` / NOUN | `takes place` | Trong biểu thức `take place`, nghĩa toàn cụm là “diễn ra/xảy ra”, không đơn giản là “chiếm một vị trí”. Nếu annotation được thực hiện ở mức lexical unit, phải xem xét biểu thức đa từ; nếu chỉ đọc riêng token `place`, rất dễ lẫn nghĩa của cụm với nghĩa của thành tố. | Có giá trị cao cho vấn đề unit-of-analysis, nhưng không dùng để khẳng định gold sai hoặc mô hình đã phân tích sai cụm. |
| Q08 | `up` / PART | `swallow up` | `up` là particle trong phrasal verb. Nghĩa hoàn chỉnh/tiêu thụ/hấp thụ (nếu được kích hoạt trong ngữ cảnh câu) thuộc về cả cấu trúc `swallow up`; không thể tự động gán tính ẩn dụ của cả cụm cho riêng particle `up`. | **Ứng viên chính.** Minh họa rõ sự lệch giữa ý nghĩa của biểu thức và target token. Cần giữ nguyên target là `up`. |
| Q09 | `see` / VERB | `see any cash payment` | `see` có thể được dùng theo nghĩa gặp/nhận/trải nghiệm một khoản thanh toán thay vì tri giác bằng thị giác. Đây là trường hợp polysemy hoặc nghĩa quy ước; chỉ khi xác định được nghĩa cơ bản và phép so sánh đang hoạt động mới có thể gọi là ẩn dụ. | Dự phòng; cần toàn câu để xác định nghĩa chính xác. |
| Q10 | `getting` / VERB | Câu nói có lặp: `it was getting it was getting oppressive` | `getting` trong `getting oppressive` nhiều khả năng là động từ nối/chỉ sự chuyển sang trạng thái “trở nên ngột ngạt”. Câu có disfluency/lặp lời, có thể làm tín hiệu ngữ cảnh kém ổn định. | Không dùng làm ví dụ chính; có giá trị hơn như cảnh báo về dữ liệu hội thoại và disfluency. |
| Q11 | `got` / VERB | `she's got precious little else going for her` | `got` có vẻ mang nghĩa sở hữu trong `have got`; sắc thái không thành công/điểm mạnh nằm phần lớn ở biểu thức `going for her`. Đây là ví dụ về nguy cơ quy gán sắc thái của cụm lân cận cho token target. | Dự phòng; có ích cho vấn đề context spillover nhưng chưa đủ mạnh. |
| Q12 | `turns` / VERB | `Rationality turns into narrow intellectualism` | `turn into` diễn tả chuyển trạng thái trừu tượng (“trở thành”), có quan hệ với nghĩa chuyển hướng/biến đổi vật lý của `turn`. Nghĩa này đã rất quy ước; việc gold gán non-metaphor cho thấy ranh giới giữa nghĩa chuyển tiếp lexicalized và ẩn dụ đồng đại không đơn giản. | **Ứng viên chính.** Phân tích như trường hợp ranh giới nghĩa, không gọi nhãn gold là sai. |

### 3.2 False negatives: gold = metaphor, cả bảy mô hình dự đoán non-metaphor

| ID | Target / POS | Ngữ cảnh được ghi nhận | Diễn giải thận trọng | Giá trị sử dụng |
|---|---|---|---|---|
| Q13 | `automatic` / ADJ | `automatic across-the-board cuts` | Trong cụm này, `automatic` có thể chỉ một quy tắc/cơ chế được áp dụng tự động. Nghĩa ẩn dụ không rõ từ ngữ cảnh hiện có. | Không dùng làm bằng chứng mô hình bỏ sót ẩn dụ nếu chưa kiểm tra lại toàn văn và hướng dẫn annotation. |
| Q14 | `bottom` / ADJ | `far bottom corner` | Có vẻ là mô tả vị trí không gian theo nghĩa đen. Gold=1 khiến trường hợp này cần kiểm tra lại ngữ cảnh rộng và quy tắc gán nhãn. | Loại khỏi ví dụ chính; ứng viên kiểm tra bất đồng nhãn. |
| Q15 | `Clearly` / ADV | `Clearly, we are getting further ...` | `clearly` mang nghĩa nhận thức/nhận định (“hiển nhiên/rõ ràng”), không phải độ rõ nhìn thấy bằng mắt. Có thể phân tích theo quan hệ từ sự rõ ràng của tri giác sang khả năng hiểu/đánh giá một mệnh đề. Đây là một nghĩa quy ước, nên cần đối chiếu từ điển trước khi khẳng định phân loại MIPVU. | **Ứng viên chính có điều kiện.** Minh họa thách thức của nghĩa ẩn dụ quy ước/đa nghĩa. |
| Q16 | `mouth` / NOUN | `gaping mouth` | Nếu referent là miệng sinh vật thì nghĩa là literal; nếu là cửa hang, lỗ mở hay một vật thể thì có thể là phép chuyển nghĩa từ bộ phận cơ thể sang phần mở của vật thể. Cụm hiện có không đủ xác định referent. | Tạm loại; phải có ngữ cảnh diễn ngôn rộng hơn. |
| Q17 | `Stack` / NOUN | Ngữ cảnh có `Stack emissions` | Nếu `stack` chỉ ống khói/ống xả công nghiệp thì có thể là nghĩa literal. Việc viết hoa và cụm chuyên ngành làm tăng nhu cầu xem câu đầy đủ, POS và nguồn gán nhãn. | Không dùng làm ví dụ chính; cần kiểm tra liệu đây là thuật ngữ kỹ thuật hoặc vấn đề annotation. |
| Q18 | `right` / NOUN | `in your own right` | `in one's own right` là biểu thức cố định chỉ tư cách/thành tựu/giá trị độc lập của một người. Nghĩa cụm không được suy trực tiếp từ nghĩa không gian “bên phải”; vì vậy cần xác định lexical unit và nghĩa từ điển trước khi kết luận target `right` là ẩn dụ. | **Ứng viên phụ.** Có giá trị cho biểu thức cố định nhưng phân loại ẩn dụ chưa chắc chắn. |
| Q19 | `heifers` / NOUN | `you two were ... little heifers` (dùng để nói về người) | `heifers` vốn chỉ bò cái non nhưng được áp dụng để gọi người. Nếu ngữ cảnh xác nhận người được nói đến là hai người chứ không phải động vật, đây là một trường hợp chuyển miền trực tiếp/so sánh hàm ẩn rất rõ: danh từ giữ nghĩa cơ bản về động vật nhưng được dùng để định danh con người. Cần đọc sắc thái (miệt thị, trêu đùa hay thân mật) từ ngữ cảnh rộng, nhưng sắc thái không xóa đi phép chuyển miền. | **Ví dụ FN mạnh nhất.** Minh họa mô hình cần liên kết target với loại thực thể mà nó đang định danh. |
| Q20 | `interests` / NOUN | `approached through these interests` | `interests` có thể chỉ mối quan tâm, lĩnh vực quan tâm hoặc lợi ích. Các nghĩa này khá quy ước; chưa thấy bằng chứng rõ về một basic sense và contextual sense có tương phản/tương đồng theo MIPVU. | Không dùng làm ví dụ chính; cần ngữ cảnh để biết nghĩa nào đang được dùng. |
| Q21 | `Aled` / PROPN | `Aled Jones types` | Tên riêng được dùng để gợi một kiểu người/nhóm người. Đây có thể là phép quy chiếu metonymic, stereotype hoặc dùng tên riêng làm đại diện cho một lớp người; không mặc nhiên là ẩn dụ từ vựng. | Không dùng làm ví dụ chính; phân loại hiện tượng tu từ còn tranh luận. |
| Q22 | `rid` / VERB | `get rid of her` | `get rid of` là biểu thức cố định mang nghĩa loại bỏ/thoát khỏi một người hoặc vật. Cần xác định liệu MIPVU xem thành tố nào là lexical unit được mã hóa; nghĩa toàn cụm không tự động chứng minh riêng `rid` là ẩn dụ. | **Ứng viên phụ.** Hữu ích cho ranh giới lexical unit, nhưng không đủ chắc để là ví dụ FN trung tâm. |
| Q23 | `handle-shaped` / POS trong dữ liệu là VERB | `handle-shaped ears` | Cụm có vẻ mô tả đôi tai có hình dáng giống tay cầm. Đây có thể là phép so sánh hình dạng trực tiếp hoặc compound mô tả tương đồng hình học, không nhất thiết là indirect metaphor. POS=VERB trong dữ liệu không khớp trực giác cú pháp của `handle-shaped` trong cụm danh từ; cần đối chiếu annotation gốc. | Không dùng làm ví dụ mô hình chính; ghi nhận như một trường hợp cần kiểm tra POS/compound. |
| Q24 | `say` / VERB | `whether you say that ...` | `say` có thể chỉ hành vi phát ngôn literal hoặc được dùng để giới thiệu một giả định/ví dụ. Không có toàn bộ phát ngôn và discourse thì chưa thể xác định gold=1 dựa trên MIPVU. | Không dùng làm ví dụ chính; cần kiểm tra nhãn và ngữ cảnh rộng. |

## 4. Những trường hợp nên đưa vào phần diễn giải chính

Không nên đưa cả 24 trường hợp vào thân bài. Sau khi sàng lọc, đề xuất dùng năm trường hợp sau làm ví dụ chính, kèm một trường hợp phụ nếu cần:

### 4.1 Q08 — `up` trong `swallow up` (false positive)

Đây là ví dụ mạnh nhất về vấn đề ranh giới target–expression. Target của benchmark là `up`, nhưng cách diễn giải ngữ nghĩa tự nhiên dễ tập trung vào phrasal verb `swallow up`. Nếu cả cụm mang sắc thái tiêu thụ/hấp thụ hoàn toàn, điều đó chưa đủ để kết luận riêng particle `up` là metaphor. Cần kiểm tra cách VUA phân đoạn và gán nhãn cho phrasal verb này; không được giả định rằng nhãn của toàn cụm chính là nhãn của `up`. Ví dụ cho thấy word-level evaluation có thể làm lộ ra khác biệt giữa cấp độ diễn giải của biểu thức và cấp độ target token.

**Không được kết luận:** mô hình chắc chắn đã “nhìn cả cụm” hoặc gold sai. Prediction chỉ chứng minh bảy mô hình đều gán nhãn 1 cho target `up`; nguyên nhân nội tại chưa được kiểm tra.

### 4.2 Q12 — `turns` trong `turns into` (false positive)

`turn into` biểu đạt sự chuyển đổi trạng thái trừu tượng: rationality “trở thành” narrow intellectualism. Nghĩa này có liên hệ dễ nhận ra với ý niệm chuyển hướng/biến đổi vật lý của `turn`, nhưng trong tiếng Anh hiện đại nó cũng là một cấu trúc thay đổi trạng thái rất thông dụng. Đây là một trường hợp biên giữa nghĩa chuyển đã quy ước hóa và ẩn dụ được nhận diện ở cấp từ.

**Giá trị:** giải thích vì sao từ có lịch sử/quan hệ nghĩa với một miền cụ thể không nhất thiết luôn được người chú giải hoặc hệ thống đánh dấu là metaphor trong mọi ngữ cảnh.

### 4.3 Q15 — `Clearly` (false negative, có điều kiện)

Trong câu, `Clearly` là trạng từ đánh giá mệnh đề, gần với “hiển nhiên/rõ ràng”. Có thể đặt cạnh nghĩa cơ bản liên quan đến khả năng nhìn thấy/phân biệt rõ. Trường hợp này gợi ý thách thức của các nghĩa nhận thức đã lexicalize: mô hình cần phân biệt nghĩa tri giác với nghĩa đánh giá mức độ hiển nhiên của một mệnh đề.

**Điều kiện trước khi chốt:** kiểm tra nghĩa từ điển cho đúng POS (adverb), và xác nhận gold=1 có phù hợp với tiêu chí đối chiếu contextual/basic meaning hay không. Nếu từ điển xem đây là một sense độc lập, ổn định mà không có phép so sánh đang hoạt động, cần viết là “borderline/conventionalized sense”, không khẳng định MIPVU chắc chắn.

### 4.4 Q19 — `heifers` dùng để gọi người (false negative)

Đây là trường hợp có sức thuyết phục cao nhất trong mẫu FN. `Heifer` về nghĩa cơ bản chỉ bò cái non, nhưng trong câu nó được dùng để gọi hai người. Nếu ngữ cảnh đầy đủ xác nhận referent là người, target được chuyển trực tiếp từ miền động vật sang miền con người. Dạng này khác với Q15: thay vì phải nhận ra một nghĩa nhận thức đã quy ước hóa, hệ thống cần nhận ra một danh từ chỉ loài vật đang được áp dụng cho người trong ngữ cảnh cụ thể.

**Giá trị:** minh họa vai trò của thông tin quy chiếu và ngữ cảnh ngoài bản thân token. Cần tránh tự suy đoán sắc thái xúc phạm/thân mật nếu không có phần diễn ngôn đầy đủ.

### 4.5 Q07 — `place` trong `takes place` (false positive, ví dụ hỗ trợ)

`Take place` có nghĩa toàn cụm là “diễn ra/xảy ra”. Khi target là `place`, phải xác định biểu thức này được coi là lexical unit đơn hay hai lexeme trong protocol cụ thể của corpus. VUA manual nêu rõ khoảng cách giữa quy tắc lexical unit của MIPVU và cách phân đoạn BNC trong corpus trực tuyến. Đây là ví dụ hỗ trợ tốt cho vấn đề granularity, nhưng không chứng minh nhãn annotation sai hoặc mô hình đã xử lý sai một lexical unit mà chưa có mã đơn vị từ vựng gốc.

### 4.6 Q18 hoặc Q22 — chỉ chọn một nếu cần ví dụ thứ hai về biểu thức cố định

`in your own right` (Q18) và `get rid of` (Q22) đều là biểu thức có nghĩa toàn cụm. Hai ví dụ khá trùng về giá trị minh họa với Q07/Q08. Không nên đưa cả hai vào thân bài trừ khi có phân tích từ điển và quy tắc lexical-unit rõ ràng. Nếu cần mở rộng, Q22 phù hợp hơn để nhấn mạnh target verb trong một construction; Q18 phù hợp hơn để nhấn mạnh polysemy/fixed phrase.

## 5. Các kiểu thách thức quan sát được

### 5.1 Ranh giới giữa token target và lexical unit đa từ

Q07 (`place`), Q08 (`up`), Q18 (`right`) và Q22 (`rid`) đều xuất hiện trong các biểu thức có nghĩa quy ước ở cấp cụm. Điều này đặt ra câu hỏi về mức độ tương thích giữa nhãn một-token và đơn vị ngôn ngữ mà người đọc thực sự diễn giải. Đây là phát hiện có cơ sở để thảo luận ở cấp độ bài toán; tuy nhiên, 4 ví dụ định tính không đủ chứng minh đây là nguyên nhân chi phối phần lớn lỗi chung.

### 5.2 Nghĩa chuyển đã quy ước hóa và ranh giới metaphor/non-metaphor

Q12 (`turns`) và Q15 (`Clearly`) minh họa những nghĩa hiện đại rất quen thuộc có thể liên hệ với một nghĩa cụ thể/tri giác hơn. Trường hợp này khó vì phân biệt giữa một nghĩa đa nghĩa đã ổn định trong từ vựng và một lần sử dụng ẩn dụ đang hoạt động không phải lúc nào cũng hiển nhiên. Cần áp dụng đúng tiêu chí từ điển và MIPVU, thay vì chỉ dựa vào trực giác rằng một nghĩa “trừu tượng”.

### 5.3 Suy ra miền quy chiếu từ ngữ cảnh

Q19 (`heifers`) cho thấy một target có nghĩa cơ bản rất cụ thể có thể được áp dụng cho con người. Để nhận diện, hệ thống phải xác định đối tượng được nói đến và nhận ra sự lệch miền giữa danh từ chỉ động vật và referent là người. Đây là ví dụ hữu ích nhất để minh họa vai trò của ngữ cảnh và tham chiếu.

### 5.4 Các ca bất định của annotation và ngữ cảnh

Q02, Q04, Q13, Q14, Q16, Q17, Q21, Q23 và Q24 không nên được dùng làm bằng chứng mạnh về giới hạn mô hình ở trạng thái hiện tại. Chúng có một hoặc nhiều vấn đề: câu/diễn ngôn chưa đủ, referent chưa rõ, nghĩa có thể là literal, POS đáng kiểm tra, hoặc hiện tượng có thể là metonymy/analogy thay vì metaphor. Chúng có giá trị như các trường hợp cần rà soát, không phải ví dụ minh họa sạch.

## 6. Liên hệ với kết quả định lượng của bảy mô hình

Trong 24 ví dụ này, bảy mô hình cùng mắc lỗi trên cùng target: ở nhóm false positive, cả bảy dự đoán metaphor; ở nhóm false negative, cả bảy dự đoán non-metaphor. Đây là bằng chứng về **sự trùng lặp ở đầu ra** trên các trường hợp được chọn. Nó không chứng minh rằng các mô hình dùng cùng một cơ chế, cùng biểu diễn ngữ nghĩa, hoặc cùng một nguyên nhân gây lỗi.

Các ví dụ định tính nên được liên hệ với kết quả định lượng theo cách giới hạn:

- Bảng metrics và FP/FN cho biết quy mô đánh đổi giữa false positives và false negatives ở toàn bộ test set.
- Phân tích POS cho biết lỗi được phân bố ra sao theo từ loại.
- 24 trường hợp giúp minh họa một số dạng khó về ngôn ngữ, không ước lượng tần suất của từng dạng.
- Không suy ra rằng các hiện tượng multiword expressions, conventionalized meanings hay cross-domain reference gây ra toàn bộ 649 lỗi chung.
- Không suy ra nguyên nhân kiến trúc (ví dụ attention, dependency pooling, BSD hay embedding) từ các ví dụ này nếu chưa có ablation hoặc thí nghiệm đối chứng.

## 7. Đoạn kết luận có thể dùng trong báo cáo

> Phân tích định tính các trường hợp mà cả bảy hệ thống cùng dự đoán sai cho thấy một số thách thức của nhận diện ẩn dụ ở cấp độ từ không nằm đơn thuần ở việc nhận diện một từ có nghĩa trừu tượng hay cụ thể. Một nhóm ví dụ xuất hiện trong các biểu thức đa từ như *take place*, *swallow up* và *get rid of*, nơi nghĩa được diễn giải ở cấp cụm nhưng nhãn đánh giá gắn với một token thành phần. Những trường hợp này đặt ra vấn đề về ranh giới giữa lexical unit và target word trong word-level evaluation. Một nhóm khác liên quan đến các nghĩa chuyển đã quy ước hóa, như *turn into* và *clearly*, nơi ranh giới giữa polysemy và metaphorical use có thể khó xác định nếu không đối chiếu nghĩa từ điển và ngữ cảnh. Ngược lại, trường hợp *heifers* được dùng để gọi người minh họa một dạng chuyển miền rõ hơn, đòi hỏi hệ thống nhận diện referent chứ không chỉ dựa vào nghĩa từ vựng phổ biến của target. Các ví dụ này cho thấy những dạng khó khác nhau của bài toán, nhưng không đủ để xác lập một nguyên nhân chung cho lỗi của cả bảy mô hình.

## 8. Giới hạn cần ghi rõ

1. 24 ví dụ được chọn có phân tầng từ 649 lỗi chung; không đại diện thống kê cho toàn bộ lỗi hoặc test set.
2. Đây là phân tích định tính của nhóm, không phải một nghiên cứu inter-annotator agreement hay một đợt tái chú giải chính thức.
3. Một số trường hợp thiếu diễn ngôn rộng hơn; không nên kết luận về nhãn nếu chưa xác minh referent và nghĩa trong ngữ cảnh.
4. Một số candidate có thể là polysemy, metonymy, analogy hoặc biểu thức lexicalized thay vì indirect metaphor. Cần giữ phân biệt này.
5. Việc bảy mô hình cùng sai không chứng minh chúng cùng mắc lỗi vì một cơ chế bên trong giống nhau.
6. Chỉ những ví dụ được đối chiếu lại với câu đầy đủ, target index, POS, gold và prediction mới được đưa vào bản cuối.

## 9. Nguồn phương pháp

- Steen, G. J. et al. (2010), *A Method for Linguistic Metaphor Identification: From MIP to MIPVU*. John Benjamins. [MIPVU manual chapter](https://benjamins.com/catalog/celcr.22.02ste).
- Nacey, S., Dorst, A. G., Krennmayr, T., & Reijnierse, W. G. (2019), “MIPVU in multiple languages.” [VU Research Portal](https://research.vu.nl/ws/files/271525453/MIPVU_in_multiple_languages.pdf).
- “VU Amsterdam Metaphor Corpus Online – User Manual.” [Corpus manual](https://www.vismet.org/metcor/manual/index.php). The manual notes the distinction between MIPVU lexical-unit treatment and BNC-based corpus segmentation for phrasal verbs, conventionalized compounds and polywords.
- “Metaphor analysis meets lexical strings: finetuning the metaphor identification procedure for quantitative semantic analyses” (2023). [Frontiers in Psychology](https://doi.org/10.3389/fpsyg.2023.1214699). Bài viết nhấn mạnh cách quyết định lexical unit và trường hợp các chuỗi nhiều từ được gộp hoặc tách thành các lexeme.
