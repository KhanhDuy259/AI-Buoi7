# Báo cáo bài tập buổi 7 — AI hoạt động như thế nào?

- **Họ và tên: Phan Khánh Duy
- **Mã số sinh viên: 26022812
- **Lớp: K71A-AI3
- **Môn học:** UET.AI2010
- **Chủ đề:** Từ hệ chuyên gia đến học máy và học sâu

> Lưu ý: tên file slide là “buổi 7”, nhưng trang bìa và README trong gói code ghi “Buổi 8”. Báo cáo giữ tên “buổi 7” theo yêu cầu nộp bài.

## 1. Mục tiêu

Bài tập giúp phân biệt ba cách tiếp cận trong AI:

1. **Hệ chuyên gia:** con người viết tri thức thành luật NẾU–THÌ, máy suy luận từ sự kiện để ra kết luận.
2. **Học máy:** máy tự học quy luật từ dữ liệu, gồm học có giám sát, không giám sát và học tăng cường.
3. **Học sâu:** học máy bằng mạng nơ-ron nhiều lớp, có khả năng tự học đặc trưng từ dữ liệu thô như ảnh, tiếng nói và văn bản.

Đồng thời, bài tập thực hành huấn luyện, đánh giá và so sánh các mô hình trên dữ liệu thật/mô phỏng, đồng thời nhận diện hiện tượng quá khớp và vai trò của điều chuẩn.

## 2. Dữ liệu và môi trường

| Bộ dữ liệu | Số mẫu | Đặc trưng → nhãn | Mục đích |
|---|---:|---|---|
| `data/diem_thi.csv` | 60 | giờ học, số buổi vắng → điểm, đậu/trượt | Hồi quy tuyến tính, hạ gradient, hồi quy logistic |
| `data/iris.csv` | 150 | 4 số đo đài/cánh hoa → 3 loài hoa | k-NN, cây quyết định, MLP |
| `data/khach_hang.csv` | 150 | thu nhập, điểm chi tiêu (không nhãn) | Phân cụm k-means |
| `make_moons` | 300–400 | 2 tọa độ → 2 lớp phi tuyến | So sánh mô hình, điều chuẩn |
| `digits` | 1.797 | ảnh 8×8 = 64 điểm ảnh → chữ số 0–9 | MLP, tích chập |

Môi trường: Python 3, NumPy, pandas, scikit-learn, matplotlib. Cài đặt bằng:

```bash
pip install -r requirements.txt
```

Chạy từng bài từ thư mục gốc của repo, ví dụ:

```bash
python code/01_linreg.py
```

Toàn bộ kết quả chạy thực tế được lưu trong `results.txt`.

## 3. Kết quả thực hành

### 3.1. Hệ chuyên gia và suy luận tiến

Từ các sự kiện ban đầu `sot`, `ho`, `dau_hong`, `met_moi`, hệ thống áp dụng lần lượt hai luật:

```text
Ap dung luat -> nghi_cum
Ap dung luat -> nen_nghi_ngoi
```

Luật “sốt + phát ban → nghi sởi” không được kích hoạt vì không có sự kiện `phat_ban`. Kết quả cho thấy ưu điểm của hệ chuyên gia là giải thích được bằng chính các luật đã dùng, nhưng tri thức phải được viết và bảo trì thủ công.

### 3.2. Hồi quy tuyến tính (`01_linreg.py`)

Mô hình dự đoán điểm từ giờ học và số buổi vắng, chia train/test 75/25:

```text
He so: [ 0.88 -0.27] Chan: 1.6
RMSE: 0.71 | R2: 0.897
Du doan diem: [6.6]
```

**Nhận xét:** mỗi giờ học thêm làm điểm dự đoán tăng khoảng 0,88; mỗi buổi vắng làm giảm khoảng 0,27 điểm. R² = 0,897 cho thấy mô hình giải thích được khoảng 89,7% biến thiên của điểm trên tập kiểm tra. Với 6 giờ học và vắng 1 buổi, điểm dự đoán là 6,6.

### 3.3. Hạ gradient (`02_gradient_descent.py`)

```text
epoch 0 MSE = 30.053
epoch 500 MSE = 0.654
epoch 1000 MSE = 0.652
epoch 1500 MSE = 0.652
w = 0.873  b = 0.915
```

**Nhận xét:** MSE giảm rất nhanh trong 500 epoch đầu rồi gần như không đổi, cho thấy thuật toán đã hội tụ. Đường hồi quy theo giờ học là `diem ≈ 0,873 × gio_hoc + 0,915`, gần với kết quả hồi quy tuyến tính.

### 3.4. Hồi quy logistic (`03_logistic.py`)

```text
Accuracy: 0.867
1 gio hoc -> P(dau) = 0.004
2 gio hoc -> P(dau) = 0.023
3 gio hoc -> P(dau) = 0.131
4 gio hoc -> P(dau) = 0.492
6 gio hoc -> P(dau) = 0.976
```

**Nhận xét:** xác suất đậu tăng mạnh theo giờ học; ngưỡng 50% nằm quanh 4 giờ. Độ chính xác trên tập kiểm tra là 86,7%. Đây là bài toán phân loại nên đầu ra là xác suất qua hàm sigmoid, khác với hồi quy tuyến tính cho giá trị liên tục.

### 3.5. k-NN viết từ đầu (`04_knn_scratch.py`)

```text
Accuracy (k=5): 0.978
```

**Nhận xét:** trên Iris, k-NN với k = 5 đạt 97,8% trên tập kiểm tra. Thuật toán đơn giản và không cần huấn luyện, nhưng phải lưu toàn bộ dữ liệu, tính khoảng cách với mọi mẫu và nhạy với thang đo của đặc trưng.

### 3.6. Cây quyết định (`05_tree.py`)

```text
Accuracy: 0.933
|--- rong_canh <= 0.70
|   |--- class: 0
|--- rong_canh >  0.70
|   |--- rong_canh <= 1.55
|   |   |--- dai_canh <= 4.95
|   |   |   |--- class: 1
|   |   |--- dai_canh >  4.95
|   |   |   |--- class: 2
|   |--- rong_canh >  1.55
|   |   |--- dai_canh <= 4.85
|   |   |   |--- class: 1
|   |   |--- dai_canh >  4.85
|   |   |   |--- class: 2
```

**Nhận xét:** cây độ sâu 3 đạt 93,3%. Đặc trưng quan trọng nhất là chiều rộng cánh hoa. Mỗi đường đi từ gốc đến lá là một luật NẾU–THÌ giống hệ chuyên gia, nhưng các luật này được học từ dữ liệu thay vì viết tay. Giới hạn độ sâu giúp hạn chế quá khớp.

### 3.7. k-means viết từ đầu (`06_kmeans_scratch.py`)

```text
So vong lap: 8
Tam cum (thu nhap, diem chi tieu):
 [[29.  73.5]
 [60.3 49. ]
 [88.3 24.9]]
Kich thuoc cum: [50 60 40]
```

**Nhận xét:** thuật toán hội tụ sau 8 vòng và tìm được ba nhóm khách hàng rõ rệt: thu nhập thấp–chi tiêu cao (50 người), thu nhập trung bình–chi tiêu trung bình (60 người), thu nhập cao–chi tiêu thấp (40 người). Đây là học không giám sát vì dữ liệu không có nhãn; kết quả phụ thuộc vào số cụm k và điểm khởi tạo.

### 3.8. Q-learning (`07_qlearning.py`)

Chính sách học được trên lưới 4×4 (G = đích, X = bẫy):

```text
v v > v
v v X v
v v v v
> > > G
```

**Nhận xét:** tác tử học cách đi xuống và sang phải để tới đích, tránh ô bẫy. Khác với học có giám sát, Q-learning không có nhãn đúng cho từng trạng thái; nó học từ phần thưởng (+10 khi tới đích, −10 khi vào bẫy, −1 mỗi bước) và cơ chế khám phá ε-greedy.

### 3.9. Perceptron và XOR (`08_perceptron.py`)

```text
AND: w=[0.2 0.1], b=-0.2, accuracy=1.00
OR: w=[0.1 0.1], b=0.0, accuracy=1.00
XOR: w=[-0.1  0. ], b=0.1, accuracy=0.50
```

**Nhận xét:** một perceptron học được AND và OR vì hai bài toán này tách được bằng một đường thẳng, nhưng chỉ đạt 50% với XOR. Điều này cho thấy cần lớp ẩn để học các quan hệ phi tuyến.

### 3.10. Lan truyền tới và lan truyền ngược (`09_forward_backward.py`)

```text
h = [0.646 0.668]  p = 0.542  L = 0.21
dL/dW2 = [-0.147 -0.152]
dL/dW1 =
 [[-0.036  0.025]
 [-0.     0.   ]]
```

**Nhận xét:** với nhãn đúng y = 1, mạng dự đoán p = 0,542 nên mất mát L = 0,210. Gradient theo W₂ âm nghĩa là tăng W₂ sẽ làm p tăng và tiến gần nhãn hơn. Lan truyền ngược dùng quy tắc chuỗi để tính gradient cho mọi trọng số một cách hiệu quả.

Ví dụ một nơ-ron trong slide cũng cho kết quả khớp tính tay: `z = 0,9`, `ReLU(z) = 0,9`, `sigmoid(z) = 0,711`.

### 3.11. MLP viết từ đầu giải XOR (`10_mlp_scratch.py`)

```text
0 loss = 0.2749
1000 loss = 0.0135
2000 loss = 0.0023
3000 loss = 0.0012
4000 loss = 0.0008
5000 loss = 0.0006
Du doan: [0.02 0.98 0.98 0.03]
```

**Nhận xét:** mạng 2–4–1 học được XOR mà perceptron đơn lẻ không học được. Loss giảm từ 0,2749 xuống 0,0006 và dự đoán gần đúng hoàn toàn bốn trường hợp. Lớp ẩn tạo ra biểu diễn trung gian giúp tách dữ liệu phi tuyến.

### 3.12. So sánh mô hình trên dữ liệu phi tuyến (`11_moons.py`)

| Mô hình | Train | Test |
|---|---:|---:|
| Logistic | 0,854 | 0,908 |
| k-NN (k=5) | 0,929 | 0,950 |
| Cây (depth=4) | 0,904 | 0,908 |
| MLP (16,16) | 0,925 | 0,942 |

**Nhận xét:** k-NN tốt nhất trên tập kiểm tra (95,0%), MLP đứng thứ hai (94,2%). Logistic bị giới hạn bởi ranh giới tuyến tính nên kém hơn trên dữ liệu hai nửa vầng trăng. Kết quả cho thấy không có mô hình nào luôn tốt nhất; cần so sánh trên dữ liệu kiểm tra.

### 3.13. MLP nhận dạng chữ số (`12_digits.py`)

```text
So mau: 1797 | dac trung: 64 | lop: 10
Train acc: 1.0
Test  acc: 0.976
```

**Nhận xét:** MLP hai lớp ẩn (64, 32) đạt 97,6% trên tập kiểm tra. Độ chính xác huấn luyện 100% cao hơn tập kiểm tra cho thấy có dấu hiệu ghi nhớ dữ liệu, nhưng khoảng cách còn nhỏ nên khả năng khái quát hóa vẫn tốt.

### 3.14. Tích chập bằng NumPy (`13_conv.py`)

Ảnh chữ số 8×8 qua bộ lọc Sobel dọc 3×3 cho bản đồ đặc trưng 6×6:

```text
Kich thuoc anh: (8, 8) -> ban do dac trung: (6, 6)
[[-34 -22 -22  31  56  9]
 [-17 -35 -35  42  52  5]
 [ -5 -42 -42  30  46  14]
 [ -2 -17 -34 -18  26  35]
 [ -8  -5 -11 -41  -7  46]
 [-23 -21  -1 -26  -2  47]]
```

**Nhận xét:** tích chập giữ thông tin lân cận không gian của ảnh, điều bị mất khi duỗi ảnh thành vector. Các giá trị lớn (dương/âm) xuất hiện ở nơi có cạnh dọc mạnh. Trong CNN, các bộ lọc như vậy được học từ dữ liệu và dùng chung trọng số trên toàn ảnh.

### 3.15. Quá khớp và điều chuẩn (`14_regularization.py`)

| Cấu hình | Train | Test |
|---|---:|---:|
| Không điều chuẩn | 0,906 | 0,850 |
| Weight decay (alpha=1) | 0,883 | 0,858 |
| Early stopping | 0,778 | 0,800 |

**Nhận xét:** mạng lớn (100,100) trên dữ liệu nhiễu có dấu hiệu quá khớp: độ chính xác huấn luyện cao hơn kiểm tra. Weight decay làm giảm nhẹ độ chính xác huấn luyện nhưng cải thiện tập kiểm tra lên 85,8%, tốt nhất trong ba cấu hình. Early stopping dừng quá sớm trong thí nghiệm này nên kết quả thấp hơn. Điều chuẩn hiệu quả đến đâu phụ thuộc vào dữ liệu và cần thử nghiệm.

### 3.16. MLP trên Iris, kiểm tra chéo và ma trận nhầm lẫn (`15_slide_extras.py`)

```text
MLP accuracy: 0.956
Cay quyet dinh  CV5 = 0.960 +- 0.025
k-NN            CV5 = 0.960 +- 0.025
MLP             CV5 = 0.967 +- 0.030
Accuracy: 0.956
Confusion matrix:
 [[15  0  0]
 [ 0 15  0]
 [ 0  2 13]]
```

**Nhận xét:** MLP đạt 95,6% trên tập kiểm tra (43/45 mẫu đúng). Hai mẫu virginica bị nhầm thành versicolor; setosa được nhận dạng hoàn hảo. Kiểm tra chéo 5 phần cho kết quả trung bình của MLP cao nhất (0,967) nhưng chỉ nhỉnh hơn cây quyết định và k-NN (cùng 0,960), trong khi độ lệch chuẩn khoảng 0,03 nên chênh lệch chưa thật sự rõ rệt. Với dữ liệu bảng nhỏ như Iris, mô hình đơn giản đã rất hiệu quả; học sâu không tự động tốt hơn.

## 4. Trả lời câu hỏi thảo luận

### Khi nào nên dùng hệ chuyên gia thay vì học máy?

Khi tri thức rõ ràng, ổn định, phạm vi hẹp, ít dữ liệu và yêu cầu giải thích quyết định cao — ví dụ chẩn đoán lỗi thiết bị theo quy trình cố định hoặc kiểm tra tuân thủ quy định. Hệ chuyên gia kiểm soát được hành vi và chỉ ra được luật nào dẫn đến kết luận. Ngược lại, nếu quy luật khó viết thành luật nhưng có nhiều dữ liệu gán nhãn, học máy phù hợp hơn.

### Vì sao học sâu cần rất nhiều dữ liệu và năng lực tính toán lớn?

Mạng sâu có từ hàng triệu đến hàng tỷ tham số cần học. Ít dữ liệu khiến mô hình dễ ghi nhớ thay vì khái quát hóa (quá khớp), và khả năng tự học đặc trưng đòi hỏi nhiều ví dụ đa dạng. Việc huấn luyện gồm rất nhiều phép nhân ma trận trên nhiều epoch, nên cần GPU/TPU để tính song song. Đổi lại là chi phí, điện năng và khó giải thích quyết định.

## 5. Kết luận

- Hệ chuyên gia dùng luật do con người viết: dễ giải thích, ít cần dữ liệu, nhưng khó bảo trì và khó xử lý dữ liệu phi cấu trúc.
- Học máy học quy luật từ dữ liệu: có giám sát (hồi quy, phân loại), không giám sát (phân cụm) và tăng cường (học từ phần thưởng).
- Học sâu là một nhánh của học máy dùng mạng nhiều lớp; mạnh với ảnh, tiếng nói, ngôn ngữ nhưng cần nhiều dữ liệu và tính toán.
- Đánh giá mô hình phải dựa trên dữ liệu chưa dùng để huấn luyện, kết hợp kiểm tra chéo, ma trận nhầm lẫn, precision/recall khi cần.
- Mô hình phức tạp hơn không mặc định tốt hơn: trên Iris và moons, k-NN/cây quyết định cạnh tranh trực tiếp với MLP.

## 6. Cấu trúc repo

```text
.
├── code/                 # 15 file .py chạy độc lập
├── data/                 # diem_thi.csv, iris.csv, khach_hang.csv
├── gen_data.py           # sinh lại dữ liệu (seed cố định)
├── requirements.txt
├── results.txt           # kết quả chạy thực tế của toàn bộ code
├── REPORT.md             # báo cáo này
└── README.md
```
