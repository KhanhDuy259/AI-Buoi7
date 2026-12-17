# Bài tập buổi 7 — AI hoạt động như thế nào?

Bài tập cá nhân môn **UET.AI2010**: từ hệ chuyên gia đến học máy và học sâu.

- **Họ và tên:Phan Khánh Duy
- **Mã số sinh viên: 26022812
- **Lớp: K71A-AI3

## Nội dung

- Hệ chuyên gia và suy luận tiến
- Học có giám sát: hồi quy tuyến tính, hạ gradient, hồi quy logistic, k-NN, cây quyết định
- Học không giám sát: k-means
- Học tăng cường: Q-learning
- Mạng nơ-ron: perceptron, lan truyền tới/ngược, MLP giải XOR, MLP trên Iris và digits
- Tích chập (CNN), quá khớp và điều chuẩn
- So sánh mô hình, kiểm tra chéo 5 phần, ma trận nhầm lẫn

## Cách chạy

```bash
pip install -r requirements.txt
python code/01_linreg.py
```

Chạy các file còn lại tương tự từ `code/02_gradient_descent.py` đến `code/15_slide_extras.py`, luôn chạy từ thư mục gốc của repo.

## Kết quả

Xem báo cáo đầy đủ trong [`REPORT.md`](REPORT.md) và kết quả chạy thực tế trong [`results.txt`](results.txt).

Một số kết quả nổi bật:

| Bài | Kết quả |
|---|---|
| Hồi quy tuyến tính | RMSE = 0,71; R² = 0,897 |
| Hồi quy logistic | Accuracy = 0,867 |
| k-NN trên Iris | Accuracy = 0,978 |
| Cây quyết định trên Iris | Accuracy = 0,933 |
| MLP trên Iris | Accuracy = 0,956 |
| MLP nhận dạng chữ số | Test accuracy = 0,976 |
| MLP giải XOR | Loss cuối = 0,0006 |

## Cấu trúc thư mục

```text
.
├── code/            # mã nguồn từng bài
├── data/            # dữ liệu CSV
├── gen_data.py      # sinh lại dữ liệu
├── requirements.txt
├── results.txt      # kết quả chạy
├── REPORT.md        # báo cáo
└── README.md
```
