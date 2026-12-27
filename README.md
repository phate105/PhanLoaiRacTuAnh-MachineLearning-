# Phân loại rác từ hình ảnh

Ứng dụng web nhận dạng loại rác trong ảnh, chia thành 9 loại: bìa carton, rác điện tử, thủy tinh, kim loại, rác hữu cơ, giấy, nhựa, vải và rác khác.

Mô hình là mạng nơ-ron nhiều lớp (MLP) học trên các đặc trưng hình dạng, màu sắc và bề mặt trích từ ảnh. Mỗi ảnh nhận dạng trong vài chục mili giây trên CPU, không cần GPU. Độ chính xác trên tập kiểm tra là **77,5%**.

![Trang nhận dạng](docs/trang_nhan_dang.jpg)

## Tính năng

- Nhận dạng ảnh tải lên, ảnh kéo thả hoặc ảnh chụp từ camera.
- Camera có khung ngắm vuông, chỉ phần trong khung được đem đi nhận dạng.
- Hiển thị loại rác, độ tin cậy và xác suất của cả 9 loại.
- Có sẵn 450 ảnh thử lấy từ tập kiểm tra, kèm nhãn thật để đối chiếu.
- Trang khảo sát dữ liệu: số lượng ảnh, kích thước, màu sắc, độ sáng và ảnh trùng lặp.
- Ảnh được xử lý trong bộ nhớ, không lưu lại trên máy chủ.

## Cài đặt

Cần Python 3.11 trở lên.

```bash
python -m venv .venv
```

Kích hoạt môi trường trên Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

hoặc trên Linux và macOS:

```bash
source .venv/bin/activate
```

Cài thư viện rồi chạy ứng dụng:

```bash
pip install -r requirements.txt
python webapp.py
```

Mở <http://127.0.0.1:8000>. Mô hình đã huấn luyện nằm sẵn trong `models/`, nên không cần tải bộ dữ liệu để dùng ứng dụng.

Đổi địa chỉ hoặc cổng bằng `--host` và `--port`, ví dụ `python webapp.py --port 8080`. Trình duyệt chỉ cho phép dùng camera trên `localhost` hoặc trang HTTPS.

## Cấu trúc thư mục

```text
├── webapp.py            Máy chủ web và API nhận dạng
├── phanloairac.py       Trích đặc trưng, huấn luyện và đánh giá mô hình
├── eda.py               Khảo sát dữ liệu, tạo số liệu và ảnh thử cho web
├── ve_bieu_do.py        Vẽ đường cong huấn luyện và ma trận nhầm lẫn
├── ban_sao.py           Danh sách ảnh trùng giữa các tập dữ liệu
├── models/              Mô hình đã huấn luyện
├── web/                 Giao diện (HTML, CSS, JavaScript thuần)
└── docs/                Hình minh họa
```

## Dữ liệu

Dự án dùng [New Trash Classfication Dataset](https://www.kaggle.com/datasets/glhdamar/new-trash-classfication-dataset) trên Kaggle, gồm 8.407 ảnh, mỗi loại từ 853 đến 993 ảnh. Chỉ cần tải bộ này khi muốn huấn luyện lại hoặc chạy lại phần khảo sát. Giải nén vào thư mục gốc của dự án:

```text
new-dataset-trash-type-v2/
├── cardboard/
├── e-waste/
├── glass/
└── ...
```

Dữ liệu được chia 70% huấn luyện, 15% kiểm định và 15% kiểm tra theo từng loại, với seed cố định. Bộ gốc có một số ảnh là bản xoay, lật hoặc đổi màu của ảnh khác. Để kết quả kiểm tra không bị cao giả, 384 ảnh trùng hoặc dễ trùng với tập kiểm định và kiểm tra đã được bỏ khỏi tập huấn luyện.

![Trang khảo sát dữ liệu](docs/trang_khao_sat.jpg)

## Phương pháp

Ảnh được thu về 128×128, giữ nguyên tỷ lệ và đệm viền xám, rồi trích thành vector 3.028 đặc trưng:

| Đặc trưng | Mô tả | Số chiều |
|---|---|---:|
| HOG | Hình dạng, hướng cạnh | 1.764 |
| HSV theo vùng | Phân bố màu ở 4 góc ảnh | 768 |
| LBP bán kính 1 và 2 | Kết cấu bề mặt trên lưới 4×4 | 320 |
| Màu toàn ảnh | Phân bố màu và màu trung bình 16 vùng | 96 |
| Thống kê vùng | Độ biến thiên màu và độ lớn cạnh của 16 vùng | 80 |

- **Mô hình:** MLP ba lớp ẩn 512, 256 và 128 nút.
- **Tăng cường dữ liệu:** mỗi ảnh huấn luyện có thêm 7 bản lật, cắt, xoay, đổi ánh sáng và màu ngẫu nhiên.
- **Chống quá khớp:** dropout, label smoothing, weight decay (AdamW) và giữ trọng số có loss kiểm định thấp nhất.
- **Dự đoán:** lấy trung bình xác suất của ảnh gốc, ảnh lật ngang và hai ảnh xoay nhẹ (TTA).

## Kết quả

Đánh giá trên 1.270 ảnh kiểm tra. Mỗi dòng thêm một thay đổi vào dòng trên, số liệu là trung bình của 5 lần huấn luyện với seed khác nhau.

| Cấu hình | Accuracy | F1 macro |
|---|---:|---:|
| Cơ sở: HOG và màu toàn ảnh | 61,69% ± 1,41 | 60,85% |
| Bỏ ảnh trùng khỏi tập huấn luyện | 57,95% ± 1,63 | 57,04% |
| Thêm LBP, HSV theo vùng, thống kê vùng | 69,75% ± 1,59 | 69,41% |
| Tăng cường dữ liệu | 75,39% ± 1,11 | 75,27% |
| Chống quá khớp và lịch học OneCycle | **77,20% ± 0,43** | **77,08%** |

Mô hình đi kèm trong `models/` đạt 77,48%.

So sánh với các thuật toán khác trên cùng bộ đặc trưng, không tăng cường dữ liệu và không TTA:

| Thuật toán | Accuracy |
|---|---:|
| KNN | 57,32% |
| Logistic Regression | 63,31% |
| Random Forest | 66,93% |
| MLP | 69,91% |
| SVM (kernel RBF) | 73,07% |

Với đủ các cải tiến ở bảng trên, MLP đạt 75,72% khi không dùng TTA.

### Đường cong huấn luyện

Mô hình được chọn ở epoch 44, khi loss kiểm định thấp nhất.

![Đường cong huấn luyện](docs/duong_cong_huan_luyen.png)

### Ma trận nhầm lẫn

Mỗi hàng là một loại rác thật, mỗi cột là loại mô hình dự đoán. Cột cuối là tỷ lệ ảnh của loại đó được nhận đúng.

![Ma trận nhầm lẫn](docs/ma_tran_nham_lan.png)

## Huấn luyện lại

Sau khi đặt bộ dữ liệu vào đúng thư mục:

```bash
python phanloairac.py   # huấn luyện và lưu vào models/trash_mlp.pth
python ve_bieu_do.py    # vẽ lại hai biểu đồ trong docs/
python eda.py           # tính lại số liệu cho trang khảo sát
```

Bước huấn luyện mất khoảng 3 phút trên CPU. Nếu chưa có mô hình trong `models/`, `webapp.py` cũng tự huấn luyện ở lần chạy đầu tiên.

## API

| Phương thức | Đường dẫn | Mô tả |
|---|---|---|
| `GET` | `/api/status` | Trạng thái của mô hình |
| `POST` | `/api/predict` | Nhận dạng một ảnh, gửi dạng `multipart/form-data` ở trường `image`, tối đa 10 MB |

```bash
curl -F "image=@anh.jpg" http://127.0.0.1:8000/api/predict
```

Kết quả gồm cả 9 loại, xếp từ độ tin cậy cao xuống thấp (ví dụ đã rút gọn):

```json
{
  "predictions": [
    { "class": "plastic", "confidence": 96.9 },
    { "class": "metal", "confidence": 1.4 }
  ]
}
```

## Hạn chế

- "Rác khác" là loại khó nhất (F1 0,55), hay bị nhầm với nhựa và kim loại vì gồm nhiều món không giống nhau.
- Mô hình vẫn còn quá khớp: đúng 96% trên tập huấn luyện và 76% trên tập kiểm định.
- Mô hình có phần dựa vào khung và nền ảnh, nên kết quả với ảnh chụp thực tế có thể thấp hơn. Nên chụp một món trên nền trơn, đủ sáng, và để món đồ gần đầy khung ngắm.
- Tập kiểm tra vẫn có thể còn vài món được chụp nhiều lần ở cả tập huấn luyện, vì ảnh trùng được dò bán tự động.

## Nguồn dữ liệu và giấy phép

Bộ dữ liệu do [damar galih](https://www.kaggle.com/glhdamar) tổng hợp và phát hành theo giấy phép [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Ảnh trong `web/eda/images/` là một phần của bộ này, trong đó ảnh mẫu của trang khảo sát đã được thu nhỏ.
