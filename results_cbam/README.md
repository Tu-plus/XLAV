# Nhánh CBAM — Đồ án 1.7 (Nhóm 3T)

Nhánh `cbam` chứa mã nguồn, notebook thí nghiệm ablation và kết quả định lượng cho mô hình **ResNet18 + CBAM** trên bộ dữ liệu **CIFAR-10**.

## 1. Cấu trúc file

- `models_cnn.py`: Cài đặt `ChannelAttention`, `SpatialAttention` (có `BatchNorm2d(1)` trước Sigmoid), `CBAM` và 4 cấu hình ResNet18 (`resnet18`, `resnet18_ca`, `resnet18_sa`, `resnet18_cbam`).
- `khung_chung_thi_nghiem.ipynb`: Notebook chạy thí nghiệm ablation (50 epoch, seed 0), đo Params/GFLOPs/Latency và vẽ Grad-CAM (`layer4[-1]`).
- `results_cbam/`:
  - `runs.csv`: Thông số, Top-1/Top-5, Params, GFLOPs, latency từng lượt chạy.
  - `history.csv`: Lịch sử `train_loss`, `test_top1`, `test_top5` qua 50 epoch.
  - `summary_cbam_cifar10.csv`: Bảng tổng hợp 4 cấu hình và cột `delta_top1`.

## 2. Môi trường & dữ liệu

- **Môi trường chạy:** Google Colab (NVIDIA Tesla T4 GPU), PyTorch, torchvision, `timm`, `fvcore`.
- **Cài thư viện bổ sung:** `pip install timm fvcore`
- **Dữ liệu:** CIFAR-10 (60.000 ảnh $32\times32$, 10 lớp; Krizhevsky, 2009), tự động tải qua `torchvision.datasets.CIFAR10(..., download=True)`.

## 3. Cách chạy

1. **Chạy trọn bộ trên Google Colab:** Mở `khung_chung_thi_nghiem.ipynb` → *Runtime* → *Change runtime type* → **T4 GPU** → *Run all*.
2. **Kiểm tra nhanh kiến trúc local:** Chạy lệnh `python models_cnn.py` để kiểm tra kích thước đầu ra `(2, 10)` và số tham số của cả 4 cấu hình.

## 4. Tóm tắt kết quả Ablation (CIFAR-10, 50 epoch, seed 0, Tesla T4)

| Cấu hình | Top-1 (%) | Δ Top-1 | Top-5 (%) | Params (M) | GFLOPs | Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `resnet18` | 93,90 | 0,00 | 99,84 | 11,1740 | 0,5567 | 2,16 |
| `resnet18_ca` | 93,71 | -0,19 | 99,84 | 11,2610 | 0,5571 | 4,69 |
| `resnet18_sa` | 93,75 | -0,15 | 99,80 | 11,1748 | 0,5569 | 3,85 |
| `resnet18_cbam` | 93,24 | -0,66 | 99,83 | 11,2618 | 0,5574 | 6,57 |

## 5. Tham khảo
- Woo et al., *CBAM: Convolutional Block Attention Module*, ECCV 2018 — https://github.com/Jongchan/attention-module
````[cite: 100, 102, 365, 408]