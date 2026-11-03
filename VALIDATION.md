# Kiểm tra đã thực hiện

Ngày 03/11/2026, môi trường CPU Linux/Python 3.12.3:

- PyTorch 2.15.0+cpu, torchvision 0.29.2+cpu, timm 1.0.30.
- `python -m unittest discover -s tests -v`: **12/12 PASS**.
- `python -m compileall` cho các module và tests: PASS.
- `git diff --check`: PASS.
- CLI `python run.py --help`: PASS.
- Notebook hợp lệ theo nbformat, tất cả output/execution count được xóa; các cell Python kiểm tra cú pháp. Chưa chạy tương tác mount Drive trên Colab.

Các kiểm thử chạy forward/backward CNN/CBAM và ViT-Tiny với 10/100 lớp; xác nhận 8 CBAM có gradient; forward kiến trúc ViT-Small ở 224×224; kiểm tra nhánh pretrained được gọi với `pretrained=True` bằng mock, không tải trọng số. DataLoader được kiểm tra bằng ảnh PIL tổng hợp: split không trùng, validation không augmentation, train/resize đúng shape.

Pipeline được chạy 2 epoch thật bằng TinyCNN trên tensor tổng hợp, lưu/nạp checkpoint và CSV, xuất bảng/PNG/PDF. Trong kiểm thử chọn checkpoint, validation score được điều khiển để xác nhận chọn epoch tốt nhất và chỉ gọi test sau cùng. Các giá trị đó **không phải độ chính xác CIFAR**. Grad-CAM được kiểm tra trên CNN sau một bước optimizer, có nạp checkpoint và xuất ảnh.

## Đo kiến trúc, 10 lớp, đầu vào 1×3×32×32

| Model | Params (M) | GFLOPs theo fvcore |
|---|---:|---:|
| ResNet18 | 11.173962 | 0.556659712 |
| ResNet18+CBAM | 11.263842 | 0.557105792 |
| ViT-Tiny scratch | 5.362762 | 0.366667584 |

Một multiply-add được fvcore tính là một FLOP. Đây là lượng phép toán được hỗ trợ, không phải toàn bộ chi phí: residual addition, pooling/reduction, sigmoid/multiply CBAM, softmax/GELU và một số elementwise op của ViT chưa được đếm. Mỗi run lưu danh sách `flops_unsupported`. Không diễn giải chênh lệch GFLOPs là toàn bộ overhead của attention.

## Phần chưa xác minh

Đã thử tải CIFAR-10 từ máy chủ chính thức để chạy smoke test 2.000 ảnh/2 epoch. Tốc độ tải chỉ ở mức vài chục KB/s; lượt tải được dừng trước khi dữ liệu tải xong. Vì vậy **chưa có kết quả huấn luyện thật trên CIFAR** trong lần kiểm tra này. Không commit dữ liệu hay accuracy giả lập vào bảng kết quả.

Cần chạy notebook trên Colab/T4 để kiểm tra CUDA/AMP, tải pretrained weights, VRAM, latency GPU và các thí nghiệm đầy đủ nhiều seed. Các phép kiểm tra CPU ở trên không thay thế bước đánh giá đó.
