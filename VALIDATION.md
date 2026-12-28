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


## Chuẩn bị thí nghiệm chính ngày 08/12/2026

Đã tải CIFAR-10 chính thức và xác nhận MD5 `c58f30108f718f92721af3b95e74349a`. Đã kiểm tra split thực tế 45.000 train / 5.000 validation, mỗi lớp 4.500/500 ảnh; test gốc có 10.000 ảnh. Hình ví dụ validation là dữ liệu thật, không phải ảnh tổng hợp.

Giao thức được người dùng chốt: 100 epoch × 3 seed cho ResNet18, ResNet18+CBAM và ViT-Tiny scratch. Driver chạy theo seed để sớm có bảng đầu tiên đủ ba mô hình; chỉ tổng hợp lượt hoàn tất. Đã thêm xuất loss/Top-1, confusion matrix, Grad-CAM, Attention Rollout và bảng LaTeX.

Windows Application Control chặn `torch/lib/shm.dll` với WinError 4551, nên không công bố kiểm tra CUDA Windows là thành công. Người dùng đã chọn Ubuntu 24.04 trong WSL; WSL xác nhận GPU RTX 5050 Laptop 8 GB. Tại thời điểm ghi mục này, pipeline đang chuẩn bị các wheel CUDA Linux; chưa có kết quả accuracy chính hoặc lượt 100 epoch hoàn tất. Launcher sẽ kiểm tra dependency, CUDA và bộ unittest mở rộng trước khi train; log WSL là nguồn xác nhận các kiểm tra đó.

Bản Word dataset/cài đặt đã render bằng Word ở chế độ ẩn và kiểm tra từng trang, gồm bảng split, cấu hình optimizer, hình dữ liệu thật và footnote nguồn CIFAR. Không coi kiểm tra cú pháp hoặc việc tải thư viện là kiểm tra huấn luyện thành công.


## Hoàn tất ngày 09/12/2026

Đã xác minh 9 lượt thực tế, mỗi lượt 100 epoch và 45.000 ảnh train, đủ seed 0/1/2 cho ba mô hình. CUDA AMP forward/backward cả ba kiến trúc PASS; 13/13 unittest PASS trong WSL. Các đoạn trước là nhật ký lịch sử, không phải trạng thái hiện tại. Nhánh pretrained chưa được chạy trong đợt này. Kết quả cuối và môi trường khóa nằm trong chapter4/.

PDF mới đã render bằng LibreOffice WSL với font Times của máy và kiểm tra cả 5 trang. Đã sửa ngắt bảng/chú thích; bản PDF cũ được thay thế. Các CSV runs_completed/history_completed chỉ chứa 9 lượt hoàn tất và đúng 900 epoch; loại bỏ các lượt bị ngắt.

Rà soát cuối 09/12: 13/13 unittest PASS sau đồng bộ cấu hình ViT trong notebook và bộ xuất bảng. Kiểm tra độc lập mean/std và checkpoint PASS; PDF 5 trang đã kiểm tra bằng ảnh render, có số liệu thật đủ ba seed.
