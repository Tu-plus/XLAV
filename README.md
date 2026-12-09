# XLAV — Thí nghiệm CNN, CBAM và Vision Transformer trên CIFAR

Khung dùng chung theo PDF phân công: ResNet18 và ResNet18+CBAM (`models_cnn.py`), ViT-Tiny học từ đầu và ViT-Small pretrained (`models_vit.py`). Notebook và CLI dùng cùng mã trong `experiment.py`.

## Cài đặt và chạy

Python 3.10 trở lên. Cài cặp PyTorch/torchvision tương thích với máy theo [hướng dẫn PyTorch](https://pytorch.org/get-started/locally/), sau đó:

```bash
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
python -m unittest discover -s tests -v
python run.py train --models tiny_cnn --subset 2000 --epochs 2 --out-dir results/smoke
python run.py report --out-dir results/smoke
```

Trên Windows, nếu DataLoader không khởi động được, thêm `--num-workers 0`. CLI có main guard cho multiprocessing. CPU được hỗ trợ; AMP tự tắt khi không có CUDA.

**Colab:** mở `khung_chung_thi_nghiem.ipynb`, chọn T4 GPU. Upload tất cả file `.py` và `requirements.txt` vào `/content` hoặc `MyDrive/DoAn1.7/code`. Chạy từng ô. Notebook mount Drive để lưu kết quả; các lượt huấn luyện chính phải bật cờ `RUN_MAIN`/`RUN_PRETRAINED` sau khi chốt ngân sách.

## Giao thức thí nghiệm

- CIFAR-10 mặc định; hỗ trợ CIFAR-100. Tách validation phân tầng từ tập train gốc, cố định bằng `split_seed=0`: 45.000 train, 5.000 validation, 10.000 test. `subset` lấy từ train sau khi chia, giống nhau giữa mô hình và seed. CLI `--subset 0` dùng đủ train.
- Train: random crop 32, padding 4 và horizontal flip; validation/test không augmentation. ViT pretrained resize bicubic 224 sau crop/flip, dùng normalization từ pretrained config. CNN/ViT scratch dùng ảnh 32 và thống kê CIFAR.
- Chọn checkpoint tốt nhất theo **validation Top-1**; tie giữ epoch sớm hơn. Đánh giá test một lần bằng checkpoint đã chọn, FP32. Đường cong theo epoch dùng validation, không dùng test để chọn mô hình/cấu hình.
- SGD momentum 0,9 hoặc AdamW; cosine LR; cross-entropy; AMP chỉ trên CUDA. Ghi seed, optimizer, LR, weight decay, phiên bản thư viện, batch, split, kích thước dữ liệu và preprocessing. Cố định seed/worker và tắt cuDNN benchmark; không cam kết giống bit giữa thiết bị/phiên bản.
- Bảng chính chỉ có mô hình học từ đầu. ViT pretrained có bảng và biểu đồ riêng, ghi nguồn ImageNet-21k → ImageNet-1k, ảnh 224×224.

Chạy bảng chính (ví dụ cấu hình cần chốt trên validation):

```bash
python run.py train --models resnet18 resnet18_cbam vit_tiny_scratch --subset 0 --epochs 100 --seeds 0 1 2 --out-dir results/Han
python run.py train --models vit_small_pretrained --subset 0 --epochs 100 --seeds 0 1 2 --optimizer adamw --lr 0.0001 --weight-decay 0.05 --batch 32 --out-dir results/Han
python run.py report --out-dir results/Han
```

Mỗi người dùng `out_dir` riêng. Không chạy nhiều tiến trình ghi cùng CSV. Cấu hình dài ở trên là ví dụ, không phải kết quả hay cấu hình đã tối ưu. Dự toán giờ GPU từng mô hình = giây train/epoch × epochs × số seed / 3600; cộng validation/test và dự phòng. Chạy pilot trên đúng GPU trước. Nếu chỉ có một seed phải ghi rõ hạn chế.

## Mô hình và giải thích

ResNet18 dùng stem conv 3×3, stride 1, bỏ max-pool cho ảnh CIFAR. CBAM gắn vào **cả 8 BasicBlock trước phép cộng residual**, channel attention dùng MLP chung cho average/max pooling, sau đó spatial attention 7×7 có BatchNorm. Tham khảo [mã CBAM chính thức](https://github.com/Jongchan/attention-module), triển khai lại bằng PyTorch hiện tại; không phụ thuộc `timm.block_args` vốn dễ khác giữa phiên bản.

ViT-Tiny scratch: depth 12, embedding 192, 3 head, ảnh 32, patch 4 → 64 patch token và một class token. ViT-Small pretrained: [timm model card](https://huggingface.co/timm/vit_small_patch16_224.augreg_in21k_ft_in1k), fine-tune toàn bộ mạng. Khôi phục checkpoint không tải lại trọng số pretrained.

```bash
python run.py gradcam results/Han/<run_id>.pth --output results/Han/gradcam_cbam.png
```

Grad-CAM chỉ nhận checkpoint ResNet18+CBAM đã huấn luyện, lấy gradient ở residual block cuối, giải thích lớp dự đoán và ghi nhãn thật/dự đoán. Đây là Grad-CAM, không phải mặt nạ CBAM trực tiếp.

## Kết quả và quy ước đo

Mỗi lần chạy có ID duy nhất và lưu:

- `history.csv`: train loss, LR, validation Top-1/Top-5, thời gian train từng epoch.
- `runs.csv`: test Top-1/Top-5, epoch được chọn, cấu hình, số mẫu, Params, GFLOPs, latency và đường dẫn checkpoint.
- `<run_id>.pth`: state dict, cấu hình và thông tin checkpoint. Chỉ nạp file tin cậy.

FLOPs dùng fvcore: một multiply-add tính là một FLOP (gần MACs); **không phải toàn bộ phép toán phần cứng**. `flops_unsupported` ghi rõ toán tử chưa đếm, không giấu phần thiếu. Tạm tắt fused attention khi trace để đếm phép nhân attention của ViT, sau đó khôi phục trước train/latency. Latency: batch 1, FP32, 10 warm-up, 50 lượt đo, đồng bộ CUDA; chỉ so sánh trên cùng phần cứng/thiết lập. Thời gian train/epoch không gồm validation. Top-5 chủ yếu có ý nghĩa với CIFAR-100.

Báo cáo tạo `summary.csv`, `summary_scratch.csv`, `summary_pretrained.csv` và các biểu đồ PNG/PDF. Mỗi dòng là một model + protocol; protocol phân biệt dataset, split, subset, optimizer, LR, epochs, normalization và runtime. Các seed khác nhau mới là replicate; chạy lại cùng seed chỉ dùng lần hoàn tất cuối. Std để trống khi chỉ có một seed. Không gộp các cấu hình/dataset khác nhau thành một giá trị trung bình; xem cấu hình trước khi so sánh các điểm trên biểu đồ.

## Kiểm tra

`tests/test_experiment.py` kiểm tra forward/backward CNN/CBAM/ViT, 8 vị trí CBAM có gradient, kiến trúc pretrained không tải mạng, split không trùng lặp, Top-k, chọn checkpoint theo validation, test chỉ chạy cuối, CSV, báo cáo PNG/PDF, Grad-CAM và notebook sạch outputs. Dữ liệu tổng hợp trong kiểm thử chỉ dùng xác minh pipeline, không phải số liệu thí nghiệm.

Không đưa dataset, checkpoint, dữ liệu đăng nhập hoặc kết quả lớn vào Git. Đợt GPU chính đã chạy đủ trong WSL; pretrained weights chưa được kiểm tra trong đợt này; xem `VALIDATION.md` để biết các bước đã thực sự kiểm tra.


## Đợt thí nghiệm Chương 4

Xem [CHAPTER4_RUN.md](CHAPTER4_RUN.md) và `chapter4/protocol.json` cho đợt CIFAR-10 toàn bộ train, 100 epoch × 3 seed. Môi trường được chọn là Ubuntu 24.04 trong WSL. `launch_chapter4_wsl.sh` chuẩn bị môi trường, kiểm tra CUDA và chạy đủ chín lượt; `chapter4_status.py` đọc tiến độ mà không cần import PyTorch. Không mở thêm launcher khi một đợt đang hoạt động.

Nguồn LaTeX, Word/PDF phần dataset/cài đặt và hình ví dụ dữ liệu nằm trong `chapter4/`. `chapter4_artifacts.py` chỉ tạo bảng accuracy từ các lượt hoàn tất; bản chưa đủ ba seed được đánh dấu tạm thời. Xem mục ngày 08/12/2026 trong `VALIDATION.md` để phân biệt phần đã kiểm tra với phần đang chuẩn bị.


## Kết quả chính đã hoàn tất — 09/12/2026

Đủ 9 lượt × 100 epoch, ba seed mỗi mô hình. Top-1 test (trung bình ± độ lệch chuẩn mẫu): ResNet18 **94,55 ± 0,15%**, ResNet18+CBAM **94,21 ± 0,06%**, ViT-Tiny **81,56 ± 0,17%**. Xem `chapter4/ket_qua_chinh.csv`, `chapter4/chuong4_hoan_chinh.tex`, Word/PDF và thư mục hình. `chapter4/audit.json` ghi kiểm tra 900 epoch hoàn tất và đối chiếu số liệu. Các đoạn nhật ký chuẩn bị trong VALIDATION.md mang tính lịch sử.
