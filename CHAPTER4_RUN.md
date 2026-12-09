# Chạy và kiểm tra đợt thí nghiệm Chương 4

Giao thức đã chốt: CIFAR-10, 45.000 train / 5.000 validation / 10.000 test; ResNet18, ResNet18+CBAM, ViT-Tiny scratch; 100 epoch, batch 128, seed 0/1/2. Cấu hình đầy đủ nằm trong `chapter4/protocol.json`. Chạy tuần tự từng mô hình để tránh tranh VRAM và sai lệch đo latency.

```powershell
wsl.exe --exec bash '/mnt/c/mnt/c/Users/GIA HAN/Documents/ChatGPT/XLAS 2/launch_chapter4_wsl.sh'
python chapter4_status.py
```

Đợt hiện tại đang được launcher ẩn điều khiển; không mở thêm một launcher trong lúc nó còn hoạt động. Python train nằm ở `.venv-wsl/bin/python` bên trong WSL. Windows Application Control chặn DLL PyTorch Windows, nên không dùng `.venv/Scripts/python` để train.

Khi chạy lại, driver bỏ qua những model/seed đã hoàn tất đúng cấu hình. Lượt đang dở được chạy lại từ đầu; không tuyên bố resume chính xác giữa epoch. Kết quả được xuất sau mỗi lượt hoàn tất, vì vậy bảng đầu tiên sẽ có từng dòng khi lần lượt xong seed 0 của cả ba mô hình. Chỉ khi đủ 9 lượt mới có bảng trung bình/độ lệch chuẩn đầy đủ 3 seed.

- `results/chapter4_main/status.json`: tiến trình hiện tại, số lượt hoàn tất và lỗi nếu có.
- `results/chapter4_main/<model>_seed<seed>.log`: log train/eval theo epoch.
- `results/chapter4_main/environment.json`: GPU, phiên bản, giao thức và hash mã nguồn.
- `results/chapter4_main/runs.csv`, `history.csv`, `.pth`: số liệu và checkpoint thật.
- `chapter4/ket_qua_chinh.csv`: bảng tạm hoặc bảng cuối tùy số seed đã hoàn tất.
- `chapter4/figures/`: ảnh dữ liệu, loss, validation Top-1, test Top-1, accuracy/GFLOPs, confusion matrix và Grad-CAM.
- `chapter4/Chuong_4_Dataset_va_Cai_dat.docx`, `.pdf`: bản thảo dataset và cài đặt đã kiểm tra bố cục.
- `chapter4/dataset_cai_dat.tex`, `references.bib`: nguồn để ghép vào báo cáo LaTeX.

Trong thời gian chạy, tiến trình yêu cầu Windows giữ hệ thống thức; khi thoát sẽ giải phóng yêu cầu. Cần giữ nguồn điện và không đóng nắp/tắt máy nếu muốn các lượt dài hoàn tất. Không có thay đổi vĩnh viễn nào đối với power plan.

Dữ liệu và checkpoint chỉ lưu cục bộ; `.gitignore` loại chúng khỏi commit. Không gộp kết quả dữ liệu tổng hợp hoặc pilot khác cấu hình vào bảng chính. Phần pretrained trình bày riêng nếu sau này có chạy, không tự động thêm vào 9 lượt chính.


Đợt chạy đã hoàn tất 09/12/2026. Dùng `chapter4/chuong4_hoan_chinh.tex` hoặc Word/PDF 5 trang; dữ liệu nguồn kiểm toán ở `chapter4/runs_completed.csv` và `history_completed.csv`. Để xuất lại PDF sau khi sửa Word, chạy `render_chapter4_wsl.sh` trong WSL có LibreOffice Writer. Không khởi động lại train chỉ để tạo báo cáo.
