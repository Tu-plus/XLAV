# Bàn giao phần TV3 — Trần Ngọc Gia Hân, 24120178

Đối chiếu bản `DoAn_1_7_latex (1).zip` và tài liệu họp `Xlav mới nhất.pdf` (3 trang). Bản gốc đã có bảng kết quả chính, feature map ViT và Attention Rollout. Bản này bổ sung những nhiệm vụ TV3 còn thiếu trong tài liệu họp. Không chạy thêm thí nghiệm và không thay đổi số liệu ablation CBAM của nhóm.

| Việc giao TV3 | Tình trạng bản gửi | Sản phẩm hoàn thiện |
|---|---|---|
| Giải thích từng bước Q, K, V và cách các patch chú ý nhau | Chỉ có công thức và một câu | Mục 3.3.2: kích thước tensor, bốn bước cho vùng tai mèo, ý nghĩa hàng/cột và softmax |
| Ví dụ số nhỏ cho ViT | Chưa có | Mục 3.3.2: điểm (1,0,-1), trọng số (0,66524; 0,24473; 0,09003), đầu ra (0,57521; 0,48946). `evidence/qkv_example.json` lưu giá trị chưa làm tròn |
| Công thức multi-head | Chưa có | Mục 3.3.3: head riêng, phép concat, phép chiếu đầu ra, 3 head × 64 chiều |
| Sơ đồ và công thức encoder block | Chưa có | Mục 3.3.4 và `tables/fig_vit_encoder.tex`: pre-norm, hai residual, MLP 192–768–192, đầu phân loại CLS |
| Gom giải thích “tri thức” | Chưa có mục riêng | Mục 3.7: thiên kiến kiến trúc, chưng cất, ConViT, Swin và chuyển giao qua pretraining |
| Bàn luận ViT overfit | Chương 5 đã nhắc, mục 4.7 chưa có chứng cứ cụ thể | Mục 4.7: loss/validation cuối 100 epoch, phân biệt checkpoint tốt nhất và epoch cuối |
| Nhắc máy bay bị đoán thành xe tải | Hình đã thể hiện, chưa phân tích | Mục 4.6.3: test #3, nhãn 0, dự đoán 9, checkpoint seed 0 epoch 86; xác minh trực tiếp trong `evidence/tv3_verification.json` |
| Slide kết quả ViT | Không có file slide trong tài liệu gửi | Đã tạo bộ 2 slide độc lập: kết quả theo seed và phân tích overfit/feature map/lỗi dự đoán. Page ID `page_75a03d6aa4d48191877eb53ac1c1bf94` |
| TV3 đọc chéo phần TV1 | Chưa có biên bản | `RA_SOAT_TV1.md`: nhận xét cụ thể và câu thay thế đề xuất |

## Số liệu đã đối chiếu

ViT-Tiny có đủ 3 lượt hoàn tất, mỗi lượt 100 epoch, tổng 300 hàng lịch sử. Test Top-1 theo seed 0/1/2 là 81,73/81,55/81,39%; trung bình 81,5566667%, độ lệch chuẩn mẫu 0,1700980%. Checkpoint tốt nhất lần lượt ở epoch 86/85/84. Không lấy epoch 100 thay cho checkpoint tốt nhất khi báo cáo test.

Tại epoch 100, loss train trung bình là 0,01055918 và Top-1 validation trung bình 81,1066667%. Đây là dấu hiệu overfit trong cấu hình đã chạy, không chứng minh riêng nguyên nhân từ dữ liệu hay kiến trúc. Các ảnh Rollout không phụ thuộc lớp đích và không đủ để quy kết nguyên nhân sai.

Nhánh pretrained có trong `models_vit.py`, nhưng chưa có kết quả fine-tuning. Nhánh đó dùng ViT-Small 224×224, khác ViT-Tiny scratch 32×32. Không gộp vào bảng scratch, không tuyên bố đã chạy. Tài liệu họp mới chốt khóa thí nghiệm nên bản bàn giao này chỉ dùng kết quả đã hoàn tất.

## Cập nhật Overleaf đang dùng

Cách ít thay đổi nhất là thay đúng **`Method.tex`**, **`Implementation.tex`**, rồi tải thêm **`tables/fig_vit_encoder.tex`**. Giữ nguyên cấu trúc thư mục. Sơ đồ encoder dùng TikZ, không cần upload ảnh mới. Những ảnh đã có trong ZIP mới nhất được giữ nguyên. Chọn `main.tex` làm Main document và XeLaTeX làm Compiler, rồi Recompile.

Nếu muốn cập nhật toàn bộ: giải nén ZIP bàn giao vào máy, mở project Overleaf hiện có, chọn Upload và kéo toàn bộ nội dung bên trong thư mục giải nén vào gốc project, xác nhận Replace cho các file trùng tên. Không chọn New Project. Khi tải thư mục con, kiểm tra `tables/` và `figures/` vẫn nằm đúng cấp. Link project của nhóm được giữ nguyên.

`evidence/` đã có CSV/log tổng hợp cần cho mục 4.5. Thư mục này là số liệu đối chiếu, không phải dữ liệu ảnh hay checkpoint huấn luyện. Đường dẫn checkpoint trong CSV là đường dẫn trên máy chạy gốc và cần điều chỉnh nếu chuyển sang máy khác.

## Kiểm tra lại bằng mã

Từ gốc repo trong WSL đã có môi trường, data và checkpoint:

```bash
PYTHONPATH=. OMP_NUM_THREADS=2 .venv-wsl/bin/python DoAn_1_7_TV3_hoan_thien/tools/verify_tv3.py
```

Script chỉ đọc checkpoint, kiểm tra 300 epoch và suy luận trên 4 ảnh test; không huấn luyện thêm. `generate_features.py` cũng chạy từ gốc repo với `PYTHONPATH=.` và xuất hình vào thư mục `figures/` của bản báo cáo này.

## Phần còn cần nhóm thực hiện

Hai slide mới là phần nội dung ViT để ghép vào deck nhóm, chưa sửa trực tiếp trang 2/20/21/22 vì không có deck gốc hoặc đường dẫn chỉnh sửa. TV2 cần đọc chéo phần TV3; TV1 rà đoạn “tri thức”. Đây là xác nhận của thành viên khác, không được thay bằng tuyên bố tự duyệt.

Các việc đẩy CSV/log ablation, sửa hình ablation, chốt đánh giá thành viên và hợp nhất nhánh `Han`/`cbam` vào `main` thuộc phần nhóm/TV1/TV2. Không tuyên bố những việc đó đã hoàn thành trong lần bàn giao TV3 này.
