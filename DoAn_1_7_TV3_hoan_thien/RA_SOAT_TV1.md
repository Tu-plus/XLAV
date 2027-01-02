# TV3 đọc chéo phần TV1

Đọc trên nguồn LaTeX mới nhất nhóm gửi. Các nhận xét dưới đây dành cho TV1 xử lý khi ghép bản cuối; không tự điền đánh giá thành viên hoặc thay đổi số liệu nhóm.

1. **Overview.tex, mục 1.2.1:** câu “cùng quy trình huấn luyện” dễ gây hiểu rằng optimizer giống nhau, trong khi CNN dùng SGD và ViT dùng AdamW. Đề xuất thay cụm này bằng: “cùng cách chia dữ liệu, tiền xử lý và ngân sách 100 epoch, đồng thời công khai khác biệt về optimizer và siêu tham số”. Cũng nên giới hạn nhận định “chưa có nghiên cứu nào” trong phạm vi các tài liệu đã khảo sát, tránh tuyên bố bao quát toàn bộ nghiên cứu.

2. **FrontMatter.tex, Tóm tắt:** chưa nhắc ablation và vẫn kết thúc bằng “một cấu hình phần cứng”, trong khi mục 4.3.1 mô tả RTX 5050 cho bảng chính và Tesla T4 cho ablation. Câu bổ sung đề xuất: “Một thí nghiệm ablation riêng trên Tesla T4 so sánh CA, SA và CBAM đầy đủ trong ngân sách 50 epoch, một seed; các số liệu này được phân tích riêng với thí nghiệm chính trên RTX 5050.” Đổi câu giới hạn thành: “Các kết luận gắn với CIFAR-10 và những cấu hình huấn luyện, phần cứng đã nêu; chưa kiểm chứng trên bộ dữ liệu khác.”

3. **RelatedWorks.tex, mục 2.3.2:** đoạn về SAM chưa gắn trích dẫn cụ thể cho kết luận huấn luyện ViT không cần dữ liệu ngoài. Cần TV1 bổ sung nguồn thực nghiệm phù hợp cho nhận định này hoặc bỏ phần SAM và chỉ giữ nhận định đã có nguồn cho DeiT. Không nên gắn một bài chỉ giới thiệu optimizer SAM để mặc nhiên chứng minh kết quả ViT cụ thể.

4. **FrontMatter.tex, bảng Đánh giá thành viên:** vẫn có các ô “Chờ điền”. TV1/nhóm cần thống nhất đánh giá thực tế. Những giá trị này không suy ra từ kết quả chạy và không nên tự điền 100% cho tất cả.

5. **Conclusion.tex:** các số bảng/hình được gõ cứng bằng `\newcommand`, dễ sai nếu nhóm chèn hình mới trước chúng. Các số tham chiếu Chương 4 trong bản TV3 này giữ thứ tự như nguồn mới nhất, nhưng nên đổi dần sang `\ref{...}` ở lần ghép cuối. Riêng Hình encoder mới thuộc Chương 3, không làm tăng số hình Chương 4.

6. **Chương 5, hướng phát triển:** mô tả GAP cho ViT như cách làm đầu phân loại “giống nhau hơn” chỉ đúng ở mức phép tổng hợp token/vị trí. GAP không khiến backbone, representation hay optimizer trở nên tương đương. Khi bảo vệ nên nói đây là kiểm tra ảnh hưởng của cơ chế tổng hợp, chưa phải bảo đảm công bằng toàn bộ so sánh.

7. **Bằng chứng số liệu:** bảng chính đã đối chiếu được với 9 lượt và 900 epoch. ZIP đã có thư mục evidence nên có thể giữ câu nhắc thư mục này ở mục 4.5. Số liệu ablation chỉ có trong báo cáo/hình gửi, chưa có CSV/log gốc trong gói bằng chứng này; cần TV2 đưa lên repo để kiểm toán độc lập. Không thay số liệu ablation bằng bảng scratch và không dùng khác biệt giữa hai bảng để suy ra tác động của số epoch.

8. **Mã nguồn:** báo cáo trước đó trỏ về `main` trong khi mã thí nghiệm chính nằm ở `Han`. Bản TV3 đã đổi đường dẫn phần mã thí nghiệm chính sang `Han`. TV2 có thể thêm link nhánh `cbam` cho ablation sau khi xác nhận đúng nhánh và CSV/log. Việc hợp nhất các nhánh vào main cần nhóm thực hiện và kiểm tra cùng nhau.
