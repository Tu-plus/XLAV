"""Build the dataset/implementation draft using the bundled document runtime."""
import csv
import json
import subprocess
import sys
from pathlib import Path
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'chapter4'
SKILL = Path(r'C:/Users/GIA HAN/.codex/plugins/cache/openai-primary-runtime/documents/26.1130.10127/skills/documents')


def table(doc, headers, rows, widths):
    if doc.paragraphs and doc.paragraphs[-1].style.name == "Caption":
        doc.paragraphs[-1].paragraph_format.keep_with_next = True
    tbl = doc.add_table(rows=1, cols=len(headers))
    tbl.autofit = False
    for cell, width in zip(tbl.columns, widths):
        cell.width = Inches(width)
    for c, text in zip(tbl.rows[0].cells, headers):
        c.text = text
        for run in c.paragraphs[0].runs:
            run.bold = True
        shade = OxmlElement('w:shd')
        shade.set(qn('w:fill'), 'E9EEF2')
        c._tc.get_or_add_tcPr().append(shade)
    repeat = OxmlElement('w:tblHeader')
    tbl.rows[0]._tr.get_or_add_trPr().append(repeat)
    for row in rows:
        cells = tbl.add_row().cells
        for cell, text in zip(cells, row):
            cell.text = str(text)
    for index, row in enumerate(tbl.rows):
        no_split = OxmlElement("w:cantSplit")
        row._tr.get_or_add_trPr().append(no_split)
        for cell, width in zip(row.cells, widths):
            cell.width = Inches(width)
            borders = OxmlElement('w:tcBorders')
            for side in ('top', 'left', 'bottom', 'right'):
                edge = OxmlElement(f'w:{side}')
                for key, val in [('val','single'),('sz','4'),('color','D9D9D9')]:
                    edge.set(qn(f'w:{key}'), val)
                borders.append(edge)
            cell._tc.get_or_add_tcPr().append(borders)
            for p in cell.paragraphs:
                p.paragraph_format.keep_with_next = index < len(tbl.rows) - 1
                p.paragraph_format.space_after = Pt(4)
                for run in p.runs:
                    run.font.size = Pt(11)
    return tbl


def main():
    OUT.mkdir(exist_ok=True)
    doc = Document()
    section = doc.sections[0]
    section.page_width, section.page_height = Inches(8.5), Inches(11)
    section.top_margin = section.bottom_margin = Inches(1)
    section.left_margin = section.right_margin = Inches(1)
    for name in ('Normal', 'Title', 'Heading 1', 'Heading 2', 'Caption'):
        style = doc.styles[name]
        style.font.name = 'Times New Roman'
        style.font.color.rgb = RGBColor(0,0,0)
        style.element.rPr.rFonts.set(qn('w:eastAsia'), 'Times New Roman')
        for attr in ('asciiTheme','hAnsiTheme','eastAsiaTheme','cstheme'):
            style.element.rPr.rFonts.attrib.pop(qn('w:'+attr), None)
        style.font.size = Pt(12 if name in ('Normal', 'Caption') else 18 if name == 'Title' else 15 if name == 'Heading 1' else 13)
        style.paragraph_format.space_after = Pt(6)
    doc.styles['Normal'].paragraph_format.line_spacing = 1.1
    doc.styles['Caption'].paragraph_format.keep_with_next = False
    for name in ('Heading 1', 'Heading 2'):
        doc.styles[name].paragraph_format.space_before = Pt(12)
        doc.styles[name].paragraph_format.keep_with_next = True
    for border in doc.styles['Title'].element.xpath('./w:pPr/w:pBdr/w:bottom'):
        border.set(qn('w:val'), 'nil')
    doc.add_heading('Chương 4. Thực nghiệm và đánh giá', 0)
    note = doc.add_paragraph('Dataset, cài đặt và kết quả — cập nhật ngày 09/12/2026')
    note.runs[0].italic = True
    doc.add_paragraph('Thí nghiệm được thiết kế để đánh giá ResNet18, ResNet18 kết hợp CBAM và ViT-Tiny trong cùng điều kiện dữ liệu, số epoch và seed. Phần này mô tả bộ dữ liệu, cách triển khai và giao thức đánh giá. Bảng độ chính xác được tổng hợp từ chín lượt huấn luyện thực tế đã hoàn tất.')
    doc.add_heading('4.1. Bộ dữ liệu và tiền xử lý', 1)
    p = doc.add_paragraph('Nghiên cứu sử dụng CIFAR-10, gồm 60.000 ảnh màu kích thước 32 × 32 thuộc 10 lớp. Tập train gốc có 50.000 ảnh và tập test có 10.000 ảnh. Mỗi lớp có 6.000 ảnh trên toàn bộ dữ liệu.')
    p.add_run('[[CIFAR_SOURCE]]')
    doc.add_paragraph('Mười lớp gồm máy bay, ô tô, chim, mèo, hươu, chó, ếch, ngựa, tàu thủy và xe tải. CIFAR-10 phù hợp với mục tiêu đối chiếu CNN và Transformer trên ảnh có độ phân giải nhỏ, đồng thời cho phép thực hiện nhiều seed trong phạm vi phần cứng của đồ án.')
    doc.add_heading('4.1.1. Phân chia dữ liệu', 2)
    doc.add_paragraph('Từ 50.000 ảnh train gốc, 5.000 ảnh được tách làm validation theo phương pháp phân tầng. Giá trị split_seed = 0 được giữ cố định, độc lập với seed huấn luyện. Các mô hình sử dụng cùng danh sách chỉ số train/validation; tập test không được dùng để chọn cấu hình hoặc checkpoint.')
    doc.add_paragraph('Bảng 4.1. Phân chia dữ liệu CIFAR-10', style='Caption')
    table(doc, ['Tập', 'Số ảnh', 'Ảnh/lớp', 'Mục đích'], [
        ['Train', '45.000', '4.500', 'Cập nhật trọng số'],
        ['Validation', '5.000', '500', 'Chọn checkpoint'],
        ['Test', '10.000', '1.000', 'Đánh giá cuối']], [1.1,1.0,1.0,3.4])
    doc.add_heading('4.1.2. Augmentation và chuẩn hóa', 2)
    doc.add_paragraph('Ảnh train được random crop 32 × 32 sau padding 4 pixel, sau đó lật ngang với xác suất 0,5. Ảnh được chuyển từ uint8 thành tensor trong khoảng [0, 1] và chuẩn hóa riêng từng kênh RGB theo x′ = (x − μ)/σ. Các giá trị được cố định trong mã nguồn: μ = (0,4914; 0,4822; 0,4465) và σ = (0,2470; 0,2435; 0,2616).')
    doc.add_paragraph('Validation và test chỉ được chuyển tensor và chuẩn hóa. Cả ba mô hình trong bảng chính nhận ảnh 32 × 32; không sử dụng resize 224, MixUp, CutMix hoặc augmentation riêng cho từng mô hình.')
    example = OUT / 'figures' / 'cifar10_examples.png'
    if example.exists():
        doc.add_picture(str(example), width=Inches(6.3))
        doc.add_paragraph('Hình 4.1. Một mẫu validation cố định mỗi lớp; ảnh phóng lớn để quan sát, đầu vào mô hình vẫn là 32 × 32.', style='Caption')
    doc.add_heading('4.2. Cài đặt và giao thức thí nghiệm', 1)
    doc.add_heading('4.2.1. Kiến trúc mô hình', 2)
    doc.add_paragraph('ResNet18 sử dụng stem convolution 3 × 3, stride 1 và bỏ max-pooling đầu vào để phù hợp ảnh CIFAR. Ở biến thể ResNet18+CBAM, attention được đặt sau convolution thứ hai và BatchNorm của cả tám residual block, trước phép cộng nhánh tắt. Channel attention dùng chung MLP cho average/max pooling, sau đó áp dụng spatial attention 7 × 7.')
    doc.add_paragraph('ViT-Tiny được huấn luyện từ đầu với patch 4 × 4, tạo 64 patch token và một class token. Mô hình có embedding 192, 12 Transformer block và 3 attention head. Đầu ra của mỗi mô hình gồm 10 logit. ViT pretrained không nằm trong bảng chính của đợt chạy này.')
    doc.add_heading('4.2.2. Siêu tham số và ngân sách', 2)
    doc.add_paragraph('Mỗi mô hình được cấu hình chạy 100 epoch trên toàn bộ 45.000 ảnh train, với ba seed 0, 1 và 2; tổng cộng chín lượt huấn luyện. Batch size được cố định ở 128. Tất cả mô hình dùng cross-entropy và cosine annealing với T_max = 100, không warm-up.')
    doc.add_paragraph('Bảng 4.2. Cấu hình optimizer được chốt trước khi chạy test', style='Caption')
    table(doc, ['Thông số', 'ResNet18 / ResNet18+CBAM', 'ViT-Tiny scratch'], [
        ['Optimizer', 'SGD, momentum 0,9', 'AdamW'],
        ['Learning rate ban đầu', '0,05', '0,0003'],
        ['Weight decay', '0,0005', '0,05'],
        ['Batch / epoch', '128 / 100', '128 / 100'],
        ['Seed', '0, 1, 2', '0, 1, 2'],
        ['Scheduler', 'Cosine annealing', 'Cosine annealing']], [1.9,2.5,2.1])
    doc.add_paragraph('Việc dùng optimizer khác nhau cho CNN và ViT là một khác biệt cấu hình cần được công bố khi bàn luận. Kết quả phản ánh các cấu hình huấn luyện đã chọn; cùng số epoch không đồng nghĩa với cùng tổng FLOPs hoặc tổng thời gian tính toán.')
    doc.add_heading('4.2.3. Môi trường thực thi và tái lập', 2)
    environment_path = ROOT / 'results' / 'chapter4_main' / 'environment.json'
    if environment_path.exists():
        env = json.loads(environment_path.read_text(encoding='utf-8'))
        text = f"Thí nghiệm chạy trên {env['platform']}, GPU {env['gpu']}, với PyTorch {env['torch']}, torchvision {env['torchvision']}, timm {env['timm']} và CUDA {env['cuda']}."
    else:
        text = 'Môi trường được chọn là Ubuntu 24.04 trong WSL trên Windows, với GPU NVIDIA GeForce RTX 5050 Laptop 8 GB đã được WSL nhận diện. Dữ liệu đã xác minh; PyTorch CUDA cho Linux đang được cài đặt. Phiên bản thư viện thực sự chạy sẽ được ghi tự động trong environment.json và cập nhật khi môi trường sẵn sàng.'
    doc.add_paragraph(text)
    doc.add_paragraph('Huấn luyện sử dụng AMP FP16 với GradScaler; validation áp dụng cùng AMP cho các mô hình. Test và đo latency chạy FP32. DataLoader dùng hai worker, pinned memory và persistent worker; tiến trình train được giới hạn bốn luồng CPU. Seed Python, NumPy, PyTorch và worker được đặt cố định; cuDNN benchmark tắt và chế độ convolution deterministic bật. Thiết lập này không bảo đảm kết quả giống từng bit giữa mọi thiết bị và phiên bản thư viện.')
    doc.add_heading('4.2.4. Lựa chọn checkpoint và độ đo', 2)
    doc.add_paragraph('Sau mỗi epoch, mô hình được đánh giá trên validation. Checkpoint có validation Top-1 cao nhất được giữ lại; nếu bằng nhau, chọn epoch sớm hơn. Sau 100 epoch, nạp checkpoint đã chọn và đánh giá test một lần. Các biểu đồ confusion matrix và Grad-CAM được tạo sau khi mô hình đã cố định, không dùng để điều chỉnh huấn luyện.')
    doc.add_paragraph('Top-1 là tỷ lệ mẫu có lớp dự đoán lớn nhất trùng nhãn thật. Bảng chính báo cáo trung bình và độ lệch chuẩn mẫu trên ba seed; kết quả chưa đủ ba seed phải ghi là tạm thời. Params là tổng số tham số. FLOPs dùng fvcore theo quy ước một multiply-add là một FLOP; những toán tử không được hỗ trợ được ghi riêng, do đó số FLOPs không đại diện toàn bộ chi phí phần cứng.')
    doc.add_paragraph('Latency được đo trên cùng GPU, batch 1, FP32, với 10 lượt warm-up và 50 lượt suy luận có đồng bộ CUDA. Thời gian train mỗi epoch không gồm validation. Từng lượt chạy lưu cấu hình, số mẫu, checkpoint và kết quả trong runs.csv; history.csv lưu loss, validation Top-1 và thời gian từng epoch.')
    doc.add_heading('4.2.5. Bảng và hình phục vụ phân tích', 2)
    doc.add_paragraph('Bộ hình gồm ví dụ dữ liệu; đường cong train loss và validation Top-1; test Top-1 trung bình và độ lệch chuẩn; test Top-1 theo GFLOPs; confusion matrix cho seed 0 của từng mô hình; và Grad-CAM từ checkpoint ResNet18+CBAM đã huấn luyện. Seed 0 được chọn trước khi xem kết quả test. Grad-CAM giải thích lớp dự đoán và không được đồng nhất với mặt nạ attention CBAM trực tiếp.')
    result_path = OUT / 'result_state.json'
    if result_path.exists():
        state = json.loads(result_path.read_text(encoding='utf-8'))
        doc.add_heading('4.3. Kết quả thực nghiệm' if state['complete'] else 'Kết quả tạm thời của các lượt đã hoàn tất', 1)
        doc.add_paragraph(f"Đã hoàn tất {state['completed_runs']}/9 lượt chạy. " + ('Các giá trị được tổng hợp trên đủ ba seed.' if state['complete'] else 'Chỉ sử dụng các lượt đã chạy xong; chưa thể kết luận về độ ổn định khi chưa đủ ba seed.'))
        rows=[]
        for row in state['rows']:
            sd=row['top1_std']
            accuracy=f"{row['top1_mean']:.2f}" + (f" ± {sd:.2f}" if sd is not None and sd==sd else '')
            rows.append([row['model'], row['n_seeds'], accuracy, f"{row['params_M']:.3f}", f"{row['gflops']:.4f}"])
        table(doc,['Mô hình','Seed','Top-1 (%)','Params (M)','GFLOPs'],rows,[2.2,0.6,1.3,1.2,1.2])
        for stem, caption in [('validation_top1','Validation Top-1 theo epoch'),('test_top1','Test Top-1 của các lượt hoàn tất')]:
            path=OUT/'figures'/f'{stem}.png'
            if path.exists():
                doc.add_picture(str(path), width=Inches(6.3))
                doc.paragraphs[-1].paragraph_format.keep_with_next = True
                doc.add_paragraph(caption,style='Caption')
    if result_path.exists() and state['complete']:
        doc.add_heading('4.4. Nhận xét và giới hạn', 1)
        doc.add_paragraph('Trong cấu hình đã khảo sát, ResNet18 đạt Top-1 cao nhất. CBAM không cải thiện độ chính xác trung bình so với baseline, đồng thời tăng latency đo được. ViT-Tiny dùng ít tham số và FLOPs được đếm hơn nhưng đạt độ chính xác thấp hơn. Các nhận xét chỉ áp dụng cho CIFAR-10 và giao thức 100 epoch này; không suy rộng thành kết luận cho mọi CNN hoặc Transformer.')
        doc.add_paragraph('Chênh lệch optimizer giữa CNN và ViT, ba seed và các toán tử chưa được fvcore đếm là giới hạn của phép so sánh. Vùng tô và thanh sai số trong biểu đồ biểu diễn độ lệch chuẩn mẫu giữa seed, không phải khoảng tin cậy. Đợt chạy có các lượt bị ngắt; chỉ chín lượt đủ 100 epoch được đưa vào bảng cuối.')
    raw=OUT/'chapter4_raw.docx'
    final=OUT/'Chuong_4_Dataset_va_Cai_dat.docx'
    doc.save(raw)
    subprocess.run([sys.executable,str(SKILL/'scripts'/'insert_note.py'),str(raw),
                    '--kind','footnote','--marker','[[CIFAR_SOURCE]]',
                    '--text','Alex Krizhevsky, Vinod Nair và Geoffrey Hinton, The CIFAR-10 and CIFAR-100 Datasets, University of Toronto, truy cập ngày 8 tháng 12 năm 2026.',
                    '--link-text','The CIFAR-10 and CIFAR-100 Datasets',
                    '--link-url','https://www.cs.toronto.edu/~kriz/cifar.html','--out',str(final)],check=True)
    print(final)


if __name__=='__main__': main()
