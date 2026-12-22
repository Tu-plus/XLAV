"""
models_cnn.py — Định nghĩa mô hình ResNet18 + CBAM và các biến thể Ablation Study
(Dùng cho Đồ án 1.7: Khảo sát Channel-Spatial Attention với CBAM trên CIFAR-10/100)

Kiến trúc tuân theo bài báo gốc:
    Woo et al., "CBAM: Convolutional Block Attention Module", ECCV 2018.

Trong ResNet18 của thư viện `timm`, tham số `block_args=dict(attn_layer=...)` sẽ tự động
chèn module attention vào cuối nhánh chính của mỗi BasicBlock (sau Conv2 + BN2 và ngay
trước phép cộng kết nối tắt / residual skip connection).
"""

import torch
import torch.nn as nn
import timm


class ChannelAttention(nn.Module):
    """
    Module Chú ý theo Kênh (Channel Attention Module - CAM).
    Mục tiêu: Trả lời câu hỏi "CÁI GÌ (đặc trưng/kênh nào) là quan trọng?".

    Công thức bài báo CBAM:
        M_c(F) = Sigmoid( MLP(AvgPool(F)) + MLP(MaxPool(F)) )
    """

    def __init__(self, in_planes, ratio=16):
        super().__init__()
        # Hệ số nén kênh r = 16 (theo bài báo gốc) để giảm mạnh số tham số của MLP.
        # Dùng max(1, ...) để tránh trường hợp số kênh ẩn bị bằng 0 nếu in_planes < 16.
        hidden = max(1, in_planes // ratio)

        # Nén không gian (H x W) -> (1 x 1) cho từng kênh:
        # - AdaptiveAvgPool2d(1): gom thông tin ngữ cảnh trung bình toàn cục trên mỗi kênh.
        # - AdaptiveMaxPool2d(1): gom tín hiệu đặc trưng nổi bật nhất trên mỗi kênh.
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        # Mạng MLP 2 tầng DÙNG CHUNG (shared MLP) cho cả nhánh AvgPool và MaxPool.
        # Cài đặt bằng Conv2d kernel 1x1 tương đương với Linear nhưng giữ nguyên
        # định dạng tensor 4D (B, C, 1, 1), không cần flatten/reshape.
        self.fc = nn.Sequential(
            nn.Conv2d(in_planes, hidden, kernel_size=1, bias=False),
            # Đặt inplace=False để tránh lỗi ghi đè tensor khi gắn backward hook cho Grad-CAM.
            nn.ReLU(inplace=False),
            nn.Conv2d(hidden, in_planes, kernel_size=1, bias=False),
        )
        # Hàm Sigmoid đưa trọng số chú ý của từng kênh về khoảng [0, 1].
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x có kích thước (B, C, H, W)
        avg_out = self.fc(self.avg_pool(x))  # (B, C, 1, 1)
        max_out = self.fc(self.max_pool(x))  # (B, C, 1, 1)
        # Cộng 2 vector đặc trưng kênh rồi qua Sigmoid -> bản đồ trọng số kênh M_c(F)
        return self.sigmoid(avg_out + max_out)


class SpatialAttention(nn.Module):
    """
    Module Chú ý theo Không gian (Spatial Attention Module - SAM).
    Mục tiêu: Trả lời câu hỏi "Ở ĐÂU (vùng không gian nào trên ảnh) là quan trọng?".

    Công thức bài báo CBAM:
        M_s(F') = Sigmoid( BN( Conv7x7( [AvgPool_channel(F') ; MaxPool_channel(F')] ) ) )
    """

    def __init__(self, kernel_size=7):
        super().__init__()
        # Dùng kernel 7x7 (padding=3 để giữ nguyên kích thước H x W) theo bài báo gốc:
        # vùng tiếp nhận (receptive field) rộng giúp nắm bắt ngữ cảnh lân cận tốt hơn 3x3.
        # Đầu vào có 2 kênh (1 kênh từ AvgPool, 1 kênh từ MaxPool), đầu ra 1 bản đồ không gian.
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=kernel_size // 2, bias=False)
        # BatchNorm trước sigmoid, như mã nguồn chính thức của CBAM và như mô tả ở Chương 4.
        self.bn = nn.BatchNorm2d(1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # Nén dọc theo trục kênh (dim=1) tại từng tọa độ không gian (h, w):
        avg_out = torch.mean(x, dim=1, keepdim=True)        # (B, 1, H, W)
        max_out, _ = torch.max(x, dim=1, keepdim=True)      # (B, 1, H, W)
        # Ghép 2 bản đồ thống kê theo chiều kênh -> (B, 2, H, W)
        x_cat = torch.cat([avg_out, max_out], dim=1)
        # Tích chập 7x7 + Sigmoid -> bản đồ trọng số không gian M_s(F') kích thước (B, 1, H, W)
        return self.sigmoid(self.bn(self.conv(x_cat)))


class CBAM(nn.Module):
    """
    Khối CBAM đầy đủ kết hợp nối tiếp: Channel Attention -> Spatial Attention.
        F'  = M_c(F)  * F    (nhân từng phần tử, broadcast theo H, W)
        F'' = M_s(F') * F'   (nhân từng phần tử, broadcast theo C)

    Hỗ trợ cờ `use_ca` và `use_sa` để thực hiện Ablation Study (bỏ riêng từng nhánh).
    Tham số `**kwargs` để nhận các tham số phụ do `timm` truyền vào khi khởi tạo block.
    """

    def __init__(self, channels, ratio=16, kernel_size=7, use_ca=True, use_sa=True, **kwargs):
        super().__init__()
        self.ca = ChannelAttention(channels, ratio) if use_ca else None
        self.sa = SpatialAttention(kernel_size) if use_sa else None

    def forward(self, x):
        out = x
        # Bước 1: Lọc kênh quan trọng trước (nếu bật Channel Attention)
        if self.ca is not None:
            out = out * self.ca(out)
        # Bước 2: Lọc vùng không gian quan trọng sau (nếu bật Spatial Attention)
        if self.sa is not None:
            out = out * self.sa(out)
        return out


class CBAMChannelOnly(CBAM):
    """Biến thể Ablation 1: Chỉ giữ Channel Attention, bỏ Spatial Attention."""
    def __init__(self, channels, **kwargs):
        super().__init__(channels, use_ca=True, use_sa=False, **kwargs)


class CBAMSpatialOnly(CBAM):
    """Biến thể Ablation 2: Chỉ giữ Spatial Attention, bỏ Channel Attention."""
    def __init__(self, channels, **kwargs):
        super().__init__(channels, use_ca=False, use_sa=True, **kwargs)


def make_resnet18(k, attn="none"):
    """
    Khởi tạo ResNet18 tùy biến cho ảnh CIFAR (32x32) với 4 chế độ attention:
      - "none": ResNet18 gốc (baseline, không có attention)
      - "cbam": ResNet18 + CBAM đầy đủ (Channel -> Spatial)
      - "ca"  : ResNet18 + Channel Attention (Ablation: bỏ Spatial)
      - "sa"  : ResNet18 + Spatial Attention (Ablation: bỏ Channel)
    """
    attn_map = {
        "none": None,
        "cbam": CBAM,
        "ca": CBAMChannelOnly,
        "sa": CBAMSpatialOnly,
    }
    if attn not in attn_map:
        raise ValueError(f"Chế độ attn không hợp lệ: {attn}. Chọn trong {list(attn_map)}")

    attn_cls = attn_map[attn]
    # Truyền lớp attention vào `block_args` để timm tự động gắn vào cả 8 BasicBlock
    kw = dict(block_args=dict(attn_layer=attn_cls)) if attn_cls is not None else {}
    m = timm.create_model("resnet18", pretrained=False, num_classes=k, **kw)

    # Điều chỉnh tầng đầu vào (stem) cho ảnh CIFAR kích thước nhỏ 32x32:
    # - Stem gốc của ImageNet (224x224) dùng Conv 7x7 stride=2 + MaxPool stride=2,
    #   sẽ giảm kích thước ảnh xuống 8x8 quá sớm, làm mất nhiều chi tiết không gian.
    # - Thay bằng Conv 3x3 stride=1, padding=1 và bỏ MaxPool để giữ nguyên 32x32 ở stage 1.
    m.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    nn.init.kaiming_normal_(m.conv1.weight, mode="fan_out", nonlinearity="relu")
    m.maxpool = nn.Identity()

    # Kiểm tra chắc chắn CBAM đã được gắn đủ vào toàn bộ 8 BasicBlock (4 stage x 2 block)
    if attn_cls is not None:
        n = sum(isinstance(mod, CBAM) for mod in m.modules())
        assert n == 8, f"Kỳ vọng 8 block gắn {attn} trong ResNet18, nhưng chỉ tìm thấy {n}!"
    return m


# Bảng đăng ký chuẩn để notebook khung chung của TV1 tự động nạp qua importlib
SPECS = {
    "resnet18":      dict(build=lambda k: make_resnet18(k, "none"), img_size=32),
    "resnet18_cbam": dict(build=lambda k: make_resnet18(k, "cbam"), img_size=32),
    "resnet18_ca":   dict(build=lambda k: make_resnet18(k, "ca"),   img_size=32),  # bỏ Spatial
    "resnet18_sa":   dict(build=lambda k: make_resnet18(k, "sa"),   img_size=32),  # bỏ Channel
}


if __name__ == "__main__":
    # Tự kiểm tra nhanh kích thước đầu ra và số lượng tham số của cả 4 cấu hình
    x = torch.randn(2, 3, 32, 32)
    for name, spec in SPECS.items():
        model = spec["build"](10)
        y = model(x)
        params_m = sum(p.numel() for p in model.parameters()) / 1e6
        print(f"{name:15s} | out: {tuple(y.shape)} | params: {params_m:.4f}M")