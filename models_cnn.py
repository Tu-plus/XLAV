import torch
import torch.nn as nn
import timm

class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        return self.sigmoid(avg_out + max_out)

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size//2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x_cat = torch.cat([avg_out, max_out], dim=1)
        return self.sigmoid(self.conv(x_cat))

class CBAM(nn.Module):
    def __init__(self, in_planes, ratio=16, kernel_size=7):
        super().__init__()
        self.ca = ChannelAttention(in_planes, ratio)
        self.sa = SpatialAttention(kernel_size)

    def forward(self, x):
        out = x * self.ca(x)
        out = out * self.sa(out)
        return out

def make_resnet18(k, use_cbam=False):
    # Khởi tạo ResNet18 từ timm
    if use_cbam:
        m = timm.create_model("resnet18", pretrained=False, num_classes=k, block_args=dict(attn_layer="cbam"))
    else:
        m = timm.create_model("resnet18", pretrained=False, num_classes=k)
    
    # Điều chỉnh lớp Conv1 để phù hợp với ảnh 32x32 của CIFAR
    m.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
    m.maxpool = nn.Identity()
    return m

# Đăng ký mô hình để bộ khung của TV1 tự động nạp
SPECS = {
    "resnet18": dict(build=lambda k: make_resnet18(k, False), img_size=32),
    "resnet18_cbam": dict(build=lambda k: make_resnet18(k, True), img_size=32)
}
