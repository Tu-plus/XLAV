"""CIFAR ResNet18 with optional CBAM before each residual addition.

Architecture reference: https://github.com/Jongchan/attention-module
CBAM uses shared average/max channel gates followed by the spatial gate.
"""
import torch
from torch import nn
from torchvision.models.resnet import BasicBlock, ResNet


class CBAM(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden = max(channels // reduction, 1)
        self.mlp = nn.Sequential(nn.Conv2d(channels, hidden, 1), nn.ReLU(),
                                 nn.Conv2d(hidden, channels, 1))
        self.spatial = nn.Sequential(nn.Conv2d(2, 1, 7, padding=3, bias=False),
                                    nn.BatchNorm2d(1, eps=1e-5, momentum=0.01))

    def forward(self, x):
        avg = x.mean((2, 3), keepdim=True)
        maximum = x.amax((2, 3), keepdim=True)
        x = x * torch.sigmoid(self.mlp(avg) + self.mlp(maximum))
        pooled = torch.cat((x.amax(1, keepdim=True), x.mean(1, keepdim=True)), dim=1)
        return x * torch.sigmoid(self.spatial(pooled))


class CBAMBlock(BasicBlock):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.cbam = CBAM(self.conv2.out_channels)
        self.relu = nn.ReLU(inplace=False)

    def forward(self, x):
        identity = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.cbam(self.bn2(self.conv2(out)))
        return self.relu(out + identity)


def build_model(num_classes, cbam=False):
    if num_classes < 2:
        raise ValueError("num_classes must be >= 2")
    model = ResNet(CBAMBlock if cbam else BasicBlock, [2, 2, 2, 2], num_classes=num_classes)
    model.conv1 = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
    nn.init.kaiming_normal_(model.conv1.weight, mode="fan_out", nonlinearity="relu")
    model.maxpool = nn.Identity()
    return model


SPECS = {
    "resnet18": dict(build=lambda k: build_model(k), img_size=32, pretrained=False),
    "resnet18_cbam": dict(build=lambda k: build_model(k, cbam=True), img_size=32, pretrained=False),
}
