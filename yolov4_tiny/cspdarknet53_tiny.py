import torch
import torch.nn as nn


class BasicConv(nn.Module):
    """Basic Conv -> BatchNorm -> LeakyReLU block."""

    def __init__(self, in_channels, out_channels, kernel_size, stride=1):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=kernel_size // 2,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.LeakyReLU(0.1)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class ResBlock(nn.Module):
    """CSPDarknet-tiny residual block with AveragePool downsampling (ONNX.js/ORT friendly)."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.out_channels = out_channels
        self.conv1 = BasicConv(in_channels, out_channels, 3)
        self.conv2 = BasicConv(out_channels, out_channels // 2, 3)
        self.conv3 = BasicConv(out_channels // 2, out_channels // 2, 3)
        self.conv4 = BasicConv(out_channels, out_channels, 1)
        self.avgpool = nn.AvgPool2d([2, 2], [2, 2])

    def forward(self, x):
        x = self.conv1(x)
        route = x
        x = self.conv2(x)
        route1 = x
        x = self.conv3(x)
        x = torch.cat([x, route1], dim=1)
        x = self.conv4(x)
        x = torch.cat([route, x], dim=1)
        return self.avgpool(x)


class CSPDarknet_tiny(nn.Module):
    """CSPDarknet53-tiny backbone outputting multi-scale feature maps (26x26, 13x13)."""

    def __init__(self, num_feature=2):
        super().__init__()
        self.num_feature = num_feature
        self.conv1 = BasicConv(3, 32, kernel_size=3, stride=2)
        self.conv2 = BasicConv(32, 64, kernel_size=3, stride=2)
        self.stages = nn.ModuleList([
            ResBlock(64, 64),     # 104x104 -> 52x52x128
            ResBlock(128, 128),   # 52x52   -> 26x26x256
            ResBlock(256, 256),   # 26x26   -> 13x13x512
        ])

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        features = []
        for stage in self.stages:
            x = stage(x)
            features.append(x)
        return features[-self.num_feature:]


def cspdarknet53_tiny(
    pretrained=False,
    weights_path='model_data/CSPdarknet53_tiny_backbone_weights.pth',
):
    model = CSPDarknet_tiny(2)
    if pretrained:
        state_dict = torch.load(weights_path, map_location='cpu')
        model.load_state_dict(state_dict, strict=False)
    return model


if __name__ == '__main__':
    model = CSPDarknet_tiny(2)
    x = torch.randn(1, 3, 416, 416)
    feats = model(x)
    print([f.shape for f in feats])
