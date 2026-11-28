import torch
import torch.nn as nn

from cspdarknet53_tiny import BasicConv, cspdarknet53_tiny


class SPP(nn.Module):
    """Spatial Pyramid Pooling using AvgPool2d for broad ONNX browser compatibility."""

    def __init__(self, pool_sizes=(5, 9, 13)):
        super().__init__()
        self.avgpool0 = nn.AvgPool2d(pool_sizes[0], 1, pool_sizes[0] // 2)
        self.avgpool1 = nn.AvgPool2d(pool_sizes[1], 1, pool_sizes[1] // 2)
        self.avgpool2 = nn.AvgPool2d(pool_sizes[2], 1, pool_sizes[2] // 2)

    def forward(self, x):
        feature0 = self.avgpool0(x)
        feature1 = self.avgpool1(x)
        feature2 = self.avgpool2(x)
        return torch.cat((feature0, feature1, feature2, x), dim=1)


class upsample(nn.Module):
    """Vectorized 2x nearest-neighbor upsampling (ONNX opset 10 compatible)."""

    def __init__(self):
        super().__init__()

    def forward(self, x):
        b, c, h, w = x.size()
        return (
            x.view(b, c, h, 1, w, 1)
            .expand(b, c, h, 2, w, 2)
            .reshape(b, c, h * 2, w * 2)
        )


class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=8):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc2(self.relu1(self.fc1(self.avg_pool(x))))
        return self.sigmoid(avg_out)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        padding = kernel_size // 2
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        return self.sigmoid(self.conv1(x))


class cbam_block(nn.Module):
    def __init__(self, channel, ratio=8, kernel_size=7):
        super().__init__()
        self.channelattention = ChannelAttention(channel, ratio=ratio)
        self.spatialattention = SpatialAttention(kernel_size=kernel_size)

    def forward(self, x):
        x = x * self.channelattention(x)
        x = x * self.spatialattention(x)
        return x


class downsampling(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.downsampling = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(0.1),
        )

    def forward(self, x):
        return self.downsampling(x)


class yolo_head(nn.Module):
    def __init__(self, filters_list, in_filters):
        super().__init__()
        self.head = nn.Sequential(
            nn.Conv2d(in_filters, filters_list[0], kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(filters_list[0]),
            nn.LeakyReLU(0.1),
            nn.Conv2d(filters_list[0], filters_list[1], kernel_size=1, stride=1, padding=0, bias=False),
        )

    def forward(self, x):
        return self.head(x)


class yolo(nn.Module):
    """YOLOv4-tiny with CBAM attention (standard NCHW input)."""

    def __init__(self, anchors_mask, classes_num, pretrained=False):
        super().__init__()
        self.backbone = cspdarknet53_tiny(pretrained=pretrained)
        self.conv1 = BasicConv(512, 256, 1)
        self.yolo_h1 = yolo_head([512, len(anchors_mask[0]) * (5 + classes_num)], 256)
        self.conv2 = BasicConv(256, 128, 1)
        self.upsample = upsample()
        self.yolo_h2 = yolo_head([256, len(anchors_mask[1]) * (5 + classes_num)], 384)
        self.cbam1 = cbam_block(256)
        self.cbam2 = cbam_block(512)
        self.cbam_up = cbam_block(128)

    def forward(self, x):
        x = self.backbone(x)
        x1 = self.cbam1(x[0])
        x2 = self.cbam2(x[1])

        x2 = self.conv1(x2)
        out1 = self.yolo_h1(x2)

        x_upsample = self.conv2(x2)
        x_upsample = self.upsample(x_upsample)
        x_upsample = self.cbam_up(x_upsample)
        x1 = torch.cat([x1, x_upsample], dim=1)
        out2 = self.yolo_h2(x1)

        return out1, out2


if __name__ == '__main__':
    dummy = torch.randn(1, 3, 416, 416)
    anchors_mask = [[3, 4, 5], [1, 2, 3]]
    model = yolo(anchors_mask, classes_num=19, pretrained=False)
    o1, o2 = model(dummy)
    print(o1.shape, o2.shape)
