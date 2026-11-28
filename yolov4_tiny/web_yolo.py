import torch
import torch.nn as nn

from cspdarknet53_tiny import BasicConv, cspdarknet53_tiny
from yolov4_tiny import SPP, cbam_block, downsampling, upsample, yolo_head


class yolo(nn.Module):
    """
    Web-exportable YOLOv4-tiny + SPP + PANet + CBAM model.
    Accepts flat canvas RGBA float32 input [416 * 416 * 4] in [0, 255] and
    normalizes inside the graph. Preserves exact state_dict keys for animal.pth.
    """

    def __init__(self, anchors_mask, classes_num):
        super().__init__()
        self.backbone = cspdarknet53_tiny(pretrained=False)
        self.spp = SPP()
        self.conv1 = BasicConv(2048, 256, 1)
        self.yolo_h1 = yolo_head([512, len(anchors_mask[0]) * (5 + classes_num)], 256)
        self.conv2 = BasicConv(256, 128, 1)
        self.upsample = upsample()
        self.downsample = downsampling(384, 256)
        self.conv_down = BasicConv(512, 256, 1)
        self.yolo_h2 = yolo_head([256, len(anchors_mask[1]) * (5 + classes_num)], 384)

        self.cbam1 = cbam_block(256)
        self.cbam2 = cbam_block(512)
        self.cbam_up = cbam_block(128)

    def forward(self, x):
        # Web RGBA canvas preprocessing: [692224] -> [1, 3, 416, 416] in [0, 1]
        x = x.reshape(416, 416, 4)
        x = x[:, :, :3]
        x = x.permute(2, 0, 1)
        x = x.reshape(-1, 3, 416, 416)
        x = x / 255.0

        feats = self.backbone(x)
        x1 = self.cbam1(feats[0])
        x2 = self.conv1(self.spp(feats[1]))

        x_upsample = self.cbam_up(self.upsample(self.conv2(x2)))
        x1 = torch.cat([x1, x_upsample], dim=1)
        out2 = self.yolo_h2(x1)

        x1_down = self.downsample(x1)
        down = self.conv_down(torch.cat([x2, x1_down], dim=1))
        out1 = self.yolo_h1(down)

        return out1, out2


if __name__ == '__main__':
    dummy = torch.randn(4 * 416 * 416)
    model = yolo(anchors_mask=[[3, 4, 5], [1, 2, 3]], classes_num=19)
    o1, o2 = model(dummy)
    print(o1.shape, o2.shape)
