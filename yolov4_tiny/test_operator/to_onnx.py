import argparse
import torch

from inf_bbox import YoloBody


def main():
    parser = argparse.ArgumentParser(description='Export test operator YOLOv4-tiny model to ONNX.')
    parser.add_argument('--weights', default='best_epoch_weights2.pth', help='Path to PyTorch weights')
    parser.add_argument('--output', default='yolov4_tiny.onnx', help='Output ONNX path')
    parser.add_argument('--opset', type=int, default=12, help='ONNX opset version')
    args = parser.parse_args()

    anchors_mask = [[3, 4, 5], [1, 2, 3]]
    classes_num = 20
    grid_x = [
        torch.linspace(0, 12, 13).repeat(13, 1).repeat(3, 1, 1).tolist(),
        torch.linspace(0, 25, 26).repeat(26, 1).repeat(3, 1, 1).tolist(),
    ]

    model = YoloBody(anchors_mask, classes_num, grid_x, 2)
    model.load_state_dict(torch.load(args.weights, map_location='cpu'))
    model.eval()

    dummy_input = torch.zeros(1, 3, 416, 416)
    with torch.no_grad():
        torch.onnx.export(model, dummy_input, args.output, opset_version=args.opset)
    print(f'Exported ONNX model to {args.output}')


if __name__ == '__main__':
    main()