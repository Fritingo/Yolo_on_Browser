import argparse
import torch

from web_yolo import yolo


def export_onnx(weights_path, output_path, classes_num=19, opset_version=12):
    anchors_mask = [[3, 4, 5], [1, 2, 3]]
    model = yolo(anchors_mask, classes_num)
    state_dict = torch.load(weights_path, map_location='cpu')
    model.load_state_dict(state_dict)
    model.eval()

    dummy_input = torch.zeros(416 * 416 * 4, dtype=torch.float32)
    with torch.no_grad():
        torch.onnx.export(
            model,
            dummy_input,
            output_path,
            opset_version=opset_version,
            do_constant_folding=True,
            input_names=['rgba_input'],
            output_names=['head_13x13', 'head_26x26'],
        )
    print(f'Exported ONNX model to {output_path} (opset {opset_version})')


def main():
    parser = argparse.ArgumentParser(description='Export YOLOv4-tiny PyTorch weights to browser ONNX.')
    parser.add_argument('--weights', default='animal.pth', help='Path to PyTorch .pth weights')
    parser.add_argument('--output', default='../yolov4_tiny.onnx', help='Output .onnx file path')
    parser.add_argument('--classes', type=int, default=19, help='Number of object classes')
    parser.add_argument('--opset', type=int, default=12, help='ONNX opset version')
    args = parser.parse_args()
    export_onnx(args.weights, args.output, args.classes, args.opset)


if __name__ == '__main__':
    main()
