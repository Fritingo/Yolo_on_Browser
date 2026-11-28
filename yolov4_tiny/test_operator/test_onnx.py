import argparse
import os
import numpy as np
import onnxruntime
import torch
from PIL import Image

from inf_bbox import YoloBody
from utils.utils import cvtColor, preprocess_input, resize_image


def to_numpy(tensor):
    return tensor.detach().cpu().numpy() if tensor.requires_grad else tensor.cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description='Verify ONNX Runtime output parity against PyTorch.')
    parser.add_argument('--onnx', default='../../yolov4_tiny.onnx', help='Path to ONNX model')
    parser.add_argument('--weights', default='best_epoch_weights2.pth', help='Path to PyTorch weights')
    parser.add_argument('--image', default='../../img/000122.jpg', help='Test image path')
    args = parser.parse_args()

    if not os.path.exists(args.image):
        raise FileNotFoundError(f'Test image not found: {args.image}')

    ort_session = onnxruntime.InferenceSession(args.onnx, providers=['CPUExecutionProvider'])

    image = cvtColor(Image.open(args.image))
    image_data = resize_image(image, (416, 416), False)
    image_data = np.expand_dims(
        np.transpose(preprocess_input(np.array(image_data, dtype='float32')), (2, 0, 1)),
        0,
    )
    images = torch.from_numpy(image_data)

    ort_inputs = {ort_session.get_inputs()[0].name: to_numpy(images)}
    ort_outs = ort_session.run(None, ort_inputs)

    grid_x = [
        torch.linspace(0, 12, 13).repeat(13, 1).repeat(3, 1, 1).tolist(),
        torch.linspace(0, 25, 26).repeat(26, 1).repeat(3, 1, 1).tolist(),
    ]
    pytorch_model = YoloBody([[3, 4, 5], [1, 2, 3]], 20, grid_x, 2)
    pytorch_model.load_state_dict(torch.load(args.weights, map_location='cpu'))
    pytorch_model.eval()

    with torch.no_grad():
        torch_out = pytorch_model(images)

    np.testing.assert_allclose(to_numpy(torch_out), ort_outs[0], rtol=1e-03, atol=1e-05)
    print('Exported model has been tested with ONNXRuntime, and the result looks good!')


if __name__ == '__main__':
    main()
