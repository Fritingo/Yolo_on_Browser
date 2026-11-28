import torch


def upsampling(x, scale_factor=2):
    """Vectorized nearest-neighbor 2D upsampling (replaces O(N*C*H) nested loops)."""
    b, c, h, w = x.shape
    return (
        x.view(b, c, h, 1, w, 1)
        .expand(b, c, h, scale_factor, w, scale_factor)
        .reshape(b, c, h * scale_factor, w * scale_factor)
    )


if __name__ == '__main__':
    x = torch.randn(5, 3, 3, 3)
    y = upsampling(x, scale_factor=2)
    print('Input:', x.shape, '-> Output:', y.shape)
