"""Small network that looks at the picture cell by cell.

Averaging over the whole picture, the usual way to classify, washes out a
hedgehog that fills 2 % of it. Here every cell of a 40 x 24 grid gets its own
hedgehog score and the picture gets a soft maximum of them.
"""
import torch
import torch.nn.functional as F
from torch import nn

ARCH = "efficientnet_lite0"     # made for int8: no swish, no squeeze-and-excite
SHARP = 4.0


class GridNet(nn.Module):
    def __init__(self, pretrained=True, width=96):
        super().__init__()
        import timm
        self.body = timm.create_model(ARCH, pretrained=pretrained, features_only=True, out_indices=(3, 4))
        c16, c32 = self.body.feature_info.channels()
        self.a, self.b = nn.Conv2d(c16, width, 1), nn.Conv2d(c32, width, 1)
        self.mix = nn.Sequential(nn.BatchNorm2d(width), nn.ReLU6(),
                                 nn.Conv2d(width, width, 3, padding=1, groups=width, bias=False),
                                 nn.BatchNorm2d(width), nn.ReLU6())
        self.drop, self.out = nn.Dropout2d(0.1), nn.Conv2d(width, 1, 1)
        nn.init.normal_(self.out.weight, std=0.01)
        nn.init.constant_(self.out.bias, -4.0)

    def cells(self, x):
        f16, f32 = self.body(x)
        f = self.a(f16) + F.interpolate(self.b(f32), scale_factor=2, mode="nearest")
        return self.out(self.drop(self.mix(f)))

    def forward(self, x):
        return pool(self.cells(x))


def pool(cells):
    """Soft maximum over the grid: close to the largest cell, but smooth."""
    c = cells.flatten(1)
    return torch.logsumexp(SHARP * c, dim=1, keepdim=True) / SHARP
