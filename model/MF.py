import torch
from torch import nn
from torch.nn import functional as F
from .ScConv import ScConv

class _ConvBNReLU(nn.Module):
    """Conv-BN-ReLU"""

    def __init__(self, in_channels, out_channels, kernel_size=1, stride=1, padding=0, **kwargs):
        super(_ConvBNReLU, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(True)
        )

    def forward(self, x):
        return self.conv(x)


class _DWConv(nn.Module):
    def __init__(self, dw_channels, out_channels, kernel=1, stride=1,padding=0, **kwargs):
        super(_DWConv, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(dw_channels, out_channels, kernel, stride, padding, groups=dw_channels, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(True)
        )

    def forward(self, x):
        return self.conv(x)

class _GroupConv(nn.Module):
    def __init__(self, dw_channels, out_channels,kernel = 1, stride=1, padding=0, groupss=8, **kwargs):
        super(_GroupConv, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(dw_channels, out_channels, kernel, stride, padding, groups=groupss),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(True)
        )

    def forward(self, x):
        return self.conv(x)

class MF1(nn.Module):
    def __init__(self, in_channels, mid_channels, out_channels):
        super(MF1, self).__init__()

        self.conv1 = _ConvBNReLU(in_channels, out_channels)

        self.scconv1 = ScConv(in_channels)
        self.conv2 = _ConvBNReLU(in_channels, out_channels)

        self.dwconv1 = _DWConv(in_channels, out_channels)
        self.scconv2 = ScConv(out_channels)

        self.gconv = _GroupConv(out_channels, out_channels)
        self.conv3 = _ConvBNReLU(in_channels, out_channels)

        self.dwconv2 = _DWConv(out_channels, out_channels)

    def forward(self, x):

        x_conv1 = self.conv1(x)

        x_scconv1 = self.scconv1(x)
        x_conv2 = self.conv2(x_scconv1)

        x_dwconv1 = self.dwconv1(x)
        x_scconv2 = self.scconv2(x_dwconv1)

        x_matmul1 = x_conv1 * x_conv2
        x_matmul1 = F.softmax(x_matmul1, dim=-1)
        x_matmul2 = x_matmul1 * x_scconv2
        x_matmul2 = F.softmax(x_matmul2, dim=-1)

        x_gconv = self.gconv(x_matmul1)
        x_conv3 = self.conv3(x_gconv)

        x_dwconv2 = self.dwconv2(x_matmul2)

        out = (x_conv3 + x_dwconv2)/2

        out = out + x

        return out


class MF2(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(MF2, self).__init__()

        self.conv1 = _ConvBNReLU(in_channels, out_channels)
        self.gconv1 = _GroupConv(in_channels, out_channels)

        self.scconv1 = ScConv(in_channels)
        self.conv2 = _ConvBNReLU(in_channels, out_channels)

        self.dwconv1 = _DWConv(in_channels, out_channels)

        self.conv3 = _ConvBNReLU(in_channels, in_channels*2)
        self.conv4 = _ConvBNReLU(in_channels*2, out_channels)
        self.scconv2 = ScConv(out_channels)

        self.dwconv2 = _DWConv(in_channels, out_channels)

        self.scconv3 = ScConv(out_channels)

    def forward(self, x):

        x1 = self.conv1(x)
        x1 = self.gconv1(x1)

        x2 = self.scconv1(x)
        x2 = self.conv2(x2)

        x3 = self.dwconv1(x)

        x_matmul = x2 * x3
        x_matmul = F.softmax(x_matmul, dim=-1)

        x_add = x_matmul + x1

        x_add = self.dwconv2(x_add)
        x_add = self.scconv3(x_add)

        x4 = self.conv3(x)
        x4 = self.conv4(x4)
        x4 = self.scconv2(x4)

        out = (x_add + x4)/2

        return out

