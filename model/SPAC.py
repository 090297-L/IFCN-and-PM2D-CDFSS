from model.DSTCP import DSTCP

import torch
import torch.nn as nn
import torch.nn.functional as F

class SPAC(nn.Module):
    def __init__(self, in_channel, out_channel):
        super(SPAC, self).__init__()

        self.in_channel = in_channel
        self.out_channel = out_channel

        self.dstcp = DSTCP(in_channels=self.in_channel, proj_channels=self.out_channel)

        self.conv1x1 = nn.Conv2d(in_channel * 2, in_channel, kernel_size=1)

    def forward(self, x1, x2, mask):

        # print(x1.size(), mask.size())

        x1_mask = x1 + mask

        x_1_2 = torch.cat([x1_mask, x2], dim=1)

        x_1_2_down = self.conv1x1(x_1_2)

        out, loss = self.dstcp(x1_mask, x_1_2_down, mask, mask)

        out = out + mask + x_1_2_down

        return out, loss






