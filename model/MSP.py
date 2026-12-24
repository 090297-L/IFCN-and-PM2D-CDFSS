import torch
from torch import nn
import torch.nn.functional as F

class MSP(nn.Module):
    def __init__(self, dim=256):
        super(MSP, self).__init__()

        self.gap = nn.AdaptiveAvgPool2d(1)

        self.con1x1_down1 = nn.Conv2d(dim * 2, dim, kernel_size=1)

        self.con1x1_down2 = nn.Conv2d(dim * 3, dim, kernel_size=1)

    def forward(self, support, query):

        size = query.size()
        h, w = size[2], size[3]

        support_half = F.interpolate(support, size=(int(h/2), int(w/2)), mode='bilinear',
                             align_corners=True)

        query_pro = self.gap(query)

        query_half = F.interpolate(query, size=(int(h/2), int(w/2)), mode='bilinear',
                             align_corners=True)

        query_half_half = F.interpolate(query, size=(int(h/4), int(w/4)), mode='bilinear',
                             align_corners=True)
        query_half_half_pro = self.gap(query_half_half)

        sq_mid = torch.concat([support_half, query_half], dim=1)
        sq_mid = self.con1x1_down1(sq_mid)

        sq_mid_pro = self.gap(sq_mid)

        pro_base = sq_mid_pro + query_pro

        pro_down = sq_mid_pro + query_half_half_pro

        F_base = query * pro_base

        F_down = query_half_half * pro_down

        F_down = F.interpolate(F_down, size=(h, w), mode='bilinear',
                             align_corners=True)

        sq_mid = F.interpolate(sq_mid, size=(h, w), mode='bilinear',
                             align_corners=True)

        out = query + self.con1x1_down2(torch.concat([F_base, F_down, sq_mid], dim=1))

        return out