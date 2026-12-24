import torch
from torch import nn
import torch.nn.functional as F

class FPS(nn.Module):
    def __init__(self, dim=256):
        super(FPS, self).__init__()

        self.gap = nn.AdaptiveAvgPool2d(1)

        self.con1x1_down1 = nn.Conv2d(dim * 2, dim, kernel_size=1)
        self.con1x1_down2 = nn.Conv2d(dim * 3, dim, kernel_size=1)

    def forward(self, support, query):

        s_pro = self.gap(support)
        q_pro = self.gap(query)
        sq_pro = s_pro + q_pro

        sim = F.cosine_similarity(query, s_pro, dim=1) * 10

        s_sim = torch.concat([support, sim], dim=1)
        s_sim = self.con1x1_down1(s_sim)
        s_sim_pro = self.gap(s_sim)
        s_sim_expand = s_sim_pro.expand_as(s_sim)

        q_sim = query * sim

        sq_expand = sq_pro.expand_as(q_sim)

        sq_sum = torch.concat([q_sim, sq_expand], dim=1)
        sq_sum = self.con1x1_down1(sq_sum)

        out = query + self.con1x1_down2(torch.concat([q_sim, sq_sum, s_sim_expand], dim=1))

        return out
