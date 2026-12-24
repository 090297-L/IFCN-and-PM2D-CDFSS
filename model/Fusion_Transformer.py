import torch
import torch.nn as nn
import torch.nn.functional as F

class MHFA(nn.Module):
    def __init__(self, in_channels, inter_channels):
        super(MHFA, self).__init__()

        self.in_channels = in_channels
        self.inter_channels = inter_channels
        self.conv1024_256 = nn.Conv2d(in_channels=in_channels*4, out_channels=inter_channels,
                           kernel_size=1, stride=1, padding=0)

        self.conv512_256 = nn.Conv2d(in_channels=in_channels*2, out_channels=inter_channels,
                                     kernel_size=1, stride=1, padding=0)

        self.g = nn.Conv2d(in_channels=in_channels, out_channels=inter_channels,
                           kernel_size=1, stride=1, padding=0)
        self.W = nn.Conv2d(in_channels=inter_channels, out_channels=in_channels,
                           kernel_size=1, stride=1, padding=0)
        nn.init.constant_(self.W.weight, 0)
        nn.init.constant_(self.W.bias, 0)

        self.theta = nn.Conv2d(in_channels=self.in_channels, out_channels=self.inter_channels,
                             kernel_size=1, stride=1, padding=0)
        self.phi = nn.Conv2d(in_channels=self.in_channels, out_channels=self.inter_channels,
                           kernel_size=1, stride=1, padding=0)

    def forward(self, x0, x1, x2):
        batch_size = x0.size(0)

        x1 = self.conv512_256(x1)
        x2 = self.conv1024_256(x2)

        g_x = self.g(x0).view(batch_size, self.inter_channels, -1)
        g_x = g_x.permute(0, 2, 1)

        theta_x = self.theta(x0).view(batch_size, self.inter_channels, -1)
        theta_x = theta_x.permute(0, 2, 1)

        phi_x = self.phi(x0).view(batch_size, self.inter_channels, -1)

        f = torch.matmul(theta_x, phi_x)

        f_div_C = F.softmax(f, dim=-1)
        f_add = torch.matmul(f_div_C, g_x)

        phi_x1 = self.phi(x1).view(batch_size, self.inter_channels, -1)
        phi_x2 = self.phi(x2).view(batch_size, self.inter_channels, -1)
        phi_x_all = torch.cat([phi_x1, phi_x2], dim=2)

        g_x1 = self.g(x1).view(batch_size, self.inter_channels, -1)
        g_x2 = self.g(x2).view(batch_size, self.inter_channels, -1)
        g_x_all = torch.cat([g_x1, g_x2], dim=2)
        g_x_all = g_x_all.permute(0, 2, 1)

        f_all = torch.matmul(theta_x, phi_x_all)

        #f_all_div_C = F.softmax(f_all)
        f_add_all = torch.matmul(f_all, g_x_all)

        #phi_f = f_add_all.permute(0, 2, 1)

        #f_mat = torch.matmul(f_add, phi_f)
        #_mat_div_C = F.softmax(f_mat)

        #f_add_ref = torch.matmul(f_mat_div_C, f_add)
        #f_add_all_ref = torch.matmul(f_mat_div_C, f_add_all)

        out = f_add + f_add_all
        out = out.permute(0, 2, 1).contiguous()
        out = out.view(batch_size, self.inter_channels, *x0.size()[2:])
        W_y = self.W(out)
        out = W_y + x0

        return out











