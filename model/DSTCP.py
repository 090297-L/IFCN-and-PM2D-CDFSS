import torch
import torch.nn as nn
import torch.nn.functional as F

# 缺陷敏感张量协同投影

class DSTCP(nn.Module):
    def __init__(self, in_channels, proj_channels=64, lambda1=0.1, lambda2=0.5, lambda3=0.01):
        """
        :param in_channels: 输入特征通道数 C
        :param proj_channels: 投影通道数 k
        :param lambda1-3: 正则化系数
        """
        super(DSTCP, self).__init__()
        self.C = in_channels
        self.k = proj_channels
        self.lambda1 = lambda1
        self.lambda2 = lambda2
        self.lambda3 = lambda3

        # 投影卷积核 (1x1卷积实现通道投影)
        self.P_X = nn.Conv2d(self.C, self.k, kernel_size=1, bias=False)
        self.P_Y = nn.Conv2d(self.C, self.k, kernel_size=1, bias=False)

        # 动态稀疏修正生成器 (处理空间局部信息)
        self.sparse_gen = nn.Sequential(
            nn.Conv2d(self.C + 1, 1024, kernel_size=3, padding=1),  # 输入特征+缺陷掩码
            nn.ReLU(),
            nn.Conv2d(1024, self.C, kernel_size=3, padding=1),
            nn.Tanh()
        )

    def forward(self, X, Y, M_X, M_Y):
        """
        :param X, Y: 输入特征 [B, C, H, W]
        :param M_X, M_Y: 缺陷掩码 [B, 1, H, W] (0/1)
        :return: 融合特征 Z [B, k, H, W], 总损失 loss
        """
        B, _, H, W = X.shape

        # --- 步骤1: 动态生成空间稀疏修正项 ---
        # 将掩码作为附加通道输入
        S_X_input = torch.cat([X, M_X], dim=1)  # [B, C+1, H, W]
        S_Y_input = torch.cat([Y, M_Y], dim=1)

        S_X = self.sparse_gen(S_X_input) * M_X  # 掩码约束修正区域 [B, C, H, W]
        S_Y = self.sparse_gen(S_Y_input) * M_Y

        # --- 步骤2: 特征修正与投影 ---
        X_corr = X - S_X
        Y_corr = Y - S_Y

        proj_X = self.P_X(X_corr)  # [B, k, H, W]
        proj_Y = self.P_Y(Y_corr)

        # --- 步骤3: 损失计算 (保持空间维度) ---
        # 互补性约束 (逐像素L2)
        comp_loss = torch.mean((proj_X - proj_Y) ** 2)  # 自动广播到所有位置

        # 稀疏性约束 (仅缺陷区域L1)
        sparse_loss = self.lambda1 * (
                torch.mean(torch.abs(S_X * M_X)) +
                torch.mean(torch.abs(S_Y * M_Y))
        )

        # 双向投影一致性 (使用转置卷积重建)
        recon_X = F.conv_transpose2d(proj_X, self.P_X.weight, stride=1)  # [B, C, H, W]
        recon_Y = F.conv_transpose2d(proj_Y, self.P_Y.weight, stride=1)
        recon_loss = self.lambda2 * (
                torch.mean((recon_X - Y) ** 2) +
                torch.mean((recon_Y - X) ** 2)
        )

        # 低秩约束 (对投影权重进行核范数约束)
        U_X, s_X, _ = torch.svd(self.P_X.weight.view(self.k, -1))  # 展开为[k, C*1*1]
        nuclear_X = torch.sum(s_X)
        U_Y, s_Y, _ = torch.svd(self.P_Y.weight.view(self.k, -1))
        nuclear_Y = torch.sum(s_Y)
        nuclear_loss = self.lambda3 * (nuclear_X + nuclear_Y)

        # 总损失
        total_loss = comp_loss +0.2*sparse_loss + 0.5*recon_loss + 0.2*nuclear_loss
        # total_loss = comp_loss + sparse_loss + recon_loss + nuclear_loss
        # total_loss = comp_loss + sparse_loss + recon_loss

        # --- 步骤4: 特征融合 ---
        # Z = 0.5 * (X + Y)

        return total_loss
