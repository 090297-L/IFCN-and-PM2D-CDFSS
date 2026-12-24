import torch
from torch import nn
import torch.nn.functional as F

class SimilarityWeightedFeature(nn.Module):
    def __init__(self, similarity_type="cosine"):
        super().__init__()
        self.similarity_type = similarity_type  # 支持dot/cosine
    def forward(self, image_features, proto_features):
        """
        输入:
            image_features: [B, C, H, W] 图像特征
            proto_features: [B, C, 1, 1] 原型特征
        输出:
            weighted_features: [B, C, H, W] 加权后的特征
        """
        B, C, H, W = image_features.shape
        
        # 特征预处理
        proto = proto_features.view(B, C, 1)          # [B, C, 1]
        image_flat = image_features.view(B, C, H*W)   # [B, C, H*W]
        # 计算相似度
        if self.similarity_type == "dot":
            similarity = torch.bmm(proto.transpose(1, 2), image_flat)  # [B, 1, H*W]
        elif self.similarity_type == "cosine":
            # 归一化处理
            proto_norm = torch.norm(proto, dim=1, keepdim=True) + 1e-6
            image_norm = torch.norm(image_flat, dim=1, keepdim=True) + 1e-6
            similarity = torch.bmm(proto.transpose(1, 2), image_flat) / (proto_norm * image_norm)
        
        # 调整形状并计算权重
        similarity = similarity.view(B, 1, H, W)  # [B, 1, H, W]
        weight = 1 - similarity
        
        # 特征加权（自动广播）
        return image_features * weight
    
class SimilarityComputer(nn.Module):
    def __init__(self, similarity_metric='cosine'):
        super().__init__()
        """
        初始化一个 SimilarityComputer，指定相似度度量方法。
        
        :param similarity_metric: 指定要使用的相似度计算方法 ('cosine', 'dot', 'euclidean')。
        """
        self.similarity_metric = similarity_metric

    def forward(self, x1, x2):
        """
        计算 x1 与 x2 的逐像素相似度，并用其调制 x2。
        
        :param x1: 张量，形状为 [batchsize, c, 1, 1]
        :param x2: 张量，形状为 [batchsize, c, h, w]
        :return: 已调制的 x2，形状为 [batchsize, c, h, w]
        """
        if self.similarity_metric == 'cosine':
            return self._cosine_similarity(x1, x2)
        else:
            raise ValueError(f"Unsupported similarity metric: {self.similarity_metric}")

    def _cosine_similarity(self, x1, x2):
        # 计算模长
        x1_norm = torch.norm(x1, dim=1, keepdim=True)  # [batchsize, 1, 1, 1]
        x2_norm = torch.norm(x2, dim=1, keepdim=True)  # [batchsize, 1, h, w]

        # 计算点积
        dot_product = (x1 * x2).sum(dim=1, keepdim=True)  # [batchsize, 1, h, w]

        # 计算余弦相似度
        cosine_similarity = dot_product / (x1_norm * x2_norm + 1e-8)  # [batchsize, 1, h, w]

        # 用余弦相似度矩阵调制 x2
        result = (1-cosine_similarity) * x1  # [batchsize, c, h, w]
        return result

class FBCI(nn.Module):
    def __init__(self , dim):
        super(FBCI, self).__init__()

        self.dim = dim

        self.k = nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0)
        self.q = nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0)
        self.v = nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0)

        self.similarity = SimilarityWeightedFeature()

        # self.similarity = SimilarityComputer()

    def forward(self, x1, x2, x3):

        batch_size = x1.size(0)

        x_kl = self.similarity(x1, x2)

        k = self.k(x_kl).view(batch_size, self.dim, -1)
        kt = k.permute(0, 2, 1)

        q = self.q(x_kl).view(batch_size, self.dim, -1)

        v = self.v(x3).view(batch_size, self.dim, -1)
        vt = v.permute(0, 2, 1)

        ktq_matmul = torch.matmul(kt, q)
        ktq_matmul = F.softmax(ktq_matmul, dim=-1)

        vtq_matmul = torch.matmul(vt, q)
        vtq_matmul = F.softmax(vtq_matmul, dim=-1)

        # print(k.size(), q.size(), v.size(), ktq_matmul.size())

        out1 = torch.matmul(v, ktq_matmul)
        # # out1 = F.softmax(out1, dim=-1)
        y1 = out1.view(batch_size, self.dim, *x1.size()[2:])
        out2 = torch.matmul(q, ktq_matmul)
        # out2 = F.softmax(out2, dim=-1)
        y2 = out2.view(batch_size, self.dim, *x1.size()[2:])
        out3 = torch.matmul(v, vtq_matmul)
        # out3 = F.softmax(out3, dim=-1)
        y3 = out3.view(batch_size, self.dim, *x1.size()[2:])
        out4 = torch.matmul(q, vtq_matmul)
        # # out4 = F.softmax(out4, dim=-1)
        y4 = out4.view(batch_size, self.dim, *x1.size()[2:])
        out = (y1+y2+y3+y4)/4
        # out = (y2+y3)/2

        out = out + x_kl
        # out = out + x3

        return out, x3