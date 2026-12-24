import torch
from torch import nn
import torch.nn.functional as F

from model.ASPP import ASPP
from model.backbone_utils import Backbone
from model.loss import WeightedDiceLoss


def conv_relu(in_channels, out_channels, kernel_size=1, padding=0, dropout=0.0):
    layers = [
        nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=padding, bias=False),
        nn.ReLU(inplace=True),
    ]
    if dropout > 0:
        layers.append(nn.Dropout2d(p=dropout))
    return nn.Sequential(*layers)


def weighted_gap(feat, mask, eps=5e-4):
    mask = F.interpolate(mask.float(), size=feat.shape[-2:], mode="bilinear", align_corners=True)
    feat = feat * mask
    feat_h, feat_w = feat.shape[-2:]
    area = F.avg_pool2d(mask, feat.shape[-2:]) * feat_h * feat_w + eps
    return F.avg_pool2d(feat, feat.shape[-2:]) * feat_h * feat_w / area


def masked_average(feat, weight, eps=1e-5):
    weight = F.interpolate(weight.float(), size=feat.shape[-2:], mode="bilinear", align_corners=True)
    area = weight.sum(dim=(2, 3), keepdim=True).clamp_min(eps)
    return (feat * weight).sum(dim=(2, 3), keepdim=True) / area


class FocalPrototypeSignificance(nn.Module):
    def __init__(self, dim=256, sim_scale=10.0):
        super(FocalPrototypeSignificance, self).__init__()
        self.sim_scale = sim_scale
        self.support_proj = conv_relu(dim * 2, dim)
        self.query_proj = conv_relu(dim * 2, dim)
        self.out_proj = conv_relu(dim * 3, dim)

    def forward(self, support, query, support_mask):
        s_proto = weighted_gap(support, support_mask)
        q_proto = F.adaptive_avg_pool2d(query, 1)
        joint_proto = s_proto + q_proto

        sim = F.cosine_similarity(query, s_proto.expand_as(query), dim=1, eps=1e-7)
        sim = sim.unsqueeze(1) * self.sim_scale

        support_sim = self.support_proj(torch.cat([support, sim.expand_as(support)], dim=1))
        support_sim = F.adaptive_avg_pool2d(support_sim, 1).expand_as(query)

        query_sim = query * sim
        query_joint = self.query_proj(torch.cat([query_sim, joint_proto.expand_as(query)], dim=1))

        return query + self.out_proj(torch.cat([query_sim, query_joint, support_sim], dim=1))


class MultiLevelSynergizePerception(nn.Module):
    def __init__(self, dim=256):
        super(MultiLevelSynergizePerception, self).__init__()
        self.mid_proj = conv_relu(dim * 2, dim)
        self.out_proj = conv_relu(dim * 3, dim)

    def forward(self, support, query):
        h, w = query.shape[-2:]
        half_size = (max(1, h // 2), max(1, w // 2))
        quarter_size = (max(1, h // 4), max(1, w // 4))

        support_half = F.interpolate(support, size=half_size, mode="bilinear", align_corners=True)
        query_half = F.interpolate(query, size=half_size, mode="bilinear", align_corners=True)
        query_quarter = F.interpolate(query, size=quarter_size, mode="bilinear", align_corners=True)

        query_proto = F.adaptive_avg_pool2d(query, 1)
        query_quarter_proto = F.adaptive_avg_pool2d(query_quarter, 1)
        mid = self.mid_proj(torch.cat([support_half, query_half], dim=1))
        mid_proto = F.adaptive_avg_pool2d(mid, 1)

        base_weight = mid_proto + query_proto
        down_weight = mid_proto + query_quarter_proto
        base_feat = query * base_weight
        down_feat = query_quarter * down_weight

        down_feat = F.interpolate(down_feat, size=(h, w), mode="bilinear", align_corners=True)
        mid = F.interpolate(mid, size=(h, w), mode="bilinear", align_corners=True)
        return query + self.out_proj(torch.cat([base_feat, down_feat, mid], dim=1))


class DistributionalDisparityLoss(nn.Module):
    def __init__(self, margin=1.0, num_samples=32, sample_std=0.05):
        super(DistributionalDisparityLoss, self).__init__()
        self.margin = margin
        self.num_samples = num_samples
        self.sample_std = sample_std

    def monte_carlo_sample(self, proto):
        # proto: [B, C]. Samples form an empirical distribution [B, N, C].
        if self.num_samples <= 1:
            return proto.unsqueeze(1)
        b, c = proto.shape
        channel_std = proto.detach().std(dim=1, keepdim=True).clamp_min(1e-3)
        noise = torch.randn(b, self.num_samples, c, device=proto.device, dtype=proto.dtype)
        return proto.unsqueeze(1) + noise * channel_std.unsqueeze(1) * self.sample_std

    @staticmethod
    def wasserstein_1d(samples_a, samples_b):
        samples_a = torch.sort(samples_a, dim=1).values
        samples_b = torch.sort(samples_b, dim=1).values
        return torch.abs(samples_a - samples_b).mean(dim=(1, 2))

    def forward(self, feat, logits, support_feat, support_mask):
        prob = F.softmax(logits, dim=1)
        prob = F.interpolate(prob, size=feat.shape[-2:], mode="bilinear", align_corners=True)
        fg_proto = masked_average(feat, prob[:, 1:2]).flatten(1)
        bg_proto = masked_average(feat, prob[:, 0:1]).flatten(1)
        supp_proto = weighted_gap(support_feat, support_mask).flatten(1)

        fg_dist = self.wasserstein_1d(
            self.monte_carlo_sample(fg_proto),
            self.monte_carlo_sample(supp_proto),
        )
        bg_dist = self.wasserstein_1d(
            self.monte_carlo_sample(bg_proto),
            self.monte_carlo_sample(supp_proto),
        )
        return fg_dist.mean() + F.relu(self.margin - bg_dist).mean()


class PrototypeGuidedSynergizePerceptionNetworkV3(nn.Module):
    def __init__(
        self,
        layers=50,
        classes=2,
        criterion=nn.CrossEntropyLoss(ignore_index=255),
        pretrained=True,
        shot=1,
        ppm_scales=None,
        vgg=False,
        FPN=True,
        reduce_dim=256,
        feature_size=(64, 64),
        msp_layers=1,
        prototype_weight=0.5,
        dd_weight=0.5,
        dd_margin=1.0,
        dd_samples=128,
        dd_sample_std=0.05,
    ):
        super(PrototypeGuidedSynergizePerceptionNetworkV3, self).__init__()
        assert layers in [50, 101]
        assert classes > 1
        self.layers = layers
        self.classes = classes
        self.criterion = criterion
        self.criterion_dice = WeightedDiceLoss()
        self.shot = shot
        self.vgg = vgg
        self.feature_size = feature_size
        self.prototype_weight = prototype_weight
        self.dd_weight = dd_weight

        self.backbone = Backbone(
            "resnet{}".format(layers),
            train_backbone=False,
            return_interm_layers=True,
            dilation=[False, True, True],
        )

        fea_dim = 1024 + 512
        self.down_query = conv_relu(fea_dim, reduce_dim, dropout=0.5)
        self.down_supp = conv_relu(fea_dim, reduce_dim, dropout=0.5)
        self.down_normal = conv_relu(fea_dim, reduce_dim, dropout=0.5)

        self.query_seed = conv_relu(reduce_dim * 2 + 1, reduce_dim)
        self.defect_seed = conv_relu(reduce_dim * 2 + 1, reduce_dim)
        self.supp_seed = conv_relu(reduce_dim * 2 + 1, reduce_dim)

        self.fps_query = FocalPrototypeSignificance(reduce_dim)
        self.fps_defect = FocalPrototypeSignificance(reduce_dim)
        self.fps_fuse = conv_relu(reduce_dim * 2, reduce_dim)

        self.msp_blocks = nn.ModuleList(
            [MultiLevelSynergizePerception(reduce_dim) for _ in range(msp_layers)]
        )

        self.aspp = ASPP(reduce_dim)
        self.aspp_reduce = conv_relu(reduce_dim * 5, reduce_dim)
        self.residual_refine = nn.Sequential(
            conv_relu(reduce_dim, reduce_dim, kernel_size=3, padding=1),
            conv_relu(reduce_dim, reduce_dim, kernel_size=3, padding=1),
        )
        self.cls = nn.Sequential(
            nn.Conv2d(reduce_dim, reduce_dim, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=0.1),
            nn.Conv2d(reduce_dim, classes, kernel_size=1),
        )
        self.dd_loss = DistributionalDisparityLoss(dd_margin, dd_samples, dd_sample_std)

    def get_optim(self, model, LR=0.005):
        params = [
            {"params": model.down_query.parameters()},
            {"params": model.down_supp.parameters()},
            {"params": model.down_normal.parameters()},
            {"params": model.query_seed.parameters()},
            {"params": model.defect_seed.parameters()},
            {"params": model.supp_seed.parameters()},
            {"params": model.fps_query.parameters()},
            {"params": model.fps_defect.parameters()},
            {"params": model.fps_fuse.parameters()},
            {"params": model.msp_blocks.parameters()},
            {"params": model.aspp.parameters()},
            {"params": model.aspp_reduce.parameters()},
            {"params": model.residual_refine.parameters()},
            {"params": model.cls.parameters()},
        ]
        return torch.optim.SGD(params, lr=LR, momentum=0.9, weight_decay=0.0001)

    def freeze_modules(self, model):
        for param in model.backbone.parameters():
            param.requires_grad = False

    def encode_mid(self, feats, reducer):
        feat = torch.cat([feats["1"], feats["2"]], dim=1)
        feat = reducer(feat)
        feat = F.interpolate(feat, size=self.feature_size, mode="bilinear", align_corners=True)
        return feat

    def encode_normal(self, nom):
        if nom.dim() == 5:
            b, n, c, h, w = nom.shape
            nom = nom.view(b * n, c, h, w)
            nom_feats = self.backbone(nom)
            nom_mid = self.encode_mid(nom_feats, self.down_normal)
            return nom_mid.view(b, n, nom_mid.shape[1], *nom_mid.shape[-2:]).mean(1)
        nom_feats = self.backbone(nom)
        return self.encode_mid(nom_feats, self.down_normal)

    def generate_prior(self, query_high, supp_high_list, mask_list, out_size):
        b, c, h, w = query_high.shape
        q = query_high.flatten(2)
        q_norm = torch.norm(q, 2, dim=1, keepdim=True)
        prior_list = []
        for supp_high, mask in zip(supp_high_list, mask_list):
            mask = F.interpolate(mask.float(), size=supp_high.shape[-2:], mode="bilinear", align_corners=True)
            supp_high = supp_high * mask
            s = supp_high.flatten(2).transpose(1, 2)
            s_norm = torch.norm(s, 2, dim=2, keepdim=True)
            sim = torch.bmm(s, q) / (torch.bmm(s_norm, q_norm) + 1e-7)
            sim = sim.max(1)[0].view(b, 1, h, w)
            sim_min = sim.flatten(1).min(1)[0].view(b, 1, 1, 1)
            sim_max = sim.flatten(1).max(1)[0].view(b, 1, 1, 1)
            sim = (sim - sim_min) / (sim_max - sim_min + 1e-7)
            prior_list.append(F.interpolate(sim, size=out_size, mode="bilinear", align_corners=True))
        return torch.cat(prior_list, dim=1).mean(1, keepdim=True)

    def build_support(self, s_x, s_y, h, w):
        if s_x.dim() == 4:
            s_x = s_x.unsqueeze(1)
        if s_y.dim() == 3:
            s_y = s_y.unsqueeze(1)

        b = s_x.shape[0]
        supp_feats = self.backbone(s_x.view(-1, 3, h, w))
        supp_mid = self.encode_mid(supp_feats, self.down_supp)
        supp_mid = supp_mid.view(b, self.shot, supp_mid.shape[1], *supp_mid.shape[-2:])

        supp_high = F.interpolate(
            supp_feats["3"], size=self.feature_size, mode="bilinear", align_corners=True
        )
        supp_high = supp_high.view(b, self.shot, supp_high.shape[1], *supp_high.shape[-2:])

        mask_list, supp_feat_list, supp_proto_list, supp_high_list = [], [], [], []
        for i in range(self.shot):
            mask = (s_y[:, i] == 1).float().unsqueeze(1)
            mask = F.interpolate(mask, size=self.feature_size, mode="bilinear", align_corners=True)
            feat_i = supp_mid[:, i] * mask
            mask_list.append(mask)
            supp_feat_list.append(feat_i.unsqueeze(-1))
            supp_proto_list.append(weighted_gap(supp_mid[:, i], mask))
            supp_high_list.append(supp_high[:, i])

        support_mask = torch.cat(mask_list, dim=1).mean(1, keepdim=True)
        support_feat = torch.cat(supp_feat_list, dim=-1).mean(-1)
        support_proto = torch.cat(supp_proto_list, dim=2).mean(2, keepdim=True)
        return support_feat, support_mask, support_proto, supp_high_list, mask_list

    def prototype_loss(self, feat, logits, y):
        prob = F.softmax(logits, dim=1)
        prob = F.interpolate(prob, size=feat.shape[-2:], mode="bilinear", align_corners=True)
        gt = (y == 1).float().unsqueeze(1)
        gt = F.interpolate(gt, size=feat.shape[-2:], mode="nearest")

        pred_fg = masked_average(feat, prob[:, 1:2])
        pred_bg = masked_average(feat, prob[:, 0:1])
        gt_fg = masked_average(feat, gt)
        gt_bg = masked_average(feat, 1.0 - gt)
        return F.mse_loss(pred_fg, gt_fg) + F.mse_loss(pred_bg, gt_bg)

    def forward(self, x, s_x, nom, s_y, y=None):
        b, _, h, w = x.shape

        query_feats = self.backbone(x)
        normal_mid = self.encode_normal(nom)
        support_feat, support_mask, support_proto, supp_high_list, mask_list = self.build_support(s_x, s_y, h, w)

        query_mid = self.encode_mid(query_feats, self.down_query)
        query_high = query_feats["3"]
        defect_mid = query_mid - normal_mid

        prior = self.generate_prior(query_high, supp_high_list, mask_list, self.feature_size)
        support_proto = support_proto.expand_as(query_mid)

        query_seed = self.query_seed(torch.cat([query_mid, support_proto, prior], dim=1))
        defect_seed = self.defect_seed(torch.cat([defect_mid, support_proto, prior], dim=1))
        support_seed = self.supp_seed(torch.cat([support_feat, support_proto, support_mask], dim=1))

        fps_query = self.fps_query(support_seed, query_seed, support_mask)
        fps_defect = self.fps_defect(support_seed, defect_seed, support_mask)
        out_feat = self.fps_fuse(torch.cat([fps_query, fps_defect], dim=1))

        for block in self.msp_blocks:
            out_feat = block(support_seed, out_feat)

        out_feat = self.aspp_reduce(self.aspp(out_feat))
        out_feat = self.residual_refine(out_feat) + out_feat
        logits = self.cls(out_feat)
        logits = F.interpolate(logits, size=(h, w), mode="bilinear", align_corners=True)

        if self.training and y is not None:
            ce_loss = self.criterion(logits, y.long())
            dice_loss = self.criterion_dice(logits, y.long())
            proto_loss = self.prototype_loss(out_feat, logits, y)
            dd_loss = self.dd_loss(out_feat, logits, support_seed, support_mask)
            loss = ce_loss + dice_loss + self.prototype_weight * proto_loss + self.dd_weight * dd_loss
            return logits.max(1)[1], loss

        return logits


PSPNetV3 = PrototypeGuidedSynergizePerceptionNetworkV3
PSPNet = PrototypeGuidedSynergizePerceptionNetworkV3
OneModel = PrototypeGuidedSynergizePerceptionNetworkV3
