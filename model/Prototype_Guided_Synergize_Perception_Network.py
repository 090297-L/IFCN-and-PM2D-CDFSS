import torch
from torch import nn
import torch.nn.functional as F

import model.resnet as models
import model.vgg as vgg_models


def get_vgg16_layer(model):
    layer0_idx = range(0, 7)
    layer1_idx = range(7, 14)
    layer2_idx = range(14, 24)
    layer3_idx = range(24, 34)
    layer4_idx = range(34, 43)
    layers_0, layers_1, layers_2, layers_3, layers_4 = [], [], [], [], []
    for idx in layer0_idx:
        layers_0 += [model.features[idx]]
    for idx in layer1_idx:
        layers_1 += [model.features[idx]]
    for idx in layer2_idx:
        layers_2 += [model.features[idx]]
    for idx in layer3_idx:
        layers_3 += [model.features[idx]]
    for idx in layer4_idx:
        layers_4 += [model.features[idx]]
    return (
        nn.Sequential(*layers_0),
        nn.Sequential(*layers_1),
        nn.Sequential(*layers_2),
        nn.Sequential(*layers_3),
        nn.Sequential(*layers_4),
    )


def conv_bn_relu(in_channels, out_channels, kernel_size=1, padding=0, dropout=0.0):
    layers = [
        nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=padding, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    ]
    if dropout > 0:
        layers.append(nn.Dropout2d(p=dropout))
    return nn.Sequential(*layers)


def weighted_gap(feat, mask, eps=1e-5):
    mask = F.interpolate(mask.float(), size=feat.shape[-2:], mode="bilinear", align_corners=True)
    feat = feat * mask
    area = mask.sum(dim=(2, 3), keepdim=True).clamp_min(eps)
    return feat.sum(dim=(2, 3), keepdim=True) / area


def masked_average(feat, weight, eps=1e-5):
    weight = F.interpolate(weight.float(), size=feat.shape[-2:], mode="bilinear", align_corners=True)
    area = weight.sum(dim=(2, 3), keepdim=True).clamp_min(eps)
    return (feat * weight).sum(dim=(2, 3), keepdim=True) / area


class FocalPrototypeSignificance(nn.Module):
    """FPS module in PSPNet.

    It builds a support-guided activation map, then recalibrates query
    features with the joint support-query prototype.
    """

    def __init__(self, dim=256, sim_scale=10.0):
        super(FocalPrototypeSignificance, self).__init__()
        self.sim_scale = sim_scale
        self.support_sim = conv_bn_relu(dim * 2, dim)
        self.query_proto = conv_bn_relu(dim * 2, dim)
        self.out_proj = conv_bn_relu(dim * 3, dim)

    def forward(self, support, query, support_mask=None):
        if support_mask is not None:
            mask = F.interpolate(
                support_mask.float(), size=support.shape[-2:], mode="bilinear", align_corners=True
            )
            support_fg = support * mask
            s_proto = weighted_gap(support, support_mask)
        else:
            support_fg = support
            s_proto = F.adaptive_avg_pool2d(support, 1)

        q_proto = F.adaptive_avg_pool2d(query, 1)
        joint_proto = s_proto + q_proto

        sim = F.cosine_similarity(query, s_proto.expand_as(query), dim=1, eps=1e-7)
        sim = sim.unsqueeze(1) * self.sim_scale

        sim_channels = sim.expand_as(support_fg)
        support_sim = self.support_sim(torch.cat([support_fg, sim_channels], dim=1))
        support_sim_proto = F.adaptive_avg_pool2d(support_sim, 1).expand_as(query)

        query_sim = query * sim
        query_joint = self.query_proto(torch.cat([query_sim, joint_proto.expand_as(query_sim)], dim=1))

        return query + self.out_proj(torch.cat([query_sim, query_joint, support_sim_proto], dim=1))


class MultiLevelSynergizePerception(nn.Module):
    """MSP module in PSPNet.

    It uses half- and quarter-resolution features as mesoscale bridges
    to combine global prototypes and local texture cues.
    """

    def __init__(self, dim=256):
        super(MultiLevelSynergizePerception, self).__init__()
        self.mid_fuse = conv_bn_relu(dim * 2, dim)
        self.out_proj = conv_bn_relu(dim * 3, dim)

    def forward(self, support, query):
        h, w = query.shape[-2:]
        half_size = (max(1, h // 2), max(1, w // 2))
        quarter_size = (max(1, h // 4), max(1, w // 4))

        support_half = F.interpolate(support, size=half_size, mode="bilinear", align_corners=True)
        query_half = F.interpolate(query, size=half_size, mode="bilinear", align_corners=True)
        query_quarter = F.interpolate(query, size=quarter_size, mode="bilinear", align_corners=True)

        query_proto = F.adaptive_avg_pool2d(query, 1)
        query_quarter_proto = F.adaptive_avg_pool2d(query_quarter, 1)

        mid = self.mid_fuse(torch.cat([support_half, query_half], dim=1))
        mid_proto = F.adaptive_avg_pool2d(mid, 1)

        base_weight = mid_proto + query_proto
        down_weight = mid_proto + query_quarter_proto

        feat_base = query * base_weight
        feat_down = query_quarter * down_weight
        feat_down = F.interpolate(feat_down, size=(h, w), mode="bilinear", align_corners=True)
        mid = F.interpolate(mid, size=(h, w), mode="bilinear", align_corners=True)

        return query + self.out_proj(torch.cat([feat_base, feat_down, mid], dim=1))


class DistributionalDisparityLoss(nn.Module):
    """Practical DD loss.

    Foreground predictions are pulled toward the support prototype, while
    background predictions are pushed away with a margin.
    """

    def __init__(self, margin=1.0):
        super(DistributionalDisparityLoss, self).__init__()
        self.margin = margin

    def forward(self, feat, logits, support_feat, support_mask):
        prob = F.softmax(logits, dim=1)
        prob = F.interpolate(prob, size=feat.shape[-2:], mode="bilinear", align_corners=True)
        fg_prob = prob[:, 1:2]
        bg_prob = prob[:, 0:1]

        fg_proto = masked_average(feat, fg_prob).flatten(1)
        bg_proto = masked_average(feat, bg_prob).flatten(1)
        supp_proto = weighted_gap(support_feat, support_mask).flatten(1)

        fg_dist = torch.norm(fg_proto - supp_proto, p=2, dim=1)
        bg_dist = torch.norm(bg_proto - supp_proto, p=2, dim=1)

        loss_fg = fg_dist.mean()
        loss_bg = F.relu(self.margin - bg_dist).mean()
        return loss_fg + loss_bg


class PrototypeGuidedSynergizePerceptionNetwork(nn.Module):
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
        msp_layers=3,
        prototype_weight=1.0,
        dd_weight=1.0,
        dd_margin=1.0,
    ):
        super(PrototypeGuidedSynergizePerceptionNetwork, self).__init__()
        assert classes > 1
        assert layers in [50, 101, 152]

        from torch.nn import BatchNorm2d as BatchNorm

        models.BatchNorm = BatchNorm
        self.classes = classes
        self.criterion = criterion
        self.shot = shot
        self.vgg = vgg
        self.reduce_dim = reduce_dim
        self.prototype_weight = prototype_weight
        self.dd_weight = dd_weight

        if self.vgg:
            print("INFO: Using VGG_16 bn")
            vgg_models.BatchNorm = BatchNorm
            vgg16 = vgg_models.vgg16_bn(pretrained=pretrained)
            self.layer0, self.layer1, self.layer2, self.layer3, self.layer4 = get_vgg16_layer(vgg16)
            feature_dim = 512 + 256
        else:
            print("INFO: Using ResNet {}".format(layers))
            if layers == 50:
                resnet = models.resnet50(pretrained=pretrained)
            elif layers == 101:
                resnet = models.resnet101(pretrained=pretrained)
            else:
                resnet = models.resnet152(pretrained=pretrained)
            self.layer0 = nn.Sequential(
                resnet.conv1,
                resnet.bn1,
                resnet.relu1,
                resnet.conv2,
                resnet.bn2,
                resnet.relu2,
                resnet.conv3,
                resnet.bn3,
                resnet.relu3,
                resnet.maxpool,
            )
            self.layer1, self.layer2, self.layer3, self.layer4 = (
                resnet.layer1,
                resnet.layer2,
                resnet.layer3,
                resnet.layer4,
            )
            feature_dim = 1024 + 512

        self.down_query = conv_bn_relu(feature_dim, reduce_dim, dropout=0.5)
        self.down_support = conv_bn_relu(feature_dim, reduce_dim, dropout=0.5)
        self.down_normal = conv_bn_relu(feature_dim, reduce_dim, dropout=0.5)

        self.fps_query = FocalPrototypeSignificance(reduce_dim)
        self.fps_defect = FocalPrototypeSignificance(reduce_dim)
        self.fps_fuse = conv_bn_relu(reduce_dim * 2, reduce_dim)

        self.msp_blocks = nn.ModuleList(
            [MultiLevelSynergizePerception(reduce_dim) for _ in range(msp_layers)]
        )

        self.decoder = nn.Sequential(
            conv_bn_relu(reduce_dim, reduce_dim, kernel_size=3, padding=1),
            conv_bn_relu(reduce_dim, reduce_dim, kernel_size=3, padding=1),
            nn.Dropout2d(p=0.1),
            nn.Conv2d(reduce_dim, classes, kernel_size=1),
        )
        self.dd_loss = DistributionalDisparityLoss(margin=dd_margin)

    def get_optim(self, model, LR=0.005):
        backbone_params = (
            list(map(id, model.layer0.parameters()))
            + list(map(id, model.layer1.parameters()))
            + list(map(id, model.layer2.parameters()))
            + list(map(id, model.layer3.parameters()))
            + list(map(id, model.layer4.parameters()))
        )
        base_params = filter(lambda p: id(p) not in backbone_params, model.parameters())
        return torch.optim.SGD(
            [
                {"params": model.layer0.parameters(), "lr": LR * 0.1},
                {"params": model.layer1.parameters(), "lr": LR * 0.1},
                {"params": model.layer2.parameters(), "lr": LR * 0.1},
                {"params": model.layer3.parameters(), "lr": LR * 0.1},
                {"params": model.layer4.parameters(), "lr": LR * 0.1},
                {"params": base_params, "lr": LR},
            ],
            lr=LR,
            momentum=0.9,
            weight_decay=0.0001,
        )

    def extract_features(self, x):
        feat0 = self.layer0(x)
        feat1 = self.layer1(feat0)
        feat2 = self.layer2(feat1)
        feat3 = self.layer3(feat2)

        if self.vgg:
            feat2 = F.interpolate(feat2, size=feat3.shape[-2:], mode="bilinear", align_corners=True)
        elif feat3.shape[-2:] != feat2.shape[-2:]:
            feat3 = F.interpolate(feat3, size=feat2.shape[-2:], mode="bilinear", align_corners=True)

        feat = torch.cat([feat3, feat2], dim=1)
        return feat0, feat1, feat2, feat3, feat

    def encode_query(self, x):
        _, _, _, _, feat = self.extract_features(x)
        return self.down_query(feat)

    def encode_normal(self, x):
        if x.dim() == 5:
            b, n, c, h, w = x.shape
            x = x.view(b * n, c, h, w)
            _, _, _, _, feat = self.extract_features(x)
            feat = self.down_normal(feat)
            feat = feat.view(b, n, feat.shape[1], feat.shape[2], feat.shape[3]).mean(dim=1)
            return feat
        _, _, _, _, feat = self.extract_features(x)
        return self.down_normal(feat)

    def encode_support(self, s_x, s_y):
        if s_x.dim() == 4:
            s_x = s_x.unsqueeze(1)
        if s_y.dim() == 3:
            s_y = s_y.unsqueeze(1)

        feat_list = []
        mask_list = []
        for i in range(self.shot):
            _, _, _, _, feat = self.extract_features(s_x[:, i])
            feat = self.down_support(feat)
            mask = (s_y[:, i] == 1).float().unsqueeze(1)
            mask = F.interpolate(mask, size=feat.shape[-2:], mode="bilinear", align_corners=True)
            feat_list.append(feat * mask)
            mask_list.append(mask)

        support_feat = torch.stack(feat_list, dim=0).mean(dim=0)
        support_mask = torch.stack(mask_list, dim=0).mean(dim=0)
        return support_feat, support_mask

    def prototype_loss(self, feat, logits, y):
        prob = F.softmax(logits, dim=1)
        prob = F.interpolate(prob, size=feat.shape[-2:], mode="bilinear", align_corners=True)
        fg_prob = prob[:, 1:2]
        bg_prob = prob[:, 0:1]

        gt = (y == 1).float().unsqueeze(1)
        gt = F.interpolate(gt, size=feat.shape[-2:], mode="nearest")
        gt_bg = 1.0 - gt

        pred_fg = masked_average(feat, fg_prob)
        pred_bg = masked_average(feat, bg_prob)
        gt_fg = masked_average(feat, gt)
        gt_bg_proto = masked_average(feat, gt_bg)
        return F.mse_loss(pred_fg, gt_fg) + F.mse_loss(pred_bg, gt_bg_proto)

    def forward(self, x, s_x, nom, s_y, y=None):
        input_size = x.shape[-2:]

        query_feat = self.encode_query(x)
        normal_feat = self.encode_normal(nom)
        if normal_feat.shape[-2:] != query_feat.shape[-2:]:
            normal_feat = F.interpolate(normal_feat, size=query_feat.shape[-2:], mode="bilinear", align_corners=True)

        support_feat, support_mask = self.encode_support(s_x, s_y)
        if support_feat.shape[-2:] != query_feat.shape[-2:]:
            support_feat = F.interpolate(support_feat, size=query_feat.shape[-2:], mode="bilinear", align_corners=True)
            support_mask = F.interpolate(support_mask, size=query_feat.shape[-2:], mode="bilinear", align_corners=True)

        defect_feat = query_feat - normal_feat

        fps_query = self.fps_query(support_feat, query_feat, support_mask)
        fps_defect = self.fps_defect(support_feat, defect_feat, support_mask)
        out_feat = self.fps_fuse(torch.cat([fps_query, fps_defect], dim=1))

        for block in self.msp_blocks:
            out_feat = block(support_feat, out_feat)

        logits = self.decoder(out_feat)
        logits = F.interpolate(logits, size=input_size, mode="bilinear", align_corners=True)

        if self.training and y is not None:
            main_loss = self.criterion(logits, y.long())
            proto_loss = self.prototype_loss(out_feat, logits, y)
            dd_loss = self.dd_loss(out_feat, logits, support_feat, support_mask)
            loss = main_loss + self.prototype_weight * proto_loss + self.dd_weight * dd_loss
            return logits.max(1)[1], loss

        return logits


PSPNet = PrototypeGuidedSynergizePerceptionNetwork
OneModel = PrototypeGuidedSynergizePerceptionNetwork
