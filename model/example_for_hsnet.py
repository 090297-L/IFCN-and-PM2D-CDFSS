r""" Hypercorrelation Squeeze Network """
from functools import reduce
from operator import add

import torch
import torch.nn as nn
import torch.nn.functional as F
import model.resnet as resnet
import model.vgg as vgg

from model.base.feature import extract_feat_vgg, extract_feat_res
from model.base.correlation import Correlation
from model.learner import HPNLearner
from model.phase_attn import PhaseAttention
from model.freq_masker import MaskModule


def _resolve_backbone(backbone, layers):
    if isinstance(backbone, int):
        return f'resnet{backbone}'
    if backbone is None:
        return f'resnet{layers}'
    return backbone


def _expose_backbone_layers(module, backbone):
    if all(hasattr(backbone, name) for name in ('conv1', 'bn1', 'relu', 'maxpool', 'layer1', 'layer2', 'layer3', 'layer4')):
        module.layer0 = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool)
        module.layer1 = backbone.layer1
        module.layer2 = backbone.layer2
        module.layer3 = backbone.layer3
        module.layer4 = backbone.layer4
    else:
        module.layer0 = nn.Identity()
        module.layer1 = nn.Identity()
        module.layer2 = nn.Identity()
        module.layer3 = nn.Identity()
        module.layer4 = nn.Identity()


class HypercorrSqueezeNetwork(nn.Module):
    def __init__(self, backbone=None, shot=1, layers=50, classes=2,
                 criterion=nn.CrossEntropyLoss(ignore_index=255),
                 pretrained=True, ppm_scales=None, vgg_backbone=False, FPN=True, **kwargs):
        super(HypercorrSqueezeNetwork, self).__init__()

        # 1. Backbone network initialization
        backbone = _resolve_backbone(backbone, layers)
        self.backbone_type = backbone
        self.use_original_imgsize = True
        if backbone == 'vgg16':
            self.backbone = vgg.vgg16(pretrained=pretrained)
            self.feat_ids = [17, 19, 21, 24, 26, 28, 30]
            self.extract_feats = extract_feat_vgg
            nbottlenecks = [2, 2, 3, 3, 3, 1]
        elif backbone == 'resnet50':
            self.backbone = resnet.resnet50(pretrained=False, deep_base=False)
            self.feat_ids = list(range(4, 17))
            self.extract_feats = extract_feat_res
            nbottlenecks = [3, 4, 6, 3]
        elif backbone == 'resnet101':
            self.backbone = resnet.resnet101(pretrained=False, deep_base=False)
            self.feat_ids = list(range(4, 34))
            self.extract_feats = extract_feat_res
            nbottlenecks = [3, 4, 23, 3]
        else:
            raise Exception('Unavailable backbone: %s' % backbone)

        self.bottleneck_ids = reduce(add, list(map(lambda x: list(range(x)), nbottlenecks)))
        self.lids = reduce(add, [[i + 1] * x for i, x in enumerate(nbottlenecks)])
        self.stack_ids = torch.tensor(self.lids).bincount().__reversed__().cumsum(dim=0)[:3]
        _expose_backbone_layers(self, self.backbone)
        self.backbone.eval()
        self.hpn_learner = HPNLearner(list(reversed(nbottlenecks[-3:])))
        self.cross_entropy_loss = nn.CrossEntropyLoss()

        # APM-M Amplitude-Phase Makser
        self.apm = MaskModule(shape=(1, 2048, 7, 7))
        # APM-S
        # self.apm = MaskModule(shape=(1, 1, 7, 7))

        # Adaptive Channel Phase Attention
        self.acpa = PhaseAttention(2048)

        self.criterion = criterion

        self.shot = shot

    def forward(self, query_img=None, support_img=None, nom=None, support_mask=None,
                y=None, training=False, noise=None, x=None, s_x=None, s_y=None,
                _return_logits=False):
        if x is not None or s_x is not None:
            query_img = x
            support_img = s_x
            support_mask = s_y

        if support_img.dim() == 5:
            logits = []
            for idx in range(support_img.size(1)):
                logits.append(self.forward(query_img=query_img,
                                           support_img=support_img[:, idx, :, :, :],
                                           nom=nom,
                                           support_mask=support_mask[:, idx, :, :],
                                           y=y,
                                           noise=noise,
                                           _return_logits=True))
            logit_mask = torch.stack(logits, dim=0).mean(dim=0)
            if _return_logits or not self.training:
                return logit_mask
            loss = self.criterion(logit_mask, y.long())
            return logit_mask.argmax(dim=1), loss

        with torch.no_grad():
            query_feats = self.extract_feats(query_img, self.backbone, self.feat_ids, self.bottleneck_ids, self.lids)
            support_feats = self.extract_feats(support_img, self.backbone, self.feat_ids, self.bottleneck_ids,
                                               self.lids)

        support_feats = self.frequency_mask(support_feats)
        query_feats = self.frequency_mask(query_feats)
        support_feats = self.mask_feature(support_feats, support_mask.clone())

        support_feats = self.phase_attn(support_feats)
        query_feats = self.phase_attn(query_feats)
        corr = Correlation.multilayer_correlation(query_feats, support_feats, self.stack_ids)

        # print(support_img.shape)
        # B, shot, C, H, W = support_img.shape
        # assert shot == self.shot, "支持图像数量与shot设置不符"
        # # 合并Batchsize和shot维度
        # support_img_merged = support_img.view(B * shot, C, H, W)
        # support_mask_merged = support_mask.view(B * shot, 1, H, W)
        # # 提取特征 (自动处理合并后的维度)
        # with torch.no_grad():
        #     query_feats = self.extract_feats(query_img, self.backbone, self.feat_ids, self.bottleneck_ids, self.lids)
        #     support_feats = self.extract_feats(support_img_merged, self.backbone, self.feat_ids, self.bottleneck_ids, self.lids)
        # # 恢复shot维度 [B*shot, ...] -> [B, shot, ...]
        # support_feats = [
        #     feat.view(B, shot, *feat.shape[1:]) 
        #     for feat in support_feats
        # ]
        # # 处理每个特征层
        # proto_feats = []
        # for feat in support_feats:
        #     _, _, C_feat, H_feat, W_feat = feat.shape
            
        #     # 正确输入维度处理
        #     support_mask_merged = support_mask_merged.float()
        #     mask = F.interpolate(
        #         support_mask_merged,  # 直接使用已合并的4D张量 [B*shot, 1, H, W]
        #         size=(H_feat, W_feat),
        #         mode='bilinear',
        #         align_corners=True
        #     )  # 输出 [B*shot, 1, H_feat, W_feat]
            
        #     # 应用mask并聚合
        #     masked_feat = feat.view(B * shot, C_feat, H_feat, W_feat) * mask
        #     proto = masked_feat.mean(dim=[2,3])  # [B*shot, C_feat]
        #     proto = proto.view(B, shot, C_feat).mean(dim=1)  # [B, C_feat]
        #     proto_feats.append(proto.unsqueeze(-1).unsqueeze(-1))  # [B, C_feat, 1, 1]
        # # 应用频率掩码和相位注意力
        # proto_feats = self.frequency_mask(proto_feats)
        # proto_feats = self.phase_attn(proto_feats)
        # # 计算相关性
        # corr = Correlation.multilayer_correlation(
        #     query_feats, 
        #     [proto.unsqueeze(0).expand(query_feats[0].size(0), -1, -1, -1) for proto in proto_feats], 
        #     self.stack_ids
        # )

        logit_mask = self.hpn_learner(corr)
        if self.use_original_imgsize:
            logit_mask = F.interpolate(logit_mask, support_img.size()[2:], mode='bilinear', align_corners=True)

        if _return_logits or not self.training:
            return logit_mask

        main_loss = self.criterion(logit_mask, y.long())
        loss = main_loss
        return logit_mask.argmax(dim=1), loss

    def phase_attn(self, feats):
        acpa_feats = []
        for idx, feature in enumerate(feats):
            if idx <= 9:
                acpa_feats.append(feature)
            elif idx <= 12:
                x = self.acpa(feature)
                acpa_feats.append(x)
        return acpa_feats

    def frequency_mask(self, feats):
        apm_feats = []
        for idx, feature in enumerate(feats):
            if idx <= 9:
                apm_feats.append(feature)
            elif idx <= 12:
                mask_shape = (1, feature.size(1), feature.size(2), feature.size(3))
                if tuple(self.apm.mask_amplitude.shape) != mask_shape:
                    self.apm.mask_amplitude = nn.Parameter(
                        torch.ones(mask_shape, device=feature.device, dtype=feature.dtype)
                    )
                    self.apm.mask_phase = nn.Parameter(
                        torch.ones(mask_shape, device=feature.device, dtype=feature.dtype)
                    )
                x = self.apm(feature)
                apm_feats.append(x)
        return apm_feats

    def get_mask(self):
        amplitude = self.apm.mask_amplitude
        phase = self.apm.mask_phase
        freq = torch.polar(amplitude, phase).real
        return amplitude, phase, freq

    def mask_feature(self, features, support_mask):
        for idx, feature in enumerate(features):
            mask = F.interpolate(support_mask.unsqueeze(1).float(), feature.size()[2:], mode='bilinear',
                                 align_corners=True)
            features[idx] = features[idx] * mask
        return features

    def predict_mask_nshot(self, batch, nshot, noise=None):

        # Perform multiple prediction given (nshot) number of different support sets
        logit_mask_agg = 0
        for s_idx in range(nshot):
            logit_mask = self(query_img=batch['query_img'],
                              support_img=batch['support_imgs'][:, s_idx],
                              support_mask=batch['support_masks'][:, s_idx],
                              noise=noise)

            if self.use_original_imgsize:
                org_qry_imsize = tuple([batch['org_query_imsize'][1].item(), batch['org_query_imsize'][0].item()])
                logit_mask = F.interpolate(logit_mask, org_qry_imsize, mode='bilinear', align_corners=True)

            logit_mask_agg += logit_mask.argmax(dim=1).clone()
            if nshot == 1: return logit_mask_agg

        # Average & quantize predictions given threshold (=0.5)
        bsz = logit_mask_agg.size(0)
        max_vote = logit_mask_agg.view(bsz, -1).max(dim=1)[0]
        max_vote = torch.stack([max_vote, torch.ones_like(max_vote).long()])
        max_vote = max_vote.max(dim=0)[0].view(bsz, 1, 1)
        pred_mask = logit_mask_agg.float() / max_vote
        pred_mask[pred_mask < 0.5] = 0
        pred_mask[pred_mask >= 0.5] = 1

        return pred_mask

    def compute_objective(self, logit_mask, gt_mask):
        bsz = logit_mask.size(0)
        logit_mask = logit_mask.view(bsz, 2, -1)
        gt_mask = gt_mask.view(bsz, -1).long()

        return self.cross_entropy_loss(logit_mask, gt_mask)

    def train_mode(self):
        self.train()
        self.backbone.eval()  # to prevent BN from learning data statistics with exponential averaging
