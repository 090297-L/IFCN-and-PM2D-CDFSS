r""" PATNetwork """
from functools import reduce
from operator import add

import torch
import torch.nn as nn
import torch.nn.functional as F
import model.resnet as resnet
import model.vgg as vgg

from .base.feature import extract_feat_vgg, extract_feat_res
from .base.correlation import Correlation
from .learner import HPNLearner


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


class PATNetwork(nn.Module):
    def __init__(self, backbone=None, shot=1, layers=50, classes=2,
                 criterion=nn.CrossEntropyLoss(ignore_index=255),
                 pretrained=True, ppm_scales=None, vgg_backbone=False, FPN=True, **kwargs):
        super(PATNetwork, self).__init__()

        # 1. Backbone network initialization
        backbone = _resolve_backbone(backbone, layers)
        self.backbone_type = backbone
        if backbone == 'vgg16':
            self.backbone = vgg.vgg16(pretrained=pretrained)
            self.feat_ids = [17, 19, 21, 24, 26, 28, 30]
            self.extract_feats = extract_feat_vgg
            nbottlenecks = [2, 2, 3, 3, 3, 1]
            self.reference_layer3 = nn.Linear(512, 2, bias=True)
            nn.init.kaiming_normal_(self.reference_layer3.weight, a=0, mode='fan_in', nonlinearity='linear')
            nn.init.constant_(self.reference_layer3.bias, 0)
            self.reference_layer2 = nn.Linear(512, 2, bias=True)
            nn.init.kaiming_normal_(self.reference_layer2.weight, a=0, mode='fan_in', nonlinearity='linear')
            nn.init.constant_(self.reference_layer2.bias, 0)
            self.reference_layer1 = nn.Linear(512, 2, bias=True)
            nn.init.kaiming_normal_(self.reference_layer1.weight, a=0, mode='fan_in', nonlinearity='linear')
            nn.init.constant_(self.reference_layer1.bias, 0)
        elif backbone == 'resnet50':
            self.backbone = resnet.resnet50(pretrained=False, deep_base=False)
            self.feat_ids = list(range(4, 17))
            self.extract_feats = extract_feat_res
            nbottlenecks = [3, 4, 6, 3]
            self.reference_layer3 = nn.Linear(2048, 2, bias=True)
            nn.init.kaiming_normal_(self.reference_layer3.weight, a=0, mode='fan_in', nonlinearity='linear')
            nn.init.constant_(self.reference_layer3.bias, 0)
            self.reference_layer2 = nn.Linear(1024, 2, bias=True)
            nn.init.kaiming_normal_(self.reference_layer2.weight, a=0, mode='fan_in', nonlinearity='linear')
            nn.init.constant_(self.reference_layer2.bias, 0)
            self.reference_layer1 = nn.Linear(512, 2, bias=True)
            nn.init.kaiming_normal_(self.reference_layer1.weight, a=0, mode='fan_in', nonlinearity='linear')
            nn.init.constant_(self.reference_layer1.bias, 0)
        else:
            raise Exception('Unavailable backbone: %s' % backbone)

        self.bottleneck_ids = reduce(add, list(map(lambda x: list(range(x)), nbottlenecks)))
        self.lids = reduce(add, [[i + 1] * x for i, x in enumerate(nbottlenecks)])
        self.stack_ids = torch.tensor(self.lids).bincount().__reversed__().cumsum(dim=0)[:3]
        _expose_backbone_layers(self, self.backbone)
        self.backbone.eval()
        self.hpn_learner = HPNLearner(list(reversed(nbottlenecks[-3:])))
        
        self.cross_entropy_loss = nn.CrossEntropyLoss()

        self.criterion = criterion

        self.shot = shot

    def forward(self, query_img=None, support_img=None, nom=None, support_mask=None, y=None,
                x=None, s_x=None, s_y=None, _return_logits=False):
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
                                           _return_logits=True))
            logit_mask = torch.stack(logits, dim=0).mean(dim=0)
            if _return_logits or not self.training:
                return logit_mask
            loss = self.criterion(logit_mask, y.long())
            return logit_mask.argmax(dim=1), loss

        # support_imgs_list, support_masks_list = self.get_nshot(support_img, support_mask)
        # with torch.no_grad():
        #     query_feat = self.extract_feats(query_img, self.backbone, self.feat_ids, self.bottleneck_ids, self.lids)
            
        #     # 初始化累积变量为None
        #     supp_feats_sum = None
        #     query_feats_sum = None
            
        #     for i in range(self.shot):
        #         support_feat = self.extract_feats(
        #             support_imgs_list[i], 
        #             self.backbone, 
        #             self.feat_ids, 
        #             self.bottleneck_ids, 
        #             self.lids
        #         )
        #         support_feat, proto_f, proto_b = self.mask_feature(
        #             support_feat, 
        #             support_masks_list[i].clone()
        #         )
                
        #         q_transformed, s_transformed = self.Transformation_Feature(
        #             query_feat, 
        #             support_feat, 
        #             proto_f, 
        #             proto_b
        #         )
                
        #         # 首次迭代初始化累积变量
        #         if supp_feats_sum is None:
        #             supp_feats_sum = s_transformed
        #             query_feats_sum = q_transformed
        #         else:
        #             # 逐层累加特征
        #             supp_feats_sum = [sum_feat + s_feat for sum_feat, s_feat in zip(supp_feats_sum, s_transformed)]
        #             query_feats_sum = [sum_feat + q_feat for sum_feat, q_feat in zip(query_feats_sum, q_transformed)]
            
        #     # 计算各层平均特征
        #     supp_feat_avg = [feat / self.shot for feat in supp_feats_sum]
        #     query_feat_avg = [feat / self.shot for feat in query_feats_sum]
        # corr = Correlation.multilayer_correlation(query_feat_avg, supp_feat_avg, self.stack_ids)
 

        with torch.no_grad():
            query_feats = self.extract_feats(query_img, self.backbone, self.feat_ids, self.bottleneck_ids, self.lids)
            support_feats = self.extract_feats(support_img, self.backbone, self.feat_ids, self.bottleneck_ids, self.lids)
            # print(query_feats.size(), support_feats.size())
            support_feats, prototypes_f, prototypes_b = self.mask_feature(support_feats, support_mask.clone())
        query_feats, support_feats = self.Transformation_Feature(query_feats, support_feats, prototypes_f, prototypes_b)

        corr = Correlation.multilayer_correlation(query_feats, support_feats, self.stack_ids)

        logit_mask = self.hpn_learner(corr)
        logit_mask = F.interpolate(logit_mask, support_img.size()[2:], mode='bilinear', align_corners=True)

        if _return_logits or not self.training:
            return logit_mask

        main_loss = self.criterion(logit_mask, y.long())
        loss = main_loss
        return logit_mask.argmax(dim=1), loss

    def mask_feature(self, features, support_mask):
        eps = 1e-6
        prototypes_f = []
        prototypes_b = []
        bg_features = []
        mask_features = []
        for idx, feature in enumerate(features): ## [layernum, batchsize, C, H, W]
            mask = F.interpolate(support_mask.unsqueeze(1).float(), feature.size()[2:], mode='bilinear', align_corners=True)
            # print(features.size(), feature.size())
            bg_mask = 1 - mask
            bg_features.append(features[idx] * bg_mask)
            mask_features.append(features[idx] * mask)
            features[idx] = features[idx] * mask
            ### prototype
            proto_f = features[idx].sum((2, 3))
            label_sum = mask.sum((2, 3))
            proto_f = proto_f / (label_sum + eps)
            prototypes_f.append(proto_f)
            proto_b = bg_features[idx].sum((2, 3))
            label_sum = bg_mask.sum((2, 3))
            proto_b = proto_b / (label_sum + eps)
            prototypes_b.append(proto_b)
        return mask_features, prototypes_f, prototypes_b

    def Transformation_Feature(self, query_feats, support_feats, prototypes_f, prototypes_b):
        transformed_query_feats = []
        transformed_support_feats = []
        bsz = query_feats[0].shape[0]
        for idx, feature in enumerate(support_feats):
            C = torch.cat((prototypes_b[idx].unsqueeze(1), prototypes_f[idx].unsqueeze(1)), dim=1)
            eps = 1e-6
            if idx <= 3:
                R = self.reference_layer1.weight.expand(C.shape)
            elif idx <= 9:
                R = self.reference_layer2.weight.expand(C.shape)
            elif idx <= 12:
                R = self.reference_layer3.weight.expand(C.shape)
            power_R = ((R * R).sum(dim=2, keepdim=True)).sqrt()
            R = R / (power_R + eps)
            power_C = ((C * C).sum(dim=2, keepdim=True)).sqrt()
            C = C / (power_C + eps)

            P = torch.matmul(torch.pinverse(C), R)
            P = P.permute(0, 2, 1)

            init_size = query_feats[idx].shape
            query_feats[idx] = query_feats[idx].view(bsz, C.size(2), -1)
            transformed_query_feats.append(torch.matmul(P, query_feats[idx]).view(init_size))
            init_size = feature.shape
            feature = feature.view(bsz, C.size(2), -1)
            transformed_support_feats.append(torch.matmul(P, feature).view(init_size))

        return transformed_query_feats, transformed_support_feats

    # def Transformation_Feature(self, query_feats, support_feats, prototypes_f, prototypes_b):
    #     transformed_query_feats = []
    #     transformed_support_feats = []
    #     bsz = query_feats[0].shape[0]
    #     target_size = query_feats[0].size()[2:]  # 使用第一个查询特征尺寸作为基准

    #     for idx, feature in enumerate(support_feats):
    #         # ---- 原始变换逻辑保持不变 ----
    #         C = torch.cat((prototypes_b[idx].unsqueeze(1), prototypes_f[idx].unsqueeze(1)), dim=1)
    #         eps = 1e-6
    #         if idx <= 3:
    #             R = self.reference_layer1.weight.expand(C.shape)
    #         elif idx <= 9:
    #             R = self.reference_layer2.weight.expand(C.shape)
    #         elif idx <= 12:
    #             R = self.reference_layer3.weight.expand(C.shape)
    #         power_R = ((R * R).sum(dim=2, keepdim=True)).sqrt()
    #         R = R / (power_R + eps)
    #         power_C = ((C * C).sum(dim=2, keepdim=True)).sqrt()
    #         C = C / (power_C + eps)

    #         P = torch.matmul(torch.pinverse(C), R)
    #         P = P.permute(0, 2, 1)

    #         # 转换特征并立即插值
    #         # 处理查询特征
    #         q_init = query_feats[idx].view(bsz, C.size(2), -1)
    #         q_trans = torch.matmul(P, q_init)
    #         q_trans = q_trans.view(query_feats[idx].shape)  # 恢复原始形状
    #         q_trans = F.interpolate(q_trans, size=target_size, mode='bilinear', align_corners=True)  # 立即插值
            
    #         # 处理支持特征
    #         s_init = feature.view(bsz, C.size(2), -1)
    #         s_trans = torch.matmul(P, s_init)
    #         s_trans = s_trans.view(feature.shape)
    #         s_trans = F.interpolate(s_trans, size=target_size, mode='bilinear', align_corners=True)
            
    #         # 添加到结果列表
    #         transformed_query_feats.append(q_trans)
    #         transformed_support_feats.append(s_trans)

    #     return transformed_query_feats, transformed_support_feats



    def calDist(self, feature, prototype, scaler=20):
        """
        Calculate the distance between features and prototypes

        Args:
            fts: input features
                expect shape: N x C x H x W
            prototype: prototype of one semantic class
                expect shape: 1 x C
        """
        dist = F.cosine_similarity(feature, prototype[..., None, None], dim=1) * scaler
        return dist # dist:[1,53,53]

    def finetune_reference(self, batch, query_mask, nshot):
        # Perform multiple prediction given (nshot) number of different support sets
        kl_agg = 0
        cos_agg = 0
        for s_idx in range(nshot):
            support_feats_wo_mask = self.extract_feats(batch['support_imgs'][:, s_idx], self.backbone, self.feat_ids,
                                               self.bottleneck_ids, self.lids)
            support_feats, prototypes_sf, prototypes_sb = self.mask_feature(support_feats_wo_mask,
                                                                            batch['support_masks'][:, s_idx].clone())
            query_feats = self.extract_feats(batch['query_img'], self.backbone, self.feat_ids, self.bottleneck_ids, self.lids)
            query_feats, prototypes_qf, prototypes_qb = self.mask_feature(query_feats, query_mask)

            kl = 0
            cos = 0

            for idx, feature in enumerate(prototypes_qf):
                if idx <= 3:
                    kl += F.kl_div(feature.softmax(dim=-1).log(), prototypes_sf[idx].softmax(dim=-1), reduction='sum')
            kl_agg += kl
            cos_agg += cos / 4

            if nshot == 1: return kl_agg

        return kl_agg/nshot


    def predict_mask_nshot(self, batch, nshot):

        # Perform multiple prediction given (nshot) number of different support sets
        logit_mask_agg = 0
        for s_idx in range(nshot):
            logit_mask = self(query_img=batch['query_img'],
                              support_img=batch['support_imgs'][:, s_idx],
                              support_mask=batch['support_masks'][:, s_idx])
            logit_mask_agg += logit_mask.argmax(dim=1)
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

    def get_nshot(self, suppport_images, support_masks):
        
        support_masks_list = []
        support_images_list = []

        for i in range(self.shot):
            mask = (support_masks[:, i, :, :]).float().squeeze(1)

            # print(mask.size())

            images_s = (suppport_images[:, i, :, :, :]).float().squeeze(1)

            support_masks_list.append(mask)

            support_images_list.append(images_s)
            
        return support_images_list, support_masks_list
