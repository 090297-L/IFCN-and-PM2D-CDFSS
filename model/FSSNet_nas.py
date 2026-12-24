import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
import model.resnet as models
import model.vgg as vgg_models
# from model.widgets.ASPP import ASPP
from model.widgets.ASPP_adp import create_adaptive_aspp
from model.g_GCN import g_GCN
from model.similarity import similarity
from model.Tripletencoder import Tripletencoder101
import torch.nn.init as initer
import random
import math
from typing import Dict, List, Optional, Any, Tuple
import math

# 设置随机种子以确保可重复性
random.seed(42)

# 缺失的函数实现（简化版本）
def estimate_flops_params(arch_config: Dict) -> Tuple[float, float]:
    """根据架构配置估算FLOPs和参数（简化版本）"""
    # 简化的估算逻辑
    base_flops = 100e6  # 基础FLOPs
    base_params = 1e6   # 基础参数
    
    # 根据架构配置调整
    if 'backbone' in arch_config:
        backbone = arch_config['backbone']
        
        # 通道数影响
        if 'base_channels' in backbone:
            channels = backbone['base_channels']
            if isinstance(channels, list):
                channels = sum(channels) / len(channels)
            base_flops *= channels / 64  # 以64为基准
            base_params *= channels / 64
        
        # 层数影响
        if 'stages' in backbone:
            stages = backbone['stages']
            if isinstance(stages, list):
                stages = stages[0]
            base_flops *= stages / 5  # 以5层为基准
            base_params *= stages / 5
    
    # 分辨率影响
    if 'resolution' in arch_config:
        res = arch_config['resolution']
        if res == '800x600':
            base_flops *= 1.2
        elif res == '1333x800':
            base_flops *= 1.5
    
    return base_flops, base_params

# 缺陷导向搜索空间模块类
class DefectOrientedSearchSpaceModule:
    def __init__(self, defect_prior=None, constraints=None, num_classes=2):
        # 初始化缺陷导向组件
        self.operators = self._define_operators(defect_prior)  # 操作集
        self.components = self._define_components()  # 架构组件
        self.constraints = constraints or {'flops_limit': 300e6, 'param_limit': 2e6}
        self.num_classes = num_classes
        self.defect_prior = defect_prior
        
        # 存储当前最优架构
        self.best_arch = None
        self.best_performance = 0.0
    
    def _define_operators(self, defect_prior):
        # 缺陷导向操作集 (基于Light SDI-NAS)
        ops = [
            'single_conv',              # 标准卷积
            'single_dilation_conv',     # 空洞卷积 (多尺度缺陷)
            'double_dw_conv',           # 双深度可分离 (轻量)
            'double_dw_d_conv',         # 双深度空洞
            'cutconnect_block',         # 自定义残差块 (适应性)
            'anomaly_attention',        # 异常注意力
            'pyramid_pooling'           # 多尺度融合
        ]
        if defect_prior == 'multi_modal':  # 注入多模态
            ops.append('modality_fusion')
        return ops
    
    def _define_components(self):
        # 模块化组件 (基于SM-NAS)
        return {
            'backbone': {
                'stages': [3, 4, 5, 6],  # 修改为列表以支持random.choice
                'base_channels': [48, 56, 64, 72], 
                'block_types': ['basic', 'bottleneck']
            },
            'neck': {
                'fpn_levels': ['P1-P5', 'P1-P6'], 
                'channels': [128, 256]
            },
            'head': {
                'rpn': ['standard', 'guided_anchoring'], 
                'rcnn': ['2fc', 'cascade_3']
            },
            'resolution': ['512x512', '800x600', '1333x800']  # 输入分辨率
        }
    
    def sample_architecture(self, stage='coarse', num_samples=10):
        # 采样架构 (粗级: 模块组合; 细级: 内部精炼)
        architectures = []
        for _ in range(num_samples):
            arch = {
                'backbone': self._sample_component('backbone'),
                'neck': self._sample_component('neck'),
                'head': self._sample_component('head'),
                'resolution': random.choice(self.components['resolution'])
            }
            if stage == 'fine':  # 细级精炼 (e.g., 通道调整)
                arch = self._refine_internal(arch)
            # 检查约束
            if self._check_constraints(arch):
                architectures.append(arch)
        return architectures
    
    def _sample_component(self, comp_name):
        # 随机或演化采样 (可扩展到EA)
        comp = self.components[comp_name]
        # 确保所有值都是列表
        sampled = {}
        for k, v in comp.items():
            if isinstance(v, list):
                sampled[k] = random.choice(v)
            else:
                sampled[k] = v
        return sampled
    
    def _refine_internal(self, arch):
        # 细级优化 (e.g., 字符串编码如 SM-NAS)
        block_type = arch['backbone'].get('block_types', 'basic')
        channels = arch['backbone'].get('base_channels', 48)
        arch['backbone']['encoding'] = f"{block_type} {channels} 1211-211-1111"  # 示例编码
        return arch
    
    def _check_constraints(self, arch):
        # 使用估计函数而不是具体的模型
        flops, params = estimate_flops_params(arch)
        return flops <= self.constraints['flops_limit'] and params <= self.constraints['param_limit']
    
    def build_custom_block(self, block_type, in_channels, out_channels):
        """根据缺陷导向的操作构建自定义块"""
        if block_type == 'single_dilation_conv':
            return nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=2, dilation=2, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            )
        elif block_type == 'double_dw_conv':
            return nn.Sequential(
                nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, groups=in_channels, bias=False),
                nn.BatchNorm2d(in_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            )
        elif block_type == 'anomaly_attention':
            return AnomalyAttentionBlock(in_channels, out_channels)
        elif block_type == 'pyramid_pooling':
            return PyramidPoolingModule(in_channels, out_channels)
        else:  # default single_conv
            return nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            )
    
    def evolve_architecture(self, performance_feedback):
        """根据性能反馈演化架构"""
        # 简化版本：随机采样新架构
        if performance_feedback > self.best_performance:
            self.best_performance = performance_feedback
            architectures = self.sample_architecture(stage='fine', num_samples=5)
            if architectures:
                self.best_arch = architectures[0]
        return self.best_arch

# 基于缺陷导向的自定义模块
class AnomalyAttentionBlock(nn.Module):
    """异常注意力块，用于增强缺陷检测"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.query_conv = nn.Conv2d(in_channels, in_channels // 8, kernel_size=1)
        self.key_conv = nn.Conv2d(in_channels, in_channels // 8, kernel_size=1)
        self.value_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        self.gamma = nn.Parameter(torch.zeros(1))
        
    def forward(self, x):
        batch_size, C, height, width = x.size()
        
        # 计算query, key, value
        query = self.query_conv(x).view(batch_size, -1, height * width).permute(0, 2, 1)
        key = self.key_conv(x).view(batch_size, -1, height * width)
        value = self.value_conv(x).view(batch_size, -1, height * width)
        
        # 计算注意力
        attention = torch.bmm(query, key)
        attention = F.softmax(attention, dim=-1)
        
        # 应用注意力
        out = torch.bmm(value, attention.permute(0, 2, 1))
        out = out.view(batch_size, -1, height, width)
        
        return self.gamma * out + x

class PyramidPoolingModule(nn.Module):
    """金字塔池化模块，用于多尺度缺陷特征融合"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.pyramid_sizes = [1, 2, 3, 6]
        self.features = nn.ModuleList()
        # 每个金字塔分支的输出通道数为in_channels // len(self.pyramid_sizes)
        branch_channels = max(in_channels // len(self.pyramid_sizes), 32)  # 确保最小通道数
        for size in self.pyramid_sizes:
            self.features.append(nn.Sequential(
                nn.AdaptiveAvgPool2d(size),
                nn.Conv2d(in_channels, branch_channels, 1, bias=False),
                nn.BatchNorm2d(branch_channels),
                nn.ReLU(inplace=True)
            ))
        # 最终输出通道调整
        self.final_conv = nn.Conv2d(in_channels + branch_channels * len(self.pyramid_sizes), 
                                   out_channels, 1, bias=False)
        self.final_norm = nn.BatchNorm2d(out_channels)
        self.final_relu = nn.ReLU(inplace=True)
        
    def forward(self, x):
        x_size = x.size()
        pyramid_features = [x]
        for feature in self.features:
            resized_feat = F.interpolate(
                feature(x), x_size[2:], mode='bilinear', align_corners=True
            )
            pyramid_features.append(resized_feat)
        concatenated = torch.cat(pyramid_features, dim=1)
        return self.final_relu(self.final_norm(self.final_conv(concatenated)))

# 自适应特征金字塔类
class AdaptiveTripletencoder(nn.Module):
    """自适应特征金字塔，支持不同输入通道数"""
    def __init__(self, c2_channels=256, c3_channels=512, c4_channels=1024, 
                 output_channels=256, FPN=True):
        super(AdaptiveTripletencoder, self).__init__()
        # 基于输入通道数动态构建金字塔
        self.c2_channels = c2_channels
        self.c3_channels = c3_channels
        self.c4_channels = c4_channels
        self.output_channels = output_channels
        
        # Top layer - 处理最高层特征
        self.toplayer = nn.Conv2d(c4_channels, output_channels, kernel_size=1, stride=1, padding=0)
        
        # Lateral layers - 处理侧向连接
        self.latlayer1 = nn.Conv2d(c3_channels, output_channels, kernel_size=1, stride=1, padding=0)
        self.latlayer2 = nn.Conv2d(c2_channels, output_channels, kernel_size=1, stride=1, padding=0)
        
        # Smooth layers - 平滑特征
        self.smooth3 = nn.Conv2d(output_channels, output_channels, kernel_size=3, stride=1, padding=1)
        
        self.tri = nn.Parameter(torch.zeros(1))
        self.FPN = FPN
        
    def _upsample_add(self, x, y):
        _,_,H,W = y.size()
        return F.interpolate(x, size=(H,W), mode='bilinear', align_corners=True) + y

    def forward(self, c2, c3, c4):
        # Top-down
        p4 = self.toplayer(c4)
        p3 = self._upsample_add(p4, self.latlayer1(c3))
        p2 = self._upsample_add(p3, self.latlayer2(c2))
        
        # Smooth
        if self.FPN:
            p2 = self.smooth3(p2)
        else:
            p2 = self.smooth3(p2) * 0 + c2
            
        return p2

class AdaptiveEncoderBlock(nn.Module):
    """自适应编码器块，可以替换原始编码器中的某些层"""
    def __init__(self, base_block, search_module, defect_prior=None):
        super().__init__()
        self.base_block = base_block
        self.search_module = search_module
        self.defect_prior = defect_prior
        
        # 添加缺陷导向的可选路径
        if defect_prior == 'multi_modal':
            self.aux_path = search_module.build_custom_block('anomaly_attention', 
                                                           base_block.conv1.in_channels,
                                                           base_block.conv1.out_channels)
        else:
            self.aux_path = None
            
    def forward(self, x):
        main_out = self.base_block(x)
        if self.aux_path is not None:
            aux_out = self.aux_path(x)
            return main_out + 0.1 * aux_out  # 加权融合
        return main_out

def embedding_distance(feature_1,feature_2):
    feature_1=  feature_1.cpu().detach().numpy()
    feature_2 = feature_2.cpu().detach().numpy()
    dist =np.linalg.norm(feature_1-feature_2)
    return dist

def get_vgg16_layer(model):
    layer0_idx = range(0,7)
    layer1_idx = range(7,14)
    layer2_idx = range(14,24)
    layer3_idx = range(24,34)
    layer4_idx = range(34,43)
    layers_0 = []
    layers_1 = []
    layers_2 = []
    layers_3 = []
    layers_4 = []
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
    layer0 = nn.Sequential(*layers_0)
    layer1 = nn.Sequential(*layers_1)
    layer2 = nn.Sequential(*layers_2)
    layer3 = nn.Sequential(*layers_3)
    layer4 = nn.Sequential(*layers_4)
    return layer0,layer1,layer2,layer3,layer4

def init_weights(model, conv='kaiming', batchnorm='normal', linear='kaiming', lstm='kaiming'):

    for m in model.modules():
        if isinstance(m, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
            if conv == 'kaiming':
                initer.kaiming_normal_(m.weight)
            elif conv == 'xavier':
                initer.xavier_normal_(m.weight)
            else:
                raise ValueError("init type of conv error.\n")
            if m.bias is not None:
                initer.constant_(m.bias, 0)

        elif isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):#, BatchNorm1d, BatchNorm2d, BatchNorm3d)):
            if batchnorm == 'normal':
                initer.normal_(m.weight, 1.0, 0.02)
            elif batchnorm == 'constant':
                initer.constant_(m.weight, 1.0)
            else:
                raise ValueError("init type of batchnorm error.\n")
            initer.constant_(m.bias, 0.0)

        elif isinstance(m, nn.Linear):
            if linear == 'kaiming':
                initer.kaiming_normal_(m.weight)
            elif linear == 'xavier':
                initer.xavier_normal_(m.weight)
            else:
                raise ValueError("init type of linear error.\n")
            if m.bias is not None:
                initer.constant_(m.bias, 0)

        elif isinstance(m, nn.LSTM):
            for name, param in m.named_parameters():
                if 'weight' in name:
                    if lstm == 'kaiming':
                        initer.kaiming_normal_(param)
                    elif lstm == 'xavier':
                        initer.xavier_normal_(param)
                    else:
                        raise ValueError("init type of lstm error.\n")
                elif 'bias' in name:
                    initer.constant_(param, 0)



class FSSNet(nn.Module):
    def __init__(self, 
                 layers=50, 
                 classes=2, 
                 criterion=nn.CrossEntropyLoss(ignore_index=255),
                 pretrained=True, 
                 shot=1, 
                 ppm_scales=[60, 30, 15, 8], 
                 vgg=False, 
                 FPN=True,
                 # 新增：缺陷导向搜索模块
                 defect_prior=None,
                 enable_architecture_search=False,
                 search_constraints=None):
        super(FSSNet, self).__init__()
        assert layers in [50, 101, 152]
        print(ppm_scales)
        assert classes > 1
        from torch.nn import BatchNorm2d as BatchNorm
        
        # 参数
        self.criterion = criterion
        self.shot = shot
        self.vgg = vgg
        self.trip = nn.Parameter(torch.zeros(1))
        self.temperature = nn.Parameter(torch.tensor(0.07))

        # 缺陷导向搜索模块
        self.enable_architecture_search = enable_architecture_search
        self.defect_prior = defect_prior
        
        if enable_architecture_search:
            self.search_module = DefectOrientedSearchSpaceModule(
                defect_prior=defect_prior,
                constraints=search_constraints,
                num_classes=classes
            )
            # 采样初始架构
            architectures = self.search_module.sample_architecture(stage='coarse', num_samples=5)
            if architectures:
                self.current_arch = architectures[0]
                print(f"初始架构采样: {self.current_arch}")
            else:
                self.current_arch = None
                print("警告: 未能采样到符合约束的架构")
        else:
            self.search_module = None
            self.current_arch = None
        models.BatchNorm = BatchNorm
        # Backbone Related
        if self.vgg:
            print('INFO: Using VGG_16 bn')
            vgg_models.BatchNorm = BatchNorm
            vgg16 = vgg_models.vgg16_bn(pretrained=pretrained)
            print(vgg16)
            self.layer0, self.layer1, self.layer2, \
                self.layer3, self.layer4 = get_vgg16_layer(vgg16)
        else:
            print('INFO: Using ResNet {}'.format(layers))
            if layers == 50:
                resnet = models.resnet50(pretrained=pretrained)
            elif layers == 101:
                resnet = models.resnet101(pretrained=pretrained)
            else:
                resnet = models.resnet152(pretrained=pretrained)
            
            # 如果启用架构搜索，用自适应块包装
            if enable_architecture_search:
                self.layer0 = self._build_adaptive_backbone(resnet, defect_prior)
            else:
                self.layer0 = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu1, resnet.conv2, resnet.bn2, resnet.relu2,
                                            resnet.conv3, resnet.bn3, resnet.relu3, resnet.maxpool)
                
            self.layer1, self.layer2, self.layer3, self.layer4 = resnet.layer1, resnet.layer2, resnet.layer3, resnet.layer4
        # 如果启用架构搜索，替换部分层为自适应块
        if enable_architecture_search:
            self.layer1 = self._replace_with_adaptive_blocks(self.layer1, defect_prior)
            self.layer2 = self._replace_with_adaptive_blocks(self.layer2, defect_prior)
        # feature dimension
        reduce_dim = 256
        class_num =2

        
        
        # 如果启用架构搜索，动态调整维度
        if enable_architecture_search and self.current_arch:
            # 根据采样架构调整通道数
            backbone_channels = self.current_arch['backbone'].get('base_channels', 64)
            if isinstance(backbone_channels, list):
                backbone_channels = backbone_channels[0]
            # 调整下采样层的维度
            reduce_dim = min(backbone_channels * 2, 512)
        # query  下采样
        self.down = nn.Sequential(
            nn.Conv2d(512, reduce_dim, kernel_size=1, padding=0, bias=False),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=0.5)
        )
        self.down_s = nn.Sequential(
            nn.Conv2d(1024, reduce_dim, kernel_size=1, padding=0, bias=False),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=0.5)
        )
        
        # 如果启用架构搜索，添加缺陷导向的可选模块
        if enable_architecture_search:
            # 添加金字塔池化模块 - 注意：输入通道数需要与实际特征图通道数匹配
            # 对于ResNet50，layer1的输出通道数是256
            pyramid_in_channels = 256  # ResNet50的layer1输出通道数
            if self.vgg:
                pyramid_in_channels = 128  # VGG16 layer1输出通道数
            
            self.pyramid_pool = PyramidPoolingModule(pyramid_in_channels, reduce_dim)
            # 添加可选的多尺度融合路径
            if defect_prior == 'multi_scale':
                self.multi_scale_fusion = nn.Sequential(
                    nn.Conv2d(reduce_dim * 2, reduce_dim, kernel_size=3, padding=1),
                    nn.BatchNorm2d(reduce_dim),
                    nn.ReLU(inplace=True)
                )
        
        # support 下采样 - 使用自适应特征金字塔
        # 根据backbone类型确定通道数
        if self.vgg:
            c2_channels = 128  # VGG16 layer1输出
            c3_channels = 256  # VGG16 layer2输出
            c4_channels = 512  # VGG16 layer3输出
        else:
            if layers == 50:
                c2_channels = 256  # ResNet50 layer1输出
                c3_channels = 512  # ResNet50 layer2输出
                c4_channels = 1024  # ResNet50 layer3输出
            elif layers == 101:
                c2_channels = 256
                c3_channels = 512
                c4_channels = 1024
            else:  # 152
                c2_channels = 256
                c3_channels = 512
                c4_channels = 1024
        
        # 关键修改：如果启用了金字塔池化，c2的通道数会变成reduce_dim
        # 我们需要告诉特征金字塔使用正确的通道数
        if enable_architecture_search:
            # 使用金字塔池化后的通道数作为c2的输入通道
            c2_channels_for_fpn = reduce_dim  # 96，因为经过了金字塔池化
        else:
            c2_channels_for_fpn = c2_channels  # 原始的256
        
        # 创建自适应特征金字塔
        self.Tripletencoder = AdaptiveTripletencoder(
            c2_channels=c2_channels_for_fpn,
            c3_channels=c3_channels,
            c4_channels=c4_channels,
            output_channels=reduce_dim,
            FPN=FPN
        )
        
        # 添加一个通道调整层，用于将金字塔池化的输出调整到合适的通道数
        if enable_architecture_search:
            self.post_pyramid_adjust = nn.Sequential(
                nn.Conv2d(reduce_dim, reduce_dim, kernel_size=1, padding=0, bias=False),
                nn.BatchNorm2d(reduce_dim),
                nn.ReLU(inplace=True)
            )
        
        # 256 -> 256
        self.res1 = nn.Sequential(
            nn.Conv2d(reduce_dim, reduce_dim, kernel_size=1, padding=0, bias=False),
            nn.ReLU(inplace=True),
        )
        # 256 -> 256
        self.res2 = nn.Sequential(
            nn.Conv2d(reduce_dim, reduce_dim, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(reduce_dim, reduce_dim, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
        )
        # 256 -> 256
        self.res3 = nn.Sequential(
            nn.Conv2d(reduce_dim, reduce_dim, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(reduce_dim, reduce_dim, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
        )
        
        # 修改：使用自适应的ASPP模块
        # ASPP - 使用reduce_dim作为输入输出通道
        self.ASPP = create_adaptive_aspp(reduce_dim)
        # 移动到CUDA（如果需要）
        if torch.cuda.is_available():
            self.ASPP = self.ASPP.cuda()
            
        # GCN - 也需要适应reduce_dim
        self.GCN = g_GCN(reduce_dim, int(reduce_dim / 2))
        if torch.cuda.is_available():
            self.GCN = self.GCN.cuda()
        # 分类层 - 使用reduce_dim而不是硬编码的256
        self.cls = nn.Sequential(
            nn.Conv2d(reduce_dim, reduce_dim, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=0.1),
            nn.Conv2d(reduce_dim, classes, kernel_size=1)
        )
        # 这些层也需要适应reduce_dim
        self.int1 = nn.Sequential(
            nn.Conv2d(reduce_dim+1, reduce_dim, kernel_size=1, padding=0, bias=False),
            nn.ReLU(inplace=True))
        self.int2 = nn.Sequential(
            nn.Conv2d(reduce_dim+1, reduce_dim, kernel_size=1, padding=0, bias=False),
            nn.ReLU(inplace=True))
        self.int3 = nn.Sequential(
            nn.Conv2d(reduce_dim+1, reduce_dim, kernel_size=1, padding=0, bias=False),
            nn.ReLU(inplace=True))
        
        # 原型调制模块
        # 直接使用 reduce_dim 作为 NPM 的维度
        print(f'Debug: Using reduce_dim for NPM = {reduce_dim}')
        # 定义base_prototypes, 使用reduce_dim
        self.num_base = 8
        self.base_prototypes = nn.Parameter(torch.randn(self.num_base, reduce_dim))  # 60 base类示例
        # 定义NPM层, 全用reduce_dim
        self.npm_query_proj = nn.Linear(reduce_dim, reduce_dim)
        self.npm_key_proj = nn.Linear(reduce_dim, reduce_dim)
        self.npm_value_proj = nn.Linear(reduce_dim, reduce_dim)
        self.npm_fusion = nn.Linear(2 * reduce_dim, reduce_dim)
        

        
    def info_nce_loss(self, anchors, positives, negatives):
        """
        anchors: [batch, dim] - query前景 (z_qj)
        positives: [batch, dim] - support前景 (z_s)
        negatives: [batch * num_neg, dim] - 负样本池 (e.g., z 和 z_nom)
        """
        anchors = anchors.view(anchors.size(0), -1)   # [batch, dim]
        positives = positives.view(positives.size(0), -1)
        negatives = negatives.view(negatives.size(0), -1)  # [num_neg, dim]
        
        anchors = F.normalize(anchors, dim=1)
        positives = F.normalize(positives, dim=1)
        negatives = F.normalize(negatives, dim=1)
        
        pos_sim = torch.sum(anchors * positives, dim=1) / self.temperature  # [batch]
        neg_sim = torch.mm(anchors, negatives.t()) / self.temperature       # [batch, num_neg]
        
        logits = torch.cat([pos_sim.unsqueeze(1), neg_sim], dim=1)        # [batch, 1 + num_neg]
        labels = torch.zeros(logits.size(0), dtype=torch.long, device=logits.device)
        
        return F.cross_entropy(logits, labels)
    
    def _build_adaptive_backbone(self, resnet, defect_prior):
        """构建自适应骨干网络，融合缺陷导向模块"""
        layers = []
        # 第一层卷积
        if defect_prior and 'multi_scale' in defect_prior:
            # 添加多尺度卷积
            multi_scale_conv = nn.ModuleList([
                nn.Conv2d(3, 64, kernel_size=3, padding=1, stride=2),
                nn.Conv2d(3, 64, kernel_size=5, padding=2, stride=2),
                nn.Conv2d(3, 64, kernel_size=7, padding=3, stride=2)
            ])
            layers.append(MultiScaleConv(multi_scale_conv))
        else:
            layers.append(resnet.conv1)
            
        layers.extend([resnet.bn1, resnet.relu1, resnet.conv2, resnet.bn2, resnet.relu2,
                       resnet.conv3, resnet.bn3, resnet.relu3, resnet.maxpool])
        return nn.Sequential(*layers)
    
    def _replace_with_adaptive_blocks(self, layer, defect_prior):
        """将标准块替换为自适应块"""
        if not self.enable_architecture_search or not defect_prior:
            return layer
        
        # 创建一个新的序列，包装原始层
        if isinstance(layer, nn.Sequential):
            new_layers = []
            for i, block in enumerate(layer):
                if i < len(layer) - 1:  # 不替换最后一个块，保持兼容性
                    new_layers.append(AdaptiveEncoderBlock(block, self.search_module, defect_prior))
                else:
                    new_layers.append(block)
            return nn.Sequential(*new_layers)
        return layer
    
    def update_architecture(self, performance_metric):
        """根据性能指标更新架构"""
        if self.enable_architecture_search and self.search_module:
            new_arch = self.search_module.evolve_architecture(performance_metric)
            if new_arch and new_arch != self.current_arch:
                print(f"更新架构，性能: {performance_metric:.4f}")
                self.current_arch = new_arch
                # 这里可以添加动态调整网络结构的逻辑
                return True
        return False
    
    def forward(self, x, s_x, nom, s_y, y=None):
        """ x : query   image  [b,3,473,473]            y: query mask [b,473,473]
           s_x: support image  [b,shot,3, 473,473]  s_y: support mask [b, shot, 473,473]
        """
        x_size = x.size()
        h, w = x_size[2], x_size[3]

        """ Get Query feature"""
        query_feat_0,query_feat_1,query_feat_2,query_feat_3 = self.query_encoder(x)
        nom_feat_0, nom_feat_1, nom_feat_2, nom_feat_3 = self.query_encoder(nom)

        """ Get Support feature"""
        foreground_feat_list_0,foreground_feat_list_1,foreground_feat_list_2,foreground_feat_list_3 ,mask_1= self.support_encoder(s_x, s_y)

        # n-shot,逐元素相加求均值
        supp_feat_0 = foreground_feat_list_0[0]
        if self.shot > 1:
            for i in range(1, len(foreground_feat_list_0)):
                supp_feat_0 += foreground_feat_list_0[i]
            supp_feat_0 /= len(foreground_feat_list_0)
        supp_feat_1 = foreground_feat_list_1[0]
        if self.shot > 1:
            for i in range(1, len(foreground_feat_list_1)):
                supp_feat_1 += foreground_feat_list_1[i]
            supp_feat_1 /= len(foreground_feat_list_1)
        supp_feat_2 = foreground_feat_list_2[0]
        if self.shot > 1:
            for i in range(1, len(foreground_feat_list_2)):
                supp_feat_2 += foreground_feat_list_2[i]
            supp_feat_2 /= len(foreground_feat_list_2)
        supp_feat_3 = foreground_feat_list_3[0]
        if self.shot > 1:
            for i in range(1, len(foreground_feat_list_3)):
                supp_feat_3 += foreground_feat_list_3[i]
            supp_feat_3 /= len(foreground_feat_list_3)

        # 如果启用架构搜索，应用金字塔池化
        if self.enable_architecture_search:
            # 应用金字塔池化
            query_feat_1 = self.pyramid_pool(query_feat_1)
            supp_feat_1 = self.pyramid_pool(supp_feat_1)
            nom_feat_1 = self.pyramid_pool(nom_feat_1)
            
            # 可选：应用后金字塔调整
            if hasattr(self, 'post_pyramid_adjust'):
                query_feat_1 = self.post_pyramid_adjust(query_feat_1)
                supp_feat_1 = self.post_pyramid_adjust(supp_feat_1)
                nom_feat_1 = self.post_pyramid_adjust(nom_feat_1)
        
        # 使用自适应特征金字塔处理特征
        supp_feat_1_fpn = self.Tripletencoder(supp_feat_1, supp_feat_2, supp_feat_3)
        query_feat_1_fpn = self.Tripletencoder(query_feat_1, query_feat_2, query_feat_3)
        nom_feat_1_fpn = self.Tripletencoder(nom_feat_1, nom_feat_2, nom_feat_3)

        feat_1 = self.GCN(supp_feat_1_fpn, query_feat_1_fpn)
        feat_2 = self.GCN(nom_feat_1_fpn, query_feat_1_fpn)

        corr_a1 = similarity(supp_feat_1_fpn, query_feat_1_fpn)
        corr_a2 = similarity(nom_feat_1_fpn, query_feat_1_fpn)
        
        out_1= self.cls_f(feat_1,w,h)
        out_2 = self.cls_f(feat_2, w, h)

        out =out_1-out_2
        out1=torch.cat((corr_a1,corr_a2),1)
        out =out + (self.trip * out1)
        out_mask2 = out.max(1)[1]
        out_mask2=out_mask2.unsqueeze(1)
        out_mask3=1-out_mask2
        out = F.interpolate(out, size=(h, w), mode='bilinear', align_corners=True)
        out_mask =out.max(1)[1]
        
        # #####################
        h, w = query_feat_1.shape[-2:][0], query_feat_1.shape[-2:][1]

        area_s = F.avg_pool2d(mask_1, supp_feat_1.shape[-2:]) * h * w + 0.0005
        z_s = F.avg_pool2d(input=supp_feat_1,
                         kernel_size=supp_feat_1.shape[-2:]) * h * w / area_s

        out_mask_flt = out_mask3.float()
        out_mask_flt_qj = out_mask2.float()

        area = F.avg_pool2d(out_mask_flt, query_feat_1.shape[-2:]) * h * w + 0.0005
        area_qj = F.avg_pool2d(out_mask_flt_qj, query_feat_1.shape[-2:]) * h * w + 0.0005

        z = out_mask_flt * query_feat_1
        z_qj = out_mask_flt_qj * query_feat_1

        z = F.avg_pool2d(input=z,
                         kernel_size=query_feat_1.shape[-2:]) * h * w / area
        z_qj = F.avg_pool2d(input=z_qj,
                         kernel_size=query_feat_1.shape[-2:]) * h * w / area_qj
        z_nom = F.avg_pool2d(input=nom_feat_1,
                         kernel_size=nom_feat_1.shape[-2:])

        if self.training:
            # 展平原型向量（修复4D问题）
            z_s = z_s.squeeze(-1).squeeze(-1)    # [batch, 256]
            z = z.squeeze(-1).squeeze(-1)        # [batch, 256]
            z_qj = z_qj.squeeze(-1).squeeze(-1)  # [batch, 256]
            z_nom = z_nom.squeeze(-1).squeeze(-1)  # [batch, 256]

            # NPM调制z_s（利用base_prototypes）
            Q = self.npm_query_proj(z_s)  # [batch, 256]
            K = self.npm_key_proj(self.base_prototypes)  # [M, 256]
            V = self.npm_value_proj(self.base_prototypes)  # [M, 256]
            
            attn_scores = torch.matmul(Q, K.transpose(0, 1)) / math.sqrt(256)  # [batch, M]
            attn = F.softmax(attn_scores, dim=-1)
            reconstructed = torch.matmul(attn, V)  # [batch, 256]
            
            fused = torch.cat([z_s, reconstructed], dim=1)  # [batch, 512]
            modulated_z_s = self.npm_fusion(fused)  # [batch, 256]

            # 原aux损失（用modulated_z_s替换z_s）
            aux_loss = embedding_distance(z, z_nom)
            aux_loss2 = embedding_distance(z_qj, modulated_z_s)  # 用调制后原型
            # aux_loss2 = embedding_distance(z_qj, z_s)
            # 对比损失（用modulated_z_s作为positives）
            negatives = torch.cat([z, z_nom], dim=0)  # [2*batch, 256]
            contrastive_loss = self.info_nce_loss(z_qj, modulated_z_s, negatives)

            main_loss = self.criterion(out, y.long())

            loss = main_loss + 0.2 * (aux_loss + aux_loss2)# + 0.1 * contrastive_loss  # 权重可调

            # 如果启用架构搜索，计算架构性能并更新
            if self.enable_architecture_search:
                # 使用验证性能作为反馈（这里简化，实际应在验证集上计算）
                performance = 1.0 / (main_loss.item() + 1e-8)
                self.update_architecture(performance)
                
            return out_mask, loss
        else:
            return out  # [b,2,473,473]

    def cls_f(self,query_feat_x,w,h):
        # query_feat_x = self.res4(query_feat_x)
        query_feat_x = self.res1(query_feat_x) + query_feat_x # [b,256,60,60]
        query_feat_x = self.res2(query_feat_x) + query_feat_x  # [b,256,60,60]
        query_feat_x = self.res3(query_feat_x) + query_feat_x  # [b,256,60,60]
        
        # 如果启用架构搜索，添加额外处理
        if self.enable_architecture_search:
            # 应用异常注意力机制
            if hasattr(self.search_module, 'defect_prior') and self.search_module.defect_prior and 'anomaly' in self.search_module.defect_prior:
                anomaly_attention = AnomalyAttentionBlock(
                    query_feat_x.shape[1], query_feat_x.shape[1]
                )
                query_feat_x = anomaly_attention(query_feat_x)
        
        query_feat_x = self.ASPP(query_feat_x) # [b,reduce_dim,60,60]
        out = self.cls(query_feat_x)#[b,classes,60,60]
        """Output Part"""
        return  out

    def query_encoder(self, x):

        query_feat_0 = self.layer0(x)  # [64,100,100]
        query_feat_1 = self.layer1(query_feat_0)  # [128,50,50]
        query_feat_2 = self.layer2(query_feat_1)  # [256,13,13]
        query_feat_3 = self.layer3(query_feat_2)  # [512,13,13]

        if self.vgg:
            query_feat_3 = F.interpolate(query_feat_3, size=(query_feat_2.size(2), query_feat_2.size(3)),
                                         mode='bilinear', align_corners=True)

        return query_feat_0,query_feat_1,query_feat_2,query_feat_3

    def support_encoder(self, s_x, s_y):
        mask_list = []  # [shot,b,1,473,473]
        foreground_feat_list_0 = []
        foreground_feat_list_1 = []
        foreground_feat_list_2 = []
        foreground_feat_list_3 = []

        # background_feat_list = []
        for i in range(self.shot):
            mask = (s_y[:, i, :, :] == 1).float().unsqueeze(1)
            mask_list.append(mask)

            supp_feat_0 = self.layer0(s_x[:, i, :, :, :])
            supp_feat_1 = self.layer1(supp_feat_0)
            supp_feat_2 = self.layer2(supp_feat_1)
            supp_feat_3 = self.layer3(supp_feat_2)
            mask_0 = F.interpolate(mask, size=(supp_feat_0.size(2), supp_feat_0.size(3)), mode='bilinear',
                                 align_corners=True)
            mask_1 = F.interpolate(mask, size=(supp_feat_1.size(2), supp_feat_1.size(3)), mode='bilinear',
                                 align_corners=True)
            mask_2 = F.interpolate(mask, size=(supp_feat_2.size(2), supp_feat_2.size(3)), mode='bilinear',
                                 align_corners=True)
            mask_3 = F.interpolate(mask, size=(supp_feat_3.size(2), supp_feat_3.size(3)), mode='bilinear',
                                 align_corners=True)

            if self.vgg:
                supp_feat_3 = F.interpolate(supp_feat_3, size=(supp_feat_2.size(2), supp_feat_2.size(3)),
                                            mode='bilinear', align_corners=True)

            # supp_feat = torch.cat([supp_feat_2, supp_feat_3], dim=1)
            # supp_feat = self.down_supp(supp_feat)
            supp_feat_0 = supp_feat_0 * mask_0
            supp_feat_1 = supp_feat_1 * mask_1
            supp_feat_2 = supp_feat_2 * mask_2
            supp_feat_3 = supp_feat_3 * mask_3
            # supp_feat_1 = torch.cat((supp_feat_1,supp_feat_0),dim=1)
            # supp_feat_1 = self.down_supp(supp_feat_1)
            foreground_feat_list_0.append(supp_feat_0)
            foreground_feat_list_1.append(supp_feat_1)
            foreground_feat_list_2.append(supp_feat_2)
            foreground_feat_list_3.append(supp_feat_3)

            # background_feat_list.append(back_feat)

        return foreground_feat_list_0,foreground_feat_list_1,foreground_feat_list_2,foreground_feat_list_3, mask_1

class MultiScaleConv(nn.Module):
    """多尺度卷积，用于处理多尺度缺陷"""
    def __init__(self, conv_layers):
        super().__init__()
        self.conv_layers = nn.ModuleList(conv_layers)
        self.fusion = nn.Conv2d(len(conv_layers) * conv_layers[0].out_channels, 
                               conv_layers[0].out_channels, kernel_size=1)
        
    def forward(self, x):
        outputs = []
        for conv in self.conv_layers:
            outputs.append(conv(x))
        return self.fusion(torch.cat(outputs, dim=1))

