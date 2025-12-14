# cbam_fpn_backbone.py
import torch
import torch.nn as nn

from detectron2.modeling import BACKBONE_REGISTRY, Backbone
from detectron2.modeling.backbone import build_resnet_backbone
from detectron2.modeling.backbone.fpn import FPN
from detectron2.layers import ShapeSpec


# -------------------------
# CBAM implementation
# -------------------------
class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        mid = max(channels // reduction, 1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, mid, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, channels, 1, bias=False),
        )
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.mlp(self.avg_pool(x))
        max_out = self.mlp(self.max_pool(x))
        return self.sigmoid(avg_out + max_out)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x_cat = torch.cat([avg_out, max_out], dim=1)
        return self.sigmoid(self.conv(x_cat))


class CBAM(nn.Module):
    def __init__(self, channels, reduction=16, sa_kernel=7):
        super().__init__()
        self.ca = ChannelAttention(channels, reduction=reduction)
        self.sa = SpatialAttention(kernel_size=sa_kernel)

    def forward(self, x):
        x = x * self.ca(x)
        x = x * self.sa(x)
        return x


# -------------------------
# Wrap a backbone and inject CBAM at feature outputs
# -------------------------
class ResNetWithCBAM(Backbone):
    """
    Wrap detectron2 ResNet backbone and apply CBAM on res2-res5 feature maps.
    """
    def __init__(self, resnet_backbone: Backbone, feature_channels: dict):
        super().__init__()
        self.resnet = resnet_backbone
        self.cbam = nn.ModuleDict({
            k: CBAM(c) for k, c in feature_channels.items()
        })

        # expose output shapes for downstream (FPN needs this)
        self._out_features = self.resnet._out_features
        self._out_feature_strides = self.resnet._out_feature_strides
        self._out_feature_channels = self.resnet._out_feature_channels

    def forward(self, x):
        feats = self.resnet(x)  # dict: {"res2","res3","res4","res5"}
        for k in feats.keys():
            feats[k] = self.cbam[k](feats[k])
        return feats

    def output_shape(self):
        return self.resnet.output_shape()


@BACKBONE_REGISTRY.register()
def build_resnet_fpn_cbam_backbone(cfg, input_shape: ShapeSpec):
    """
    Build ResNet/ResNeXt backbone -> CBAM -> FPN, with NO P6 (only p2~p5).
    """
    # 1) build standard resnet backbone (outputs res2..res5)
    resnet = build_resnet_backbone(cfg, input_shape)

    # 2) wrap with CBAM at res2..res5
    # detectron2 resnet channels are available from output_shape()
    shapes = resnet.output_shape()
    feature_channels = {k: shapes[k].channels for k in cfg.MODEL.FPN.IN_FEATURES}
    resnet_cbam = ResNetWithCBAM(resnet, feature_channels)

    # 3) build FPN with top_block=None => no P6
    fpn = FPN(
        bottom_up=resnet_cbam,
        in_features=cfg.MODEL.FPN.IN_FEATURES,      # ["res2","res3","res4","res5"]
        out_channels=cfg.MODEL.FPN.OUT_CHANNELS,
        norm=cfg.MODEL.FPN.NORM,
        fuse_type=cfg.MODEL.FPN.FUSE_TYPE,
        top_block=None,  # 关键：去掉 LastLevelMaxPool => 不再产生 p6
    )
    return fpn
