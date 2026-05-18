# ---------------------------------------------------------------
# DEOGFormer: Dual-branch Edge-Optimized Global Former
# for real-time panoramic tunnel semantic segmentation.
# Backbone based on SegFormer (NVIDIA) and training pipeline
# adapted from https://github.com/bubbliiiing/segformer-pytorch
# ---------------------------------------------------------------
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import mit_b0, mit_b1, mit_b2, mit_b3, mit_b4, mit_b5


def autopad(k, p=None, d=1):
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]
    return p


class Conv(nn.Module):
    default_act = nn.SiLU()

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


def kernel_size(in_channel):
    k = int((math.log2(in_channel) + 1) // 2)
    return k + 1 if k % 2 == 0 else k


######################################## EFGB start ########################################


class SobelConv(nn.Module):
    def __init__(self, channel):
        super().__init__()
        sobel = np.array([[1, 2, 1], [0, 0, 0], [-1, -2, -1]])
        sobel_kernel_y = torch.tensor(sobel, dtype=torch.float32).unsqueeze(0).expand(channel, 1, 1, 3, 3)
        sobel_kernel_x = torch.tensor(sobel.T, dtype=torch.float32).unsqueeze(0).expand(channel, 1, 1, 3, 3)

        self.sobel_kernel_x_conv3d = nn.Conv3d(channel, channel, kernel_size=3, padding=1, groups=channel, bias=False)
        self.sobel_kernel_y_conv3d = nn.Conv3d(channel, channel, kernel_size=3, padding=1, groups=channel, bias=False)

        self.sobel_kernel_x_conv3d.weight.data = sobel_kernel_x.clone()
        self.sobel_kernel_y_conv3d.weight.data = sobel_kernel_y.clone()
        self.sobel_kernel_x_conv3d.requires_grad = False
        self.sobel_kernel_y_conv3d.requires_grad = False

    def forward(self, x):
        return (self.sobel_kernel_x_conv3d(x[:, :, None, :, :]) + self.sobel_kernel_y_conv3d(x[:, :, None, :, :]))[:, :, 0]


class EFGB(nn.Module):
    """Edge Feature Guided Branch (EFGB)."""

    def __init__(self, inc, ouc):
        super().__init__()
        self.sc = SobelConv(inc)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv_1x1 = Conv(inc, ouc)

    def forward(self, x):
        x = self.maxpool(self.sc(x))
        return self.conv_1x1(x)


######################################## EFGB end ########################################


######################################## CCFASFM start ########################################


class CCFASFM(nn.Module):
    """Cross-Channel Feature Adaptive Screening Fusion Module (CCFASFM)."""

    def __init__(self, in_channels):
        super().__init__()
        self.k = kernel_size(in_channels)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.channel_conv = nn.Conv1d(1, 1, kernel_size=self.k, padding=self.k // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, edge_feat, main_feat):
        x = torch.cat([edge_feat, main_feat], dim=1)
        b, c, _, _ = x.size()
        avg = self.avg_pool(x).view(b, 1, c)
        max_ = self.max_pool(x).view(b, 1, c)
        attn = self.sigmoid(self.channel_conv(avg + max_)).view(b, c, 1, 1)
        return x * attn


######################################## CCFASFM end ########################################


######################################## MLAF start ########################################


class ChannelAttention(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.k = kernel_size(in_channels)
        self.channel_conv1 = nn.Conv1d(8, 1, kernel_size=self.k, padding=self.k // 2)
        self.channel_conv2 = nn.Conv1d(8, 1, kernel_size=self.k, padding=self.k // 2)
        self.channel_conv3 = nn.Conv1d(8, 1, kernel_size=self.k, padding=self.k // 2)
        self.channel_conv4 = nn.Conv1d(8, 1, kernel_size=self.k, padding=self.k // 2)
        self.softmax = nn.Softmax(dim=0)

    def forward(self, t1, t2, t3, t4):
        channel_pool = torch.cat([
            self.avg_pool(t1), self.max_pool(t1),
            self.avg_pool(t2), self.max_pool(t2),
            self.avg_pool(t3), self.max_pool(t3),
            self.avg_pool(t4), self.max_pool(t4),
        ], dim=2).squeeze(-1).transpose(1, 2)
        t1_channel_attention = self.channel_conv1(channel_pool)
        t2_channel_attention = self.channel_conv2(channel_pool)
        t3_channel_attention = self.channel_conv3(channel_pool)
        t4_channel_attention = self.channel_conv4(channel_pool)
        channel_stack = torch.stack(
            [t1_channel_attention, t2_channel_attention, t3_channel_attention, t4_channel_attention], dim=0
        )
        return self.softmax(channel_stack).transpose(-1, -2).unsqueeze(-1)


class SpatialAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.spatial_conv1 = nn.Conv2d(8, 1, kernel_size=7, padding=3)
        self.spatial_conv2 = nn.Conv2d(8, 1, kernel_size=7, padding=3)
        self.spatial_conv3 = nn.Conv2d(8, 1, kernel_size=7, padding=3)
        self.spatial_conv4 = nn.Conv2d(8, 1, kernel_size=7, padding=3)
        self.softmax = nn.Softmax(dim=0)

    def forward(self, t1, t2, t3, t4):
        spatial_pool = torch.cat([
            torch.mean(t1, dim=1, keepdim=True), torch.max(t1, dim=1, keepdim=True)[0],
            torch.mean(t2, dim=1, keepdim=True), torch.max(t2, dim=1, keepdim=True)[0],
            torch.mean(t3, dim=1, keepdim=True), torch.max(t3, dim=1, keepdim=True)[0],
            torch.mean(t4, dim=1, keepdim=True), torch.max(t4, dim=1, keepdim=True)[0],
        ], dim=1)
        t1_spatial_attention = self.spatial_conv1(spatial_pool)
        t2_spatial_attention = self.spatial_conv2(spatial_pool)
        t3_spatial_attention = self.spatial_conv3(spatial_pool)
        t4_spatial_attention = self.spatial_conv4(spatial_pool)
        spatial_stack = torch.stack(
            [t1_spatial_attention, t2_spatial_attention, t3_spatial_attention, t4_spatial_attention], dim=0
        )
        return self.softmax(spatial_stack)


class MLAF(nn.Module):
    """Multi-Level Attention Fusion Decoder (MLAF)."""

    def __init__(self, in_channels):
        super().__init__()
        self.channel_attention = ChannelAttention(in_channels)
        self.spatial_attention = SpatialAttention()

    def forward(self, t1, t2, t3, t4):
        channel_stack = self.channel_attention(t1, t2, t3, t4)
        spatial_stack = self.spatial_attention(t1, t2, t3, t4)
        stack_attention = channel_stack + spatial_stack + 1
        return (
            stack_attention[0] * t1
            + stack_attention[1] * t2
            + stack_attention[2] * t3
            + stack_attention[3] * t4
        )


######################################## MLAF end ########################################


class MLP(nn.Module):
    def __init__(self, input_dim=2048, embed_dim=768):
        super().__init__()
        self.proj = nn.Linear(input_dim, embed_dim)

    def forward(self, x):
        x = x.flatten(2).transpose(1, 2)
        return self.proj(x)


class ConvModule(nn.Module):
    def __init__(self, c1, c2, k=1, s=1, p=0, g=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, p, groups=g, bias=False)
        self.bn = nn.BatchNorm2d(c2, eps=0.001, momentum=0.03)
        self.act = nn.ReLU() if act is True else (act if isinstance(act, nn.Module) else nn.Identity())

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class DEOGFormerHead(nn.Module):
    """Decode head of DEOGFormer with EFGB, CCFASFM and MLAF."""

    def __init__(self, num_classes=20, in_channels=(32, 64, 160, 256), embedding_dim=768, dropout_ratio=0.1):
        super().__init__()
        c1_in_channels, c2_in_channels, c3_in_channels, c4_in_channels = in_channels

        self.linear_c4 = MLP(input_dim=c4_in_channels, embed_dim=embedding_dim)
        self.linear_c3 = MLP(input_dim=c3_in_channels, embed_dim=embedding_dim)
        self.linear_c2 = MLP(input_dim=c2_in_channels, embed_dim=embedding_dim)
        self.linear_c1 = MLP(input_dim=c1_in_channels, embed_dim=embedding_dim)

        self.linear_pred = nn.Conv2d(embedding_dim * 2, num_classes, kernel_size=1)
        self.dropout = nn.Dropout2d(dropout_ratio)

        self.mlaf = MLAF(embedding_dim * 2)
        self.efgb = EFGB(c1_in_channels, embedding_dim)
        self.ccfasfm = CCFASFM(embedding_dim * 2)

    def forward(self, inputs):
        c1, c2, c3, c4 = inputs
        n, _, h, w = c4.shape
        c1_size = c1.size()[2:]

        edge = self.efgb(c1)

        _c4 = self.linear_c4(c4).permute(0, 2, 1).reshape(n, -1, c4.shape[2], c4.shape[3])
        _c4 = self.ccfasfm(
            F.interpolate(edge, size=_c4.size()[2:], mode='bilinear', align_corners=False),
            _c4,
        )
        _c4 = F.interpolate(_c4, size=c1_size, mode='bilinear', align_corners=False)

        _c3 = self.linear_c3(c3).permute(0, 2, 1).reshape(n, -1, c3.shape[2], c3.shape[3])
        _c3 = self.ccfasfm(
            F.interpolate(edge, size=_c3.size()[2:], mode='bilinear', align_corners=False),
            _c3,
        )
        _c3 = F.interpolate(_c3, size=c1_size, mode='bilinear', align_corners=False)

        _c2 = self.linear_c2(c2).permute(0, 2, 1).reshape(n, -1, c2.shape[2], c2.shape[3])
        _c2 = self.ccfasfm(
            F.interpolate(edge, size=_c2.size()[2:], mode='bilinear', align_corners=False),
            _c2,
        )
        _c2 = F.interpolate(_c2, size=c1_size, mode='bilinear', align_corners=False)

        _c1 = self.linear_c1(c1).permute(0, 2, 1).reshape(n, -1, c1.shape[2], c1.shape[3])
        _c1 = self.ccfasfm(
            F.interpolate(edge, size=_c1.size()[2:], mode='bilinear', align_corners=False),
            _c1,
        )

        _c = self.mlaf(_c4, _c3, _c2, _c1)
        x = self.dropout(_c)
        return self.linear_pred(x)


class DEOGFormer(nn.Module):
    """Dual-branch Edge-Optimized Global Former (DEOGFormer)."""

    def __init__(self, num_classes=21, phi='b0', pretrained=False):
        super().__init__()
        self.in_channels = {
            'b0': [32, 64, 160, 256], 'b1': [64, 128, 320, 512], 'b2': [64, 128, 320, 512],
            'b3': [64, 128, 320, 512], 'b4': [64, 128, 320, 512], 'b5': [64, 128, 320, 512],
        }[phi]
        self.backbone = {
            'b0': mit_b0, 'b1': mit_b1, 'b2': mit_b2,
            'b3': mit_b3, 'b4': mit_b4, 'b5': mit_b5,
        }[phi](pretrained)
        self.embedding_dim = {
            'b0': 256, 'b1': 256, 'b2': 768,
            'b3': 768, 'b4': 768, 'b5': 768,
        }[phi]
        self.decode_head = DEOGFormerHead(num_classes, self.in_channels, self.embedding_dim)

    def forward(self, inputs):
        h, w = inputs.size(2), inputs.size(3)
        x = self.backbone.forward(inputs)
        x = self.decode_head.forward(x)
        return F.interpolate(x, size=(h, w), mode='bilinear', align_corners=True)
