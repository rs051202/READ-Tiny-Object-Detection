'''
SFP-DEIM 自研模块 2/3：FDGF (Frequency-Decoupled Gated Fusion) 频率解耦门控融合
=====================================================================================
融合来源（本项目模块库）:
    1. mokuai/010 高低频分解块 (CVPR 2024)                       -> DWT/IDWT 高低频解耦-重构范式
       论文: Bracketing Image Restoration and Enhancement with High-Low Frequency
             Decomposition (CVPR 2024)
    2. mokuai/035 PagFM (CVPR 2023)                              -> 像素级语义相似度门控 (PIDNet)
       论文: PIDNet: A Real-time Semantic Segmentation Network Inspired by PID
             Controllers (CVPR 2023)
    3. engine/extre_module/custom_nn/upsample/DySample.py (ICCV 2023) -> 内容感知动态上采样
       论文: Learning to Upsample by Learning to Sample (ICCV 2023)

核心机制（区别于三个来源的融合创新点）:
    FPN/PAN 的 concat 融合对全频段一视同仁: 自顶向下时高层低频语义会稀释低层高频细节,
    背景低频杂波被双份放大; 自底向上时低层噪声会随高频一起上行。
    FDGF 在小波域实施 "非对称门控":
      * 自顶向下 (FDGF_TopDown): 低层特征 DWT 解耦 -> 仅低频体 LL 接受 PagFM 式语义一致性
        门控(与高层语义逐像素校准, 抑制背景杂波), 三个高频子带零门控直通(细节保真),
        IDWT 重构; 高层特征经 DySample 内容感知上采样后与之 concat。
        [巧合优势: LL 分辨率恰与高层特征一致, 门控在粗分辨率进行, 计算近乎免费]
      * 自底向上 (FDGF_BottomUp): 方向相反 —— 高频子带接受通道级门控(抑制噪声上行),
        低频体直通(语义无损)。
    两个方向的门控对象/方向相反, 构成 "频率解耦的非对称融合拓扑", 三个来源模块均无此机制。

接口(输出即 concat 后的 2C 通道张量, 直接送入 RepNCSPELAN4 融合块, 不改动原融合块):
    FDGF_TopDown(channels):  (feat_low [B,C,2H,2W], feat_high [B,C,H,W]) -> [B,2C,2H,2W]
    FDGF_BottomUp(channels): (feat_low_ds [B,C,H,W], feat_high [B,C,H,W]) -> [B,2C,H,W]
依赖: 仅 PyTorch (DWT/IDWT 复用 WSGD 的固定权重卷积实现)
'''

import torch
import torch.nn as nn
import torch.nn.functional as F

from engine.extre_module.custom_nn.downsample.WSGD import HaarDWT2d, HaarIDWT2d
from engine.extre_module.custom_nn.upsample.DySample import DySample

__all__ = ['FDGF_TopDown', 'FDGF_BottomUp']


class FDGF_TopDown(nn.Module):
    """自顶向下融合: 低频受语义门控、高频直通; 高层特征 DySample 上采样后 concat。

    Args:
        channels: 输入/输出通道 C (低层与高层同通道, HybridEncoder 中均为 hidden_dim)
        mid_channels: PagFM 式门控的嵌入维度, 默认 C//2
    """

    def __init__(self, channels, mid_channels=None):
        super().__init__()
        mid_channels = mid_channels or channels // 2
        self.dwt = HaarDWT2d(channels)
        self.idwt = HaarIDWT2d(channels)
        # PagFM(CVPR2023) 核心: 两路嵌入的逐像素相似度 -> 门控图 (with_channel=True 形式)
        self.f_low = nn.Sequential(nn.Conv2d(channels, mid_channels, 1, bias=False),
                                   nn.BatchNorm2d(mid_channels))
        self.f_high = nn.Sequential(nn.Conv2d(channels, mid_channels, 1, bias=False),
                                    nn.BatchNorm2d(mid_channels))
        self.up_gate = nn.Sequential(nn.Conv2d(mid_channels, channels, 1, bias=False),
                                     nn.BatchNorm2d(channels))
        self.upsample = DySample(channels, scale=2, style='lp', groups=4, dyscope=True)

    def forward(self, feat_low, feat_high):
        H, W = feat_low.shape[-2:]
        if H % 2 or W % 2:  # 多尺度训练兜底
            feat_low = F.pad(feat_low, (0, W % 2, 0, H % 2), mode='replicate')
        ll, lh, hl, hh = self.dwt(feat_low)

        sem = feat_high
        if sem.shape[-2:] != ll.shape[-2:]:
            sem = F.interpolate(sem, size=ll.shape[-2:], mode='bilinear', align_corners=False)

        # 语义一致性门控: 仅作用于低频体 (sim 高 -> 采纳高层语义, sim 低 -> 保留低层低频)
        sim = torch.sigmoid(self.up_gate(self.f_low(ll) * self.f_high(sem)))
        ll_g = (1.0 - sim) * ll + sim * sem

        low_refined = self.idwt(ll_g, lh, hl, hh)[:, :, :H, :W]      # 高频零损耗重构
        up_high = self.upsample(feat_high)
        if up_high.shape[-2:] != low_refined.shape[-2:]:
            up_high = F.interpolate(up_high, size=low_refined.shape[-2:],
                                    mode='bilinear', align_corners=False)
        # 保持与原 HybridEncoder concat([upsample_feat, feat_low]) 一致的通道顺序
        return torch.cat([up_high, low_refined], dim=1)


class FDGF_BottomUp(nn.Module):
    """自底向上融合: 高频子带受通道门控(抑噪声上行)、低频直通; 与高层特征 concat。

    Args:
        channels: 输入/输出通道 C
        reduction: 门控 MLP 压缩率
        gate_bias: 门控偏置初值 (sigmoid(2)=0.88, 初始近恒等, 训练中自适应收紧)
    """

    def __init__(self, channels, reduction=8, gate_bias=2.0):
        super().__init__()
        self.dwt = HaarDWT2d(channels)
        self.idwt = HaarIDWT2d(channels)
        hidden = max(channels // reduction, 16)
        self.trunk = nn.Sequential(nn.Conv2d(channels * 2, hidden, 1, bias=False),
                                   nn.SiLU(inplace=True))
        self.heads = nn.ModuleList([nn.Conv2d(hidden, channels, 1, bias=True) for _ in range(3)])
        for head in self.heads:
            nn.init.zeros_(head.weight)
            nn.init.constant_(head.bias, gate_bias)

    def forward(self, feat_low_ds, feat_high):
        H, W = feat_low_ds.shape[-2:]
        x = feat_low_ds
        if H % 2 or W % 2:  # S5 层在 608/672 等输入下为奇数尺寸, 必须兜底
            x = F.pad(x, (0, W % 2, 0, H % 2), mode='replicate')
        ll, lh, hl, hh = self.dwt(x)

        z = self.trunk(torch.cat([F.adaptive_avg_pool2d(ll, 1),
                                  F.adaptive_avg_pool2d(feat_high, 1)], dim=1))
        gated = [sb * torch.sigmoid(head(z)) for head, sb in zip(self.heads, (lh, hl, hh))]

        low_refined = self.idwt(ll, *gated)[:, :, :H, :W]
        # 保持与原 HybridEncoder concat([downsample_feat, feat_height]) 一致的通道顺序
        return torch.cat([low_refined, feat_high], dim=1)


if __name__ == '__main__':
    GREEN, RESET = "\033[92m", "\033[0m"
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

    td = FDGF_TopDown(256).to(device)
    bu = FDGF_BottomUp(256).to(device)

    # 640 输入 (S4->S3 / S5->S4) 与 608 奇数输入 (S5=19) 双重检验
    for low_hw, high_hw in [((80, 80), (40, 40)), ((40, 40), (20, 20)), ((38, 38), (19, 19))]:
        low = torch.randn(2, 256, *low_hw).to(device)
        high = torch.randn(2, 256, *high_hw).to(device)
        out = td(low, high)
        out.sum().backward()
        print(GREEN + f'TopDown  low:{low_hw} high:{high_hw} -> {tuple(out.shape)}' + RESET)
        td.zero_grad()

    for hw in [(40, 40), (20, 20), (19, 19)]:
        a = torch.randn(2, 256, *hw).to(device)
        b = torch.randn(2, 256, *hw).to(device)
        out = bu(a, b)
        out.sum().backward()
        print(GREEN + f'BottomUp {hw} -> {tuple(out.shape)}' + RESET)
        bu.zero_grad()

    print(GREEN + f'TopDown params: {sum(p.numel() for p in td.parameters()) / 1e6:.3f}M, '
                  f'BottomUp params: {sum(p.numel() for p in bu.parameters()) / 1e6:.3f}M' + RESET)
