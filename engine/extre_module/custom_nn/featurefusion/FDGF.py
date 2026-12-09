
import torch
import torch.nn as nn
import torch.nn.functional as F

from engine.extre_module.custom_nn.downsample.WSGD import HaarDWT2d, HaarIDWT2d
from engine.extre_module.custom_nn.upsample.DySample import DySample

__all__ = ['FDGF_TopDown', 'FDGF_BottomUp']


class FDGF_TopDown(nn.Module):

    def __init__(self, channels, mid_channels=None):
        super().__init__()
        mid_channels = mid_channels or channels // 2
        self.dwt = HaarDWT2d(channels)
        self.idwt = HaarIDWT2d(channels)
        self.f_low = nn.Sequential(nn.Conv2d(channels, mid_channels, 1, bias=False),
                                   nn.BatchNorm2d(mid_channels))
        self.f_high = nn.Sequential(nn.Conv2d(channels, mid_channels, 1, bias=False),
                                    nn.BatchNorm2d(mid_channels))
        self.up_gate = nn.Sequential(nn.Conv2d(mid_channels, channels, 1, bias=False),
                                     nn.BatchNorm2d(channels))
        self.upsample = DySample(channels, scale=2, style='lp', groups=4, dyscope=True)

    def forward(self, feat_low, feat_high):
        H, W = feat_low.shape[-2:]
        if H % 2 or W % 2:
            feat_low = F.pad(feat_low, (0, W % 2, 0, H % 2), mode='replicate')
        ll, lh, hl, hh = self.dwt(feat_low)

        sem = feat_high
        if sem.shape[-2:] != ll.shape[-2:]:
            sem = F.interpolate(sem, size=ll.shape[-2:], mode='bilinear', align_corners=False)

        sim = torch.sigmoid(self.up_gate(self.f_low(ll) * self.f_high(sem)))
        ll_g = (1.0 - sim) * ll + sim * sem

        low_refined = self.idwt(ll_g, lh, hl, hh)[:, :, :H, :W]
        up_high = self.upsample(feat_high)
        if up_high.shape[-2:] != low_refined.shape[-2:]:
            up_high = F.interpolate(up_high, size=low_refined.shape[-2:],
                                    mode='bilinear', align_corners=False)
        return torch.cat([up_high, low_refined], dim=1)


class FDGF_BottomUp(nn.Module):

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
        if H % 2 or W % 2:
            x = F.pad(x, (0, W % 2, 0, H % 2), mode='replicate')
        ll, lh, hl, hh = self.dwt(x)

        z = self.trunk(torch.cat([F.adaptive_avg_pool2d(ll, 1),
                                  F.adaptive_avg_pool2d(feat_high, 1)], dim=1))
        gated = [sb * torch.sigmoid(head(z)) for head, sb in zip(self.heads, (lh, hl, hh))]

        low_refined = self.idwt(ll, *gated)[:, :, :H, :W]
        return torch.cat([low_refined, feat_high], dim=1)


if __name__ == '__main__':
    GREEN, RESET = "\033[92m", "\033[0m"
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

    td = FDGF_TopDown(256).to(device)
    bu = FDGF_BottomUp(256).to(device)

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
