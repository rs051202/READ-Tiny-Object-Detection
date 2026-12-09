
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from ..downsample.WSGD import HaarDWT2d
except ImportError:
    from engine.extre_module.custom_nn.downsample.WSGD import HaarDWT2d

__all__ = ['WDIP']


class ConvBNAct(nn.Module):
    def __init__(self, c1, c2, k=1, g=1):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, 1, k // 2, groups=g, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class WDIP(nn.Module):

    def __init__(self, p2_channels: int, hidden_dim: int, reduction: int = 8):
        super().__init__()
        self.dwt = HaarDWT2d(p2_channels)
        self.proj = ConvBNAct(4 * p2_channels, hidden_dim, 1)
        self.refine = ConvBNAct(hidden_dim, hidden_dim, 3, g=hidden_dim)
        mid = max(hidden_dim // reduction, 16)
        self.cgate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(2 * hidden_dim, mid, 1), nn.SiLU(inplace=True),
            nn.Conv2d(mid, hidden_dim, 1), nn.Sigmoid())
        self.sgate = nn.Sequential(
            nn.Conv2d(2 * hidden_dim, mid, 1), nn.SiLU(inplace=True),
            nn.Conv2d(mid, 1, 1), nn.Sigmoid())
        self.inject = nn.Conv2d(hidden_dim, hidden_dim, 1)
        nn.init.zeros_(self.inject.weight)
        nn.init.zeros_(self.inject.bias)

    def forward(self, s3: torch.Tensor, p2: torch.Tensor) -> torch.Tensor:
        ll, lh, hl, hh = self.dwt(p2)
        d = self.refine(self.proj(torch.cat([ll, lh, hl, hh], dim=1)))
        if d.shape[-2:] != s3.shape[-2:]:
            d = F.interpolate(d, size=s3.shape[-2:], mode='bilinear', align_corners=False)
        ctx = torch.cat([s3, d], dim=1)
        return s3 + self.cgate(ctx) * self.sgate(ctx) * self.inject(d)


if __name__ == '__main__':
    torch.manual_seed(0)
    p2_ch, hidden = 96, 256
    m = WDIP(p2_ch, hidden)
    for size in [(80, 80), (60, 60), (100, 100)]:
        s3 = torch.randn(2, hidden, *size)
        p2 = torch.randn(2, p2_ch, size[0] * 2, size[1] * 2)
        out = m(s3, p2)
        assert out.shape == s3.shape
        err = (out - s3).abs().max().item()
        print(f'WDIP s3{tuple(s3.shape)} + p2{tuple(p2.shape)} -> {tuple(out.shape)}  init_err={err:.2e}')
    out.sum().backward()
    n_params = sum(p.numel() for p in m.parameters())
    print(f'WDIP params: {n_params / 1e6:.3f}M')
    try:
        from calflops import calculate_flops
        flops, macs, _ = calculate_flops(model=WDIP(p2_ch, hidden), args=[
            torch.randn(1, hidden, 80, 80), torch.randn(1, p2_ch, 160, 160)],
            output_as_string=True, output_precision=4, print_detailed=False)
        print(f'WDIP flops: {flops}')
    except ImportError:
        pass
