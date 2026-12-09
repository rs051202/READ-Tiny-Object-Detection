
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from ..downsample.WSGD import HaarDWT2d
except ImportError:
    from engine.extre_module.custom_nn.downsample.WSGD import HaarDWT2d

__all__ = ['SERA', 'wavelet_evidence']


def wavelet_evidence(dwt, p2, eps: float = 1e-4):
    _, lh, hl, hh = dwt(p2)
    e = (lh.abs() + hl.abs() + hh.abs()).mean(dim=1, keepdim=True).float()
    return e / (e.mean(dim=(2, 3), keepdim=True) + eps)


class ConvBNAct(nn.Module):
    def __init__(self, c1, c2, k=1, g=1):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, 1, k // 2, groups=g, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


def _zero_conv(c1, c2):
    conv = nn.Conv2d(c1, c2, 1)
    nn.init.zeros_(conv.weight)
    nn.init.zeros_(conv.bias)
    return conv


class SERA(nn.Module):

    def __init__(self, p2_channels: int = 96, hidden_dim: int = 256,
                 alloc_mode: str = 'full', tau_init: float = 1.0, eps: float = 1e-4):
        super().__init__()
        assert alloc_mode in ('full', 'prior', 'learned')
        self.alloc_mode = alloc_mode
        self.eps = eps

        self.dwt = HaarDWT2d(p2_channels)
        self.proj = ConvBNAct(4 * p2_channels, hidden_dim, 1)
        self.refine = ConvBNAct(hidden_dim, hidden_dim, 3, g=hidden_dim)
        self.d_m = _zero_conv(hidden_dim + 1, 3)
        self.raw_tau = nn.Parameter(torch.log(torch.expm1(torch.tensor(float(tau_init)))))
        self.inject3 = _zero_conv(hidden_dim, hidden_dim)
        self.inject4 = _zero_conv(hidden_dim, hidden_dim)
        self.inject5 = _zero_conv(hidden_dim, hidden_dim)

    def _evidence(self, lh, hl, hh):
        e = (lh.abs() + hl.abs() + hh.abs()).mean(dim=1, keepdim=True).float()
        return e / (e.mean(dim=(2, 3), keepdim=True) + self.eps)

    def _bands(self, E):
        size = E.shape[-2:]
        e4 = F.interpolate(F.avg_pool2d(E, 2), size=size, mode='nearest')
        e5 = F.interpolate(F.avg_pool2d(E, 4), size=size, mode='nearest')
        band3 = F.relu(E - e4)
        band4 = F.relu(e4 - e5)
        band5 = e5
        return band3, band4, band5

    def forward(self, feats, p2):
        s3, s4, s5 = feats
        ll, lh, hl, hh = self.dwt(p2)
        d = self.refine(self.proj(torch.cat([ll, lh, hl, hh], dim=1)))
        if d.shape[-2:] != s3.shape[-2:]:
            d = F.interpolate(d, size=s3.shape[-2:], mode='bilinear', align_corners=False)
        E = self._evidence(lh, hl, hh)
        if E.shape[-2:] != s3.shape[-2:]:
            E = F.interpolate(E, size=s3.shape[-2:], mode='bilinear', align_corners=False)
        self.last_evidence = E.detach()
        b3, b4, b5 = self._bands(E)
        prior = torch.log(torch.cat([b3, b4, b5], dim=1) + self.eps)
        if self.alloc_mode == 'prior':
            logits = prior
        else:
            dm = self.d_m(torch.cat([d, E.to(d.dtype)], dim=1)).float()
            logits = dm if self.alloc_mode == 'learned' else prior + dm
        tau = F.softplus(self.raw_tau).float() + 1e-3
        M = torch.softmax(logits / tau, dim=1).to(d.dtype)
        m3, m4, m5 = M[:, 0:1], M[:, 1:2], M[:, 2:3]
        d4 = F.avg_pool2d(m4 * d, 2)
        d5 = F.avg_pool2d(m5 * d, 4)
        if d4.shape[-2:] != s4.shape[-2:]:
            d4 = F.interpolate(d4, size=s4.shape[-2:], mode='bilinear', align_corners=False)
        if d5.shape[-2:] != s5.shape[-2:]:
            d5 = F.interpolate(d5, size=s5.shape[-2:], mode='bilinear', align_corners=False)
        return [s3 + self.inject3(m3 * d),
                s4 + self.inject4(d4),
                s5 + self.inject5(d5)]


if __name__ == '__main__':
    torch.manual_seed(0)
    m = SERA(96, 256)
    for hw in [80, 60, 100]:
        s3 = torch.randn(2, 256, hw, hw)
        s4 = torch.randn(2, 256, hw // 2, hw // 2)
        s5 = torch.randn(2, 256, hw // 4, hw // 4)
        p2 = torch.randn(2, 96, hw * 2, hw * 2)
        o3, o4, o5 = m([s3, s4, s5], p2)
        err = max((o3 - s3).abs().max().item(),
                  (o4 - s4).abs().max().item(),
                  (o5 - s5).abs().max().item())
        print(f'S3 {hw}x{hw}: out {tuple(o3.shape)}/{tuple(o4.shape)}/{tuple(o5.shape)}  init_err={err:.2e}')
        assert err < 1e-6, '零初始化起点必须严格等价 baseline'
    E = m._evidence(torch.randn(2, 96, 80, 80), torch.randn(2, 96, 80, 80), torch.randn(2, 96, 80, 80))
    b3, b4, b5 = m._bands(E)
    print('budget conservation |b3+b4+b5-E| =', (b3 + b4 + b5 - E).abs().max().item())
    (o3.sum() + o4.sum() + o5.sum()).backward()
    print('backward OK, params: %.3fM' % (sum(p.numel() for p in m.parameters()) / 1e6))
    for mode in ['prior', 'learned']:
        mm = SERA(96, 256, alloc_mode=mode)
        mm([s3, s4, s5], p2)
        print(f'alloc_mode={mode} OK')
    if torch.cuda.is_available():
        m16 = SERA(96, 256).cuda().half()
        m16([s3.cuda().half(), s4.cuda().half(), s5.cuda().half()], p2.cuda().half())
        print('fp16(cuda) OK')
