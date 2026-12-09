
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ['WSGD', 'HaarDWT2d', 'HaarIDWT2d']


def _haar_weight(channels: int) -> torch.Tensor:
    ll = torch.tensor([[0.5, 0.5], [0.5, 0.5]])
    lh = torch.tensor([[0.5, 0.5], [-0.5, -0.5]])
    hl = torch.tensor([[0.5, -0.5], [0.5, -0.5]])
    hh = torch.tensor([[0.5, -0.5], [-0.5, 0.5]])
    weight = torch.stack([ll, lh, hl, hh], dim=0).unsqueeze(1)
    return weight.repeat(channels, 1, 1, 1)


class HaarDWT2d(nn.Module):

    def __init__(self, channels):
        super().__init__()
        self.channels = channels
        self.register_buffer('weight', _haar_weight(channels))

    def forward(self, x):
        B, C, H, W = x.shape
        y = F.conv2d(x, self.weight.to(dtype=x.dtype), stride=2, groups=C)
        y = y.view(B, C, 4, H // 2, W // 2)
        return y[:, :, 0], y[:, :, 1], y[:, :, 2], y[:, :, 3]


class HaarIDWT2d(nn.Module):

    def __init__(self, channels):
        super().__init__()
        self.channels = channels
        self.register_buffer('weight', _haar_weight(channels))

    def forward(self, ll, lh, hl, hh):
        B, C, h, w = ll.shape
        y = torch.stack([ll, lh, hl, hh], dim=2).reshape(B, 4 * C, h, w)
        return F.conv_transpose2d(y, self.weight.to(dtype=y.dtype), stride=2, groups=C)


class MultiFreqPool(nn.Module):

    _TOP_X = [0, 0, 6, 0, 0, 1, 1, 4]
    _TOP_Y = [0, 1, 0, 5, 2, 0, 2, 0]

    def __init__(self, num_freq=8, dct_size=7):
        super().__init__()
        self.dct_size = dct_size
        filters = torch.zeros(num_freq, dct_size, dct_size)
        for k in range(num_freq):
            fx, fy = self._TOP_X[k % 8], self._TOP_Y[k % 8]
            for tx in range(dct_size):
                for ty in range(dct_size):
                    filters[k, tx, ty] = self._basis(tx, fx, dct_size) * self._basis(ty, fy, dct_size)
        self.register_buffer('filters', filters)

    @staticmethod
    def _basis(pos, freq, size):
        w = math.cos(math.pi * freq * (pos + 0.5) / size) / math.sqrt(size)
        return w if freq == 0 else w * math.sqrt(2)

    def forward(self, x):
        B, C = x.shape[:2]
        p = F.adaptive_avg_pool2d(x, (self.dct_size, self.dct_size))
        resp = torch.einsum('bchw,khw->bkc', p, self.filters.to(dtype=p.dtype))
        return resp.abs().mean(dim=1).view(B, C, 1, 1)


class WSGD(nn.Module):

    def __init__(self, in_ch, out_ch, reduction=8, num_freq=8, gate_bias=2.0):
        super().__init__()
        self.dwt = HaarDWT2d(in_ch)
        self.mfp = MultiFreqPool(num_freq=num_freq)
        hidden = max(in_ch // reduction, 16)
        self.trunk = nn.Sequential(nn.Conv2d(in_ch * 2, hidden, 1, bias=False), nn.SiLU(inplace=True))
        self.heads = nn.ModuleList([nn.Conv2d(hidden, in_ch, 1, bias=True) for _ in range(3)])
        for head in self.heads:
            nn.init.zeros_(head.weight)
            nn.init.constant_(head.bias, gate_bias)
        self.cond_scale = nn.Parameter(torch.zeros(3))
        self.fuse = nn.Sequential(
            nn.Conv2d(in_ch * 4, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x, cond=None):
        H, W = x.shape[-2:]
        if H % 2 or W % 2:
            x = F.pad(x, (0, W % 2, 0, H % 2), mode='replicate')
        ll, lh, hl, hh = self.dwt(x)
        ctx = F.adaptive_avg_pool2d(ll, 1)
        mod = None
        if cond is not None:
            mod = F.interpolate(cond.to(x.dtype), size=ll.shape[-2:],
                                mode='bilinear', align_corners=False).clamp(0.0, 4.0)
        subbands = []
        for k, (head, sb) in enumerate(zip(self.heads, (lh, hl, hh))):
            gate = torch.sigmoid(head(self.trunk(torch.cat([ctx, self.mfp(sb)], dim=1))))
            sb = sb * gate
            if mod is not None:
                sb = sb * (1.0 + self.cond_scale[k].to(sb.dtype) * mod)
            subbands.append(sb)
        return self.fuse(torch.cat([ll, *subbands], dim=1))


if __name__ == '__main__':
    RED, GREEN, RESET = "\033[91m", "\033[92m", "\033[0m"
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    module = WSGD(256, 256).to(device)

    x = torch.randn(2, 8, 16, 16).to(device)
    dwt, idwt = HaarDWT2d(8).to(device), HaarIDWT2d(8).to(device)
    rec = idwt(*dwt(x))
    print(GREEN + f'Haar perfect reconstruction err: {(rec - x).abs().max().item():.2e}' + RESET)

    for hw in [(80, 80), (40, 40), (19, 19)]:
        inputs = torch.randn(2, 256, *hw).to(device)
        outputs = module(inputs)
        outputs.sum().backward()
        print(GREEN + f'WSGD inputs:{tuple(inputs.shape)} -> outputs:{tuple(outputs.shape)}' + RESET)
        module.zero_grad()

    n_params = sum(p.numel() for p in module.parameters())
    print(GREEN + f'WSGD params: {n_params / 1e6:.3f}M' + RESET)

    try:
        from calflops import calculate_flops
        flops, macs, _ = calculate_flops(model=module, input_shape=(1, 256, 40, 40),
                                         output_as_string=True, output_precision=4, print_detailed=False)
        print(GREEN + f'WSGD flops: {flops}' + RESET)
    except ImportError:
        pass
