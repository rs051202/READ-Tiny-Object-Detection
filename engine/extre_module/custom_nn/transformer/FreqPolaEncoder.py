
import torch
import torch.nn as nn
import torch.nn.functional as F

from engine.extre_module.custom_nn.downsample.WSGD import HaarDWT2d

__all__ = ['FreqPolaAttention', 'FreqPolaEncoderLayer']


class WaveletHFGate(nn.Module):

    def __init__(self, dim, reduction=8, gate_bias=2.0):
        super().__init__()
        self.dwt = HaarDWT2d(dim)
        hidden = max(dim // reduction, 16)
        self.fc = nn.Sequential(nn.Linear(dim, hidden, bias=False), nn.SiLU(inplace=True),
                                nn.Linear(hidden, dim, bias=True))
        nn.init.zeros_(self.fc[-1].weight)
        nn.init.constant_(self.fc[-1].bias, gate_bias)

    def forward(self, x2d):
        H, W = x2d.shape[-2:]
        if H % 2 or W % 2:
            x2d = F.pad(x2d, (0, W % 2, 0, H % 2), mode='replicate')
        _, lh, hl, hh = self.dwt(x2d)
        energy = (lh.abs() + hl.abs() + hh.abs()).mean(dim=(2, 3))
        return torch.sigmoid(self.fc(energy)).unsqueeze(1)


class FreqPolaAttention(nn.Module):

    def __init__(self, dim, num_heads=8, qkv_bias=False, kernel_size=5, alpha=4, reduction=8):
        super().__init__()
        assert dim % num_heads == 0, f"dim {dim} should be divided by num_heads {num_heads}."
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.qg = nn.Linear(dim, 2 * dim, bias=qkv_bias)
        self.kv = nn.Linear(dim, 2 * dim, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

        self.dwc = nn.Conv2d(self.head_dim, self.head_dim, kernel_size=kernel_size,
                             groups=self.head_dim, padding=kernel_size // 2)
        self.hf_gate = WaveletHFGate(dim, reduction=reduction)

        self.power = nn.Parameter(torch.zeros(1, num_heads, 1, self.head_dim))
        self.alpha = alpha
        self.scale = nn.Parameter(torch.zeros(1, 1, dim))

    def forward(self, x, h, w, pos_embed=None):
        B, N, C = x.shape
        q, g = self.qg(x).reshape(B, N, 2, C).unbind(2)
        k, v = self.kv(x).reshape(B, N, 2, C).unbind(2)

        if pos_embed is not None:
            k = k + pos_embed.to(dtype=k.dtype)

        scale = F.softplus(self.scale)
        power = 1 + self.alpha * torch.sigmoid(self.power)

        q = (q / scale).reshape(B, N, self.num_heads, -1).permute(0, 2, 1, 3).contiguous()
        k = (k / scale).reshape(B, N, self.num_heads, -1).permute(0, 2, 1, 3).contiguous()
        v_h = v.reshape(B, N, self.num_heads, -1).permute(0, 2, 1, 3).contiguous()

        q_pos, q_neg = F.relu(q) ** power, F.relu(-q) ** power
        k_pos, k_neg = F.relu(k) ** power, F.relu(-k) ** power
        q_sim = torch.cat([q_pos, q_neg], dim=-1)
        q_opp = torch.cat([q_neg, q_pos], dim=-1)
        k_cat = torch.cat([k_pos, k_neg], dim=-1)

        v1, v2 = torch.chunk(v_h, 2, dim=-1)
        k_mean_t = k_cat.mean(dim=-2, keepdim=True).transpose(-2, -1)

        z = 1 / (q_sim @ k_mean_t + 1e-6)
        kv1 = (k_cat.transpose(-2, -1) * (N ** -0.5)) @ (v1 * (N ** -0.5))
        x_sim = q_sim @ kv1 * z
        z = 1 / (q_opp @ k_mean_t + 1e-6)
        kv2 = (k_cat.transpose(-2, -1) * (N ** -0.5)) @ (v2 * (N ** -0.5))
        x_opp = q_opp @ kv2 * z

        out = torch.cat([x_sim, x_opp], dim=-1).transpose(1, 2).reshape(B, N, C)

        v2d = v_h.reshape(B * self.num_heads, h, w, self.head_dim).permute(0, 3, 1, 2)
        v_local = self.dwc(v2d).reshape(B, C, N).permute(0, 2, 1)
        hf_g = self.hf_gate(x.transpose(1, 2).reshape(B, C, h, w))
        out = out + v_local * hf_g

        out = out * g
        return self.proj(out)


class FreqPolaEncoderLayer(nn.Module):

    def __init__(self, d_model, nhead=8, dim_feedforward=256, dropout=0.0, activation='gelu'):
        super().__init__()
        self.self_attn = FreqPolaAttention(d_model, num_heads=nhead)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.activation = nn.GELU() if activation == 'gelu' else nn.SiLU()

    def forward(self, src, h, w, pos_embed=None):
        src = self.norm1(src + self.dropout1(self.self_attn(src, h, w, pos_embed=pos_embed)))
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src))))
        return self.norm2(src + self.dropout2(src2))


if __name__ == '__main__':
    GREEN, RESET = "\033[92m", "\033[0m"
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    layer = FreqPolaEncoderLayer(256, nhead=8, dim_feedforward=256).to(device)

    def sincos(w, h, dim=256, temp=10000.):
        gw, gh = torch.meshgrid(torch.arange(int(w), dtype=torch.float32),
                                torch.arange(int(h), dtype=torch.float32), indexing='ij')
        pos_dim = dim // 4
        omega = 1. / (temp ** (torch.arange(pos_dim, dtype=torch.float32) / pos_dim))
        ow = gw.flatten()[..., None] @ omega[None]
        oh = gh.flatten()[..., None] @ omega[None]
        return torch.cat([ow.sin(), ow.cos(), oh.sin(), oh.cos()], dim=1)[None]

    for h, w in [(80, 80), (40, 40), (76, 76), (19, 19)]:
        tokens = torch.randn(2, h * w, 256).to(device)
        out = layer(tokens, h, w, pos_embed=sincos(w, h).to(device))
        out.sum().backward()
        print(GREEN + f'CFPE ({h}x{w}) {tuple(tokens.shape)} -> {tuple(out.shape)}' + RESET)
        layer.zero_grad()

    print(GREEN + f'CFPE layer params: {sum(p.numel() for p in layer.parameters()) / 1e6:.3f}M' + RESET)
