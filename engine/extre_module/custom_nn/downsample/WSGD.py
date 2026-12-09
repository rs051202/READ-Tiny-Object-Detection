'''
SFP-DEIM 自研模块 1/3：WSGD (Wavelet Subband-Gated Downsampling) 小波子带门控下采样
=====================================================================================
融合来源（本项目模块库）:
    1. mokuai/022 Haar小波下采样模块（1区Top）                  -> Haar DWT 无损下采样思想 (HWD)
       论文: Haar wavelet downsampling: A simple but effective downsampling module
             for semantic segmentation (Pattern Recognition 2023, 1区Top)
    2. engine/extre_module/custom_nn/downsample/SPDConv.py      -> 零信息丢弃 (space-to-depth) 思想
    3. mokuai/114 Multi Frequency Channel Attention (CVPR 2024) -> 多频率 DCT 通道描述子 (MFCA/FcaNet 式)
       论文: Modality-agnostic Domain Generalizable Medical Image Segmentation by
             Multi-Frequency in Multi-Scale Attention (CVPR 2024)

核心机制（区别于三个来源的融合创新点）:
    标准 stride-2 卷积下采样不满足奈奎斯特采样定理, 小目标高频细节被混叠损毁;
    HWD 虽无损但对四个子带一视同仁, 高频子带中噪声与细节同样被保留。
    WSGD: Haar DWT 将 2x2 邻域无损分解为 LL/LH/HL/HH 四个子带
          -> 以 LL(低频上下文) 为条件、结合各高频子带的多频 DCT 能量描述子,
             为 LH/HL/HH 生成逐通道门控(方向选择性: 横向结构保 HL, 纵向结构保 LH)
          -> 门控后子带 concat 经 1x1 卷积融合到目标通道。
    即 "无损分解 + 上下文条件化的方向选择性高频保留", 三个来源模块均不具备此机制。

接口: WSGD(in_ch, out_ch)  输入 [B, in_ch, H, W] -> 输出 [B, out_ch, H/2, W/2]
      可直接替换 HybridEncoder PAN 中的 SCDown / 任意 stride-2 下采样。
依赖: 仅 PyTorch (Haar DWT 用固定权重分组卷积实现, 不依赖 pytorch_wavelets, AMP/多尺度安全)
'''

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ['WSGD', 'HaarDWT2d', 'HaarIDWT2d']


def _haar_weight(channels: int) -> torch.Tensor:
    """构造分组卷积形式的 Haar 分析滤波器组, 形状 [4*C, 1, 2, 2], 每个输入通道产生
    连续的 4 个输出通道, 顺序为 (LL, LH, HL, HH), 系数 0.5 保证能量归一与完美重构。"""
    ll = torch.tensor([[0.5, 0.5], [0.5, 0.5]])
    lh = torch.tensor([[0.5, 0.5], [-0.5, -0.5]])   # 垂直方向差分 -> 水平边缘响应
    hl = torch.tensor([[0.5, -0.5], [0.5, -0.5]])   # 水平方向差分 -> 垂直边缘响应
    hh = torch.tensor([[0.5, -0.5], [-0.5, 0.5]])   # 对角细节
    weight = torch.stack([ll, lh, hl, hh], dim=0).unsqueeze(1)  # [4,1,2,2]
    return weight.repeat(channels, 1, 1, 1)                     # [4C,1,2,2]


class HaarDWT2d(nn.Module):
    """固定权重 Haar 离散小波分解, 输入 [B,C,H,W](H/W 需为偶数) -> (LL, LH, HL, HH) 各 [B,C,H/2,W/2]"""

    def __init__(self, channels):
        super().__init__()
        self.channels = channels
        self.register_buffer('weight', _haar_weight(channels))

    def forward(self, x):
        B, C, H, W = x.shape
        y = F.conv2d(x, self.weight.to(dtype=x.dtype), stride=2, groups=C)  # [B,4C,H/2,W/2]
        y = y.view(B, C, 4, H // 2, W // 2)
        return y[:, :, 0], y[:, :, 1], y[:, :, 2], y[:, :, 3]


class HaarIDWT2d(nn.Module):
    """Haar 逆变换(转置卷积实现), (LL,LH,HL,HH) 各 [B,C,h,w] -> [B,C,2h,2w], 与 HaarDWT2d 完美重构互逆。"""

    def __init__(self, channels):
        super().__init__()
        self.channels = channels
        self.register_buffer('weight', _haar_weight(channels))

    def forward(self, ll, lh, hl, hh):
        B, C, h, w = ll.shape
        y = torch.stack([ll, lh, hl, hh], dim=2).reshape(B, 4 * C, h, w)
        return F.conv_transpose2d(y, self.weight.to(dtype=y.dtype), stride=2, groups=C)


class MultiFreqPool(nn.Module):
    """来自 MFCA(CVPR2024)/FcaNet 的多频率 DCT 描述子: 特征池化到 7x7 后与 K 个固定 2D-DCT
    基底做内积取能量, 输出 [B,C,1,1] 的多频通道描述, 比 GAP(仅 DC 分量) 更能刻画高频子带。"""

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
        self.register_buffer('filters', filters)  # [K,7,7]

    @staticmethod
    def _basis(pos, freq, size):
        w = math.cos(math.pi * freq * (pos + 0.5) / size) / math.sqrt(size)
        return w if freq == 0 else w * math.sqrt(2)

    def forward(self, x):
        B, C = x.shape[:2]
        p = F.adaptive_avg_pool2d(x, (self.dct_size, self.dct_size))          # [B,C,7,7]
        resp = torch.einsum('bchw,khw->bkc', p, self.filters.to(dtype=p.dtype))
        return resp.abs().mean(dim=1).view(B, C, 1, 1)                        # 多频能量 [B,C,1,1]


class WSGD(nn.Module):
    """Wavelet Subband-Gated Downsampling.

    Args:
        in_ch:  输入通道
        out_ch: 输出通道
        reduction: 门控 MLP 压缩率
        num_freq:  多频描述子的 DCT 基底数
        gate_bias: 门控偏置初值 (sigmoid(2)=0.88, 初始近似 HWD 行为, 训练中自适应收紧)
    """

    def __init__(self, in_ch, out_ch, reduction=8, num_freq=8, gate_bias=2.0):
        super().__init__()
        self.dwt = HaarDWT2d(in_ch)
        self.mfp = MultiFreqPool(num_freq=num_freq)
        hidden = max(in_ch // reduction, 16)
        # 共享主干: 输入为 [LL 全局上下文 | 当前子带多频能量] -> 每个高频子带各自的门控头
        self.trunk = nn.Sequential(nn.Conv2d(in_ch * 2, hidden, 1, bias=False), nn.SiLU(inplace=True))
        self.heads = nn.ModuleList([nn.Conv2d(hidden, in_ch, 1, bias=True) for _ in range(3)])
        for head in self.heads:
            nn.init.zeros_(head.weight)
            nn.init.constant_(head.bias, gate_bias)
        # WISE 分配感知保全门(可选): 以 SERA 分配份额/证据带为空间条件调制高频直通,
        # "已注入份额高处少保全, 未注入处多保全"。零初始化标量 => 默认与原版逐位一致。
        self.cond_scale = nn.Parameter(torch.zeros(3))
        self.fuse = nn.Sequential(
            nn.Conv2d(in_ch * 4, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x, cond=None):
        H, W = x.shape[-2:]
        if H % 2 or W % 2:  # 奇数尺寸兜底(多尺度训练安全)
            x = F.pad(x, (0, W % 2, 0, H % 2), mode='replicate')
        ll, lh, hl, hh = self.dwt(x)
        ctx = F.adaptive_avg_pool2d(ll, 1)                                    # 低频上下文 [B,C,1,1]
        mod = None
        if cond is not None:  # [B,1,h,w] 分配份额/证据带 -> 对齐子带分辨率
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

    # 完美重构自检: IDWT(DWT(x)) == x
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
