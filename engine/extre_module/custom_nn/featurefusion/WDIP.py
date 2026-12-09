'''
SFP-DEIM 自研模块 3(新)：WDIP (Wavelet-packed Detail Injection Pyramid) 小波打包细节注入
=====================================================================================
动机 (VisDrone 尺度瓶颈):
    VisDrone 中超过六成目标短边 < 16px, 在 640 输入、stride-8 的 S3 上只剩 <=2px 响应,
    encoder 内任何"精修"都无法恢复已经不存在的信息;
    backbone stride-4 的 P2 (160x160, HGNetv2-B2 stage1, 96ch) 保有这些目标 4 倍的空间
    证据且本来就已计算(白送), 但把 P2 直接加入金字塔(第 4 层)会让 encoder/decoder 的
    token 数增加 4 倍, FLOPs/显存爆炸——这正是多数 VisDrone 方法 P2 改动昂贵的原因。

融合来源(本项目模块库):
    1. WSGD 的 HaarDWT2d (mokuai/022 Haar小波下采样, 1区Top PR2023)
         -> 可逆打包: P2 无损重排对齐到 stride-8, 零信息丢弃
    2. mokuai/035 PagFM (CVPR 2023, PIDNet)
         -> 语义引导的像素级跨分辨率融合门思想
    3. mokuai/172 High Frequency Perception Module (AAAI 2025)
         -> 高频成分感知选择思想
    4. engine/extre_module/custom_nn/downsample/SPDConv.py
         -> space-to-depth 零丢弃跨步重排思想(此处为跨层版本)

核心机制(区别于全部来源的融合创新):
    P2 --HaarDWT(可逆,零损)--> 4 子带 [LL,LH,HL,HH] @ stride-8, 与 S3 逐像素对齐
       --轻量投影+深度卷积精炼--> 细节令牌 D3
       --语义条件双门控(由 S3 决定"哪些细节可信"):
            通道门 G_c (子带/通道选择, 抑制背景纹理噪声)
          x 空间门 G_s (位置选择, 只在小目标可能出现处放行)
       --零初始化 1x1 注入--> S3' = S3 + G_c * G_s * W_zero(D3)
    与"加 P2 金字塔层"同源的信息通路, 但金字塔仍是 3 层、decoder 完全不动;
    额外开销 ~0.21M 参数 / ~2.6 GFLOPs; W_zero 零初始化保证训练起点与基线严格等价,
    模块只能"学着变好", 不会破坏已收敛的基线行为。

接口: WDIP(p2_channels, hidden_dim)
      forward(s3, p2) -> s3'    s3:[B,hidden,H,W]  p2:[B,p2_ch,2H,2W]
依赖: 仅 PyTorch (Haar 用固定权重分组卷积实现, AMP/多尺度安全)
'''

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from ..downsample.WSGD import HaarDWT2d
except ImportError:  # 直接以脚本运行自检时(python WDIP.py, 需 PYTHONPATH=.)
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
    """小波打包细节注入: 将 stride-4 P2 的高分辨率证据无损注入 stride-8 S3。"""

    def __init__(self, p2_channels: int, hidden_dim: int, reduction: int = 8):
        super().__init__()
        self.dwt = HaarDWT2d(p2_channels)                     # [B,4*p2,H,W] 可逆打包
        # 细节令牌: 1x1 聚合子带 -> dw3x3 空间精炼
        self.proj = ConvBNAct(4 * p2_channels, hidden_dim, 1)
        self.refine = ConvBNAct(hidden_dim, hidden_dim, 3, g=hidden_dim)
        mid = max(hidden_dim // reduction, 16)
        # 通道门: 以 [S3, D3] 全局统计为条件, 选择可信子带/通道
        self.cgate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(2 * hidden_dim, mid, 1), nn.SiLU(inplace=True),
            nn.Conv2d(mid, hidden_dim, 1), nn.Sigmoid())
        # 空间门: 逐像素决定注入位置(小目标处放行, 背景处关断)
        self.sgate = nn.Sequential(
            nn.Conv2d(2 * hidden_dim, mid, 1), nn.SiLU(inplace=True),
            nn.Conv2d(mid, 1, 1), nn.Sigmoid())
        # 零初始化注入: 训练起点严格等价于基线
        self.inject = nn.Conv2d(hidden_dim, hidden_dim, 1)
        nn.init.zeros_(self.inject.weight)
        nn.init.zeros_(self.inject.bias)

    def forward(self, s3: torch.Tensor, p2: torch.Tensor) -> torch.Tensor:
        ll, lh, hl, hh = self.dwt(p2)                         # 可逆打包: 4 子带 @ stride-8
        d = self.refine(self.proj(torch.cat([ll, lh, hl, hh], dim=1)))
        if d.shape[-2:] != s3.shape[-2:]:                     # 极端多尺度下的安全对齐
            d = F.interpolate(d, size=s3.shape[-2:], mode='bilinear', align_corners=False)
        ctx = torch.cat([s3, d], dim=1)
        return s3 + self.cgate(ctx) * self.sgate(ctx) * self.inject(d)


if __name__ == '__main__':
    torch.manual_seed(0)
    p2_ch, hidden = 96, 256
    m = WDIP(p2_ch, hidden)
    for size in [(80, 80), (60, 60), (100, 100)]:             # 640 / 480 / 800 输入对应的 S3
        s3 = torch.randn(2, hidden, *size)
        p2 = torch.randn(2, p2_ch, size[0] * 2, size[1] * 2)
        out = m(s3, p2)
        assert out.shape == s3.shape
        # 零初始化验证: 初始输出必须与 S3 严格一致(基线等价起点)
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
