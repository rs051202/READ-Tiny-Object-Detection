'''
SFP-DEIM 自研模块 3(终版)：SERA (Structural Evidence Routing and Allocation)
结构证据路由与分配 —— 有限跨尺度预算下的 P2 细节分配注入
=====================================================================================
动机 (VisDrone 尺度瓶颈):
    VisDrone 中超过六成目标短边 < 16px, 在 640 输入、stride-8 的 S3 上只剩 <=2px 响应;
    backbone stride-4 的 P2 (160x160, HGNetv2-B2 stage1, 96ch) 保有 4 倍空间证据且本来
    就已计算(白送)。但把同一份 P2 细节复制注入 P3/P4/P5 会造成跨尺度冗余(同一结构在
    多个尺度重复响应), 且与 FPN 按目标大小分配监督的先验相悖 —— 不同尺度需要的细节
    频段本来就不同。SERA 把浅层细节增强重构为 "有限跨尺度预算下的结构证据分配问题"。

融合来源(本项目模块库):
    1. WSGD 的 HaarDWT2d (mokuai/022 Haar小波下采样, 1区Top PR2023)
         -> 可逆打包: P2 无损对齐到 stride-8
    2. mokuai/223 PFESA (MICCAI 2026)
         -> 零参数高频证据图思想(方差归一化边缘响应, 无参数=抗过拟合+可解释)
    3. mokuai/014 Local Detail Estimation (ECCV 2024, SMFANet)
         -> dw3x3+pw1x1 轻量细节编码
    4. mokuai/194 DPCF (2025一区TOP, SAMamba 红外小目标检测)
         -> 防止小目标细节被语义淹没的门控注入思想
    5. mokuai/002 渐进式非相邻特征融合 AFPN (2024 一区)
         -> 跨层下行通路思想

核心机制(区别于全部来源与 scale-attention/ASFF 家族的创新):
    (1) 零参数证据: E = 逐通道均值(|LH|+|HL|+|HH|), 逐样本归一化 —— "哪里有细小结构"
    (2) 零参数持续性先验(证据的拉普拉斯尺度分解, 经典尺度空间理论):
            e3 = E,  e4 = up(pool2(E)),  e5 = up(pool4(E))
            band3 = ReLU(e3-e4)   仅在 fine 尺度存在的证据  -> 归 P3
            band4 = ReLU(e4-e5)   中尺度"出生"的证据        -> 归 P4
            band5 = e5            持续到 coarse 的证据       -> 归 P5
        且 band3+band4+band5 ≈ E: "预算守恒"由分解自动成立, 而非 softmax 强加。
    (3) 先验主导 + 可学习小修正的竞争分配(与纯学习的 scale-attention 的本质区别):
            M_k = softmax( (log(band_k+eps) + dM_k) / tau ),  dM 零初始化, tau 可学习
        训练起点 = 纯物理先验; 消融可切 prior-only / learned-only。
    (4) 分配后按份额下行注入: D_k = M_k * D; P4/P5 份额经池化下行 —— 分给粗尺度的
        成分按先验定义本就是"池化下存活"的证据, 下行无损其内容。
    (5) 各级 1x1 注入器零初始化: step-0 整个模块严格等价 baseline。

接口: SERA(p2_channels, hidden_dim)
      forward([S3,S4,S5], p2) -> [S3',S4',S5']
      S3:[B,h,H,W] S4:[B,h,H/2,W/2] S5:[B,h,H/4,W/4]  p2:[B,p2c,2H,2W]
依赖: 仅 PyTorch (Haar 用固定权重分组卷积实现, AMP/多尺度安全)
'''

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from ..downsample.WSGD import HaarDWT2d
except ImportError:  # 直接以脚本运行自检时(python SERA.py, 需 PYTHONPATH=.)
    from engine.extre_module.custom_nn.downsample.WSGD import HaarDWT2d

__all__ = ['SERA', 'wavelet_evidence']


def wavelet_evidence(dwt, p2, eps: float = 1e-4):
    """零参数小波结构证据(与 SERA/UERD 共用): |LH|+|HL|+|HH| 逐通道均值, 逐样本归一化。
    dwt: HaarDWT2d 实例  p2:[B,C,2H,2W] -> E:[B,1,H,W] (fp32)"""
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
    """结构证据路由与分配: P2 细节按零参数持续性先验竞争分配给 P3/P4/P5。"""

    def __init__(self, p2_channels: int = 96, hidden_dim: int = 256,
                 alloc_mode: str = 'full', tau_init: float = 1.0, eps: float = 1e-4):
        super().__init__()
        assert alloc_mode in ('full', 'prior', 'learned')
        self.alloc_mode = alloc_mode
        self.eps = eps

        # (0) 可逆打包
        self.dwt = HaarDWT2d(p2_channels)
        # (1) 共享细节令牌(LDE 式轻量提取, 只提取一次)
        self.proj = ConvBNAct(4 * p2_channels, hidden_dim, 1)
        self.refine = ConvBNAct(hidden_dim, hidden_dim, 3, g=hidden_dim)
        # (3) 可学习小修正头(零初始化 -> 起点=纯先验) 输入 [D; E]
        self.d_m = _zero_conv(hidden_dim + 1, 3)
        # 可学习温度 tau = softplus(raw) > 0, 初始化使 tau = tau_init
        self.raw_tau = nn.Parameter(torch.log(torch.expm1(torch.tensor(float(tau_init)))))
        # (5) 各级零初始化注入器
        self.inject3 = _zero_conv(hidden_dim, hidden_dim)
        self.inject4 = _zero_conv(hidden_dim, hidden_dim)
        self.inject5 = _zero_conv(hidden_dim, hidden_dim)

    def _evidence(self, lh, hl, hh):
        """零参数证据图 E:[B,1,H,W], 逐样本归一化(均值为 1), fp32 计算保证数值稳定。"""
        e = (lh.abs() + hl.abs() + hh.abs()).mean(dim=1, keepdim=True).float()
        return e / (e.mean(dim=(2, 3), keepdim=True) + self.eps)

    def _bands(self, E):
        """证据的拉普拉斯尺度分解(零参数): 返回 3 张与 E 同尺寸的先验带。"""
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
        # 共享细节令牌
        d = self.refine(self.proj(torch.cat([ll, lh, hl, hh], dim=1)))
        if d.shape[-2:] != s3.shape[-2:]:  # 极端多尺度下的安全对齐
            d = F.interpolate(d, size=s3.shape[-2:], mode='bilinear', align_corners=False)
        # 零参数证据 + 持续性先验
        E = self._evidence(lh, hl, hh)
        if E.shape[-2:] != s3.shape[-2:]:
            E = F.interpolate(E, size=s3.shape[-2:], mode='bilinear', align_corners=False)
        self.last_evidence = E.detach()          # 供 UERD 复用(避免重复计算)
        b3, b4, b5 = self._bands(E)
        prior = torch.log(torch.cat([b3, b4, b5], dim=1) + self.eps)      # [B,3,H,W]
        # 先验主导 + 可学习修正的竞争分配
        if self.alloc_mode == 'prior':
            logits = prior
        else:
            dm = self.d_m(torch.cat([d, E.to(d.dtype)], dim=1)).float()   # [B,3,H,W]
            logits = dm if self.alloc_mode == 'learned' else prior + dm
        tau = F.softplus(self.raw_tau).float() + 1e-3
        M = torch.softmax(logits / tau, dim=1).to(d.dtype)                # 预算竞争, 和为 1
        m3, m4, m5 = M[:, 0:1], M[:, 1:2], M[:, 2:3]
        # 按份额分配 + 下行注入(零初始化, step0 等价 baseline)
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
    for hw in [80, 60, 100]:  # 输入 640/480/800 对应的 S3 尺寸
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
    # 分配和为 1 验证
    E = m._evidence(torch.randn(2, 96, 80, 80), torch.randn(2, 96, 80, 80), torch.randn(2, 96, 80, 80))
    b3, b4, b5 = m._bands(E)
    print('budget conservation |b3+b4+b5-E| =', (b3 + b4 + b5 - E).abs().max().item())
    (o3.sum() + o4.sum() + o5.sum()).backward()
    print('backward OK, params: %.3fM' % (sum(p.numel() for p in m.parameters()) / 1e6))
    for mode in ['prior', 'learned']:
        mm = SERA(96, 256, alloc_mode=mode)
        mm([s3, s4, s5], p2)
        print(f'alloc_mode={mode} OK')
    if torch.cuda.is_available():  # CPU 的 avg_pool2d 不支持 half, 仅在 GPU 上验证 fp16
        m16 = SERA(96, 256).cuda().half()
        m16([s3.cuda().half(), s4.cuda().half(), s5.cuda().half()], p2.cuda().half())
        print('fp16(cuda) OK')
