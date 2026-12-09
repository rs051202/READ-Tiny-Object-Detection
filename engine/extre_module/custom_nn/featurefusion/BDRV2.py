'''
BDR-V2: Deficiency-Supply Bidirectional Routing
================================================
面向 SERA 后金字塔的轻量跨尺度补偿模块。

V1 问题：
  1) 方向路由只看 target，不看 source，无法判断来源是否真的能补缺口；
  2) 端点层只有一个来源时被强制注入，缺少“谁都不要”的 NULL route；
  3) 256->256 全通道跨尺度投影开销偏大；
  4) 实测容易出现 large 强、small 弱的尺度偏置。

V2 核心：
  - Demand map：D_i = 1 - sigmoid(phi_i(F_i))，表示当前位置需要多少补偿；
  - Shared route space：所有尺度共享 256->r 低维投影，便于跨尺度可比；
  - Source-conditioned compatibility：路由分数同时看 target 与 aligned source；
  - NULL route：{coarse, fine, null} 在同一预算内竞争，可主动拒绝有害跨尺度注入；
  - Complementary residual supply：默认注入 Delta=S-T，而不是直接复制 S，抑制冗余/尺度污染；
  - Safe residual injection：最终 r->256 注入器零初始化，step-0 严格等价 baseline；
  - 无 -inf mask，learnable temperature 的 backward 数值安全。

接口：BDRV2(hidden_dim=256, num_levels=3, route_dim=64)
      forward([P3,P4,P5]) -> [P3',P4',P5']
'''

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ['BDRV2']


def _zero_conv(c1, c2, k=1, bias=True):
    conv = nn.Conv2d(c1, c2, k, 1, k // 2, bias=bias)
    nn.init.zeros_(conv.weight)
    if conv.bias is not None:
        nn.init.zeros_(conv.bias)
    return conv


class _CompatHead(nn.Module):
    '''5-channel compatibility statistic -> 1 routing logit.'''
    def __init__(self, stat_channels=5, hidden=8):
        super().__init__()
        self.fc1 = nn.Conv2d(stat_channels, hidden, 1)
        self.act = nn.SiLU(inplace=True)
        self.fc2 = nn.Conv2d(hidden, 1, 1)
        # 起点分数接近 0，但保留极小非零权重，避免多一轮“路由头内部零锁延迟”。
        nn.init.normal_(self.fc2.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class BDRV2(nn.Module):
    '''需求-供给匹配式双向路由。

    Args:
        hidden_dim:       P3/P4/P5 通道数。
        num_levels:       金字塔层数，当前实验默认 3。
        route_dim:        低维共享路由空间维度；64 时参数/FLOPs 很低。
        tau_init:         softmax 温度初值，可学习；无 -inf mask。
        null_bias:        NULL route 起点偏置。>0 表示保守启动，优先保留原特征。
        demand_bias:      demand head bias；2.0 -> D≈0.119。
        detach_demand:    是否阻断 demand map 梯度。
        delta_supply:     True: 注入 S-T 的互补残差；False: 直接注入 S。
        eps:              cosine/数值稳定项。
    '''

    def __init__(self,
                 hidden_dim: int = 256,
                 num_levels: int = 3,
                 route_dim: int = 64,
                 tau_init: float = 1.0,
                 null_bias: float = 0.5,
                 demand_bias: float = 2.0,
                 detach_demand: bool = False,
                 delta_supply: bool = True,
                 eps: float = 1e-6):
        super().__init__()
        assert num_levels >= 2, 'BDRV2 需要至少 2 个尺度'
        assert route_dim > 0, 'route_dim 必须 > 0'
        assert tau_init > 0, 'tau_init 必须 > 0'

        self.hidden_dim = int(hidden_dim)
        self.num_levels = int(num_levels)
        self.route_dim = int(route_dim)
        self.detach_demand = bool(detach_demand)
        self.delta_supply = bool(delta_supply)
        self.eps = float(eps)

        # 1) 每层 learned routing demand。不是统计学 uncertainty，论文中应表述为
        #    representation demand / self-sufficiency deficit。
        self.demand_heads = nn.ModuleList()
        for _ in range(num_levels):
            h = nn.Conv2d(hidden_dim, 1, 1)
            nn.init.zeros_(h.weight)
            nn.init.constant_(h.bias, float(demand_bias))
            self.demand_heads.append(h)

        # 2) 共享低维路由空间。跨层使用同一映射，target/source 可直接比较。
        self.route_proj = nn.Conv2d(hidden_dim, route_dim, 1)

        # 3) 仅为真实存在的方向创建 compatibility head。
        #    up: 来自更粗层 i+1 (coarse -> fine); dn: 来自更细层 i-1 (fine -> coarse)
        self.up_score = nn.ModuleDict({str(i): _CompatHead() for i in range(num_levels - 1)})
        self.dn_score = nn.ModuleDict({str(i): _CompatHead() for i in range(1, num_levels)})

        # 4) NULL route：每层根据 target 自身决定“当前没有合适供给，保持原样”。
        self.null_heads = nn.ModuleList()
        for _ in range(num_levels):
            h = nn.Conv2d(hidden_dim, 1, 1)
            nn.init.zeros_(h.weight)
            nn.init.constant_(h.bias, float(null_bias))
            self.null_heads.append(h)

        # 5) 全层共享 learnable temperature。没有 -inf mask，端点也是真正的 2-way 竞争。
        raw = math.log(math.expm1(float(tau_init)))
        self.raw_tau = nn.Parameter(torch.tensor(raw, dtype=torch.float32))

        # 6) 低秩零初始化残差注入。step-0 严格恒等；没有额外零 gamma，避免双零死锁。
        self.inject = nn.ModuleList([_zero_conv(route_dim, hidden_dim, 1) for _ in range(num_levels)])

    @property
    def tau(self):
        return F.softplus(self.raw_tau) + 1e-3

    @staticmethod
    def _resize_up(x, size):
        if x.shape[-2:] == size:
            return x
        return F.interpolate(x, size=size, mode='bilinear', align_corners=False)

    @staticmethod
    def _resize_down(x, size):
        if x.shape[-2:] == size:
            return x
        return F.interpolate(x, size=size, mode='area')

    def _target_route(self, x):
        return self.route_proj(x)

    def _up_route(self, x, size):
        # coarse -> fine：先在低分辨率投影，再上采样，显著省算力。
        return self._resize_up(self.route_proj(x), size)

    def _dn_route(self, x, size):
        # fine -> coarse：先降采样，再投影，避免在高分辨率做 1x1 C->r。
        return self.route_proj(self._resize_down(x, size))

    def _compat_stats(self, target_r, source_r, demand):
        # 用 fp32 计算统计量，再 cast 回模块 dtype，兼容 fp16/bf16。
        t = target_r.float()
        s = source_r.float()
        diff = t - s
        abs_gap = diff.abs().mean(dim=1, keepdim=True)
        cos = F.cosine_similarity(t, s, dim=1, eps=self.eps).unsqueeze(1)
        t_energy = t.square().mean(dim=1, keepdim=True).add(self.eps).sqrt()
        s_energy = s.square().mean(dim=1, keepdim=True).add(self.eps).sqrt()
        d = demand.float()
        stats = torch.cat([abs_gap, cos, t_energy, s_energy, d], dim=1)
        return stats.to(target_r.dtype)

    def _supply(self, source_r, target_r):
        return source_r - target_r if self.delta_supply else source_r

    def forward(self, feats):
        assert len(feats) == self.num_levels, \
            f'BDRV2 期望 {self.num_levels} 个尺度, 收到 {len(feats)}'

        outs = []
        tau = self.tau.float()

        for i, f in enumerate(feats):
            size = f.shape[-2:]

            # Demand: 当前层当前位置“需要多少补偿”。
            demand = 1.0 - torch.sigmoid(self.demand_heads[i](f))
            if self.detach_demand:
                demand = demand.detach()

            target_r = self._target_route(f)
            src_up_r = self._up_route(feats[i + 1], size) if i < self.num_levels - 1 else None
            src_dn_r = self._dn_route(feats[i - 1], size) if i > 0 else None

            logits = []
            supplies = []

            if src_up_r is not None:
                st = self._compat_stats(target_r, src_up_r, demand)
                logits.append(self.up_score[str(i)](st))
                supplies.append(self._supply(src_up_r, target_r))

            if src_dn_r is not None:
                st = self._compat_stats(target_r, src_dn_r, demand)
                logits.append(self.dn_score[str(i)](st))
                supplies.append(self._supply(src_dn_r, target_r))

            # NULL 永远存在，因此端点是 {source, null}，中间层是 {up, dn, null}。
            logits.append(self.null_heads[i](f))
            route_logits = torch.cat(logits, dim=1).float()
            route_prob = torch.softmax(route_logits / tau, dim=1).to(f.dtype)

            # 最后一个通道是 NULL，不进入 supply sum；有效方向预算 <= 1。
            routed_r = torch.zeros_like(target_r)
            for k, supply in enumerate(supplies):
                routed_r = routed_r + route_prob[:, k:k + 1] * supply

            routed_r = demand.to(routed_r.dtype) * routed_r
            outs.append(f + self.inject[i](routed_r))

        return outs


if __name__ == '__main__':
    torch.manual_seed(0)
    m = BDRV2(256, 3, route_dim=64)
    for hw in (60, 80, 100):
        feats = [torch.randn(2, 256, hw, hw),
                 torch.randn(2, 256, hw // 2, hw // 2),
                 torch.randn(2, 256, hw // 4, hw // 4)]
        outs = m(feats)
        err = max((o - f).abs().max().item() for o, f in zip(outs, feats))
        assert err == 0.0
        assert all(torch.isfinite(o).all() for o in outs)
        print(f'P3={hw}: step0_err={err:.2e}')
    print('params=', sum(p.numel() for p in m.parameters()))
