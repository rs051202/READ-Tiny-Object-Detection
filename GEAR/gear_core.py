"""
GEAR: Geometry-and-Evidence Aware Reliable Decoding (第三创新)
=====================================================================================
定位: Decoding Reliability —— SERA 管 Allocation(哪里值得分配资源), RCER 管
Representation(特征如何可靠传播), GEAR 管解码: 密集小目标场景下, 解码失败的
两个纠缠模式 —— 簇内 query 互相不可见(重复/竞争) 与 读出摸不到 stride-4 证据
(框粗) —— 分别由 G 臂与 E 臂治理。一个解码层、两个注意力、同一设计哲学:
起点=baseline、可学习地醒来(五次实验换来的铁律)。

E 臂 (交叉注意力): 证据门控的高分辨率值接入
  - P2 经轻量投影直通解码器 value 第 4 层级(可变形注意力计算量与图大小无关);
  - V_P2 = proj(P2) ⊙ (SERA小波证据先验 + 零初始化修正) —— 杂波区自动压暗;
  - 新层级注意力 logits 加初始 -6 的可学习偏置: step-0 P2 注意力质量 ~0.1%,
    近似 baseline, 随训练自行决定读多少 P2。
  素材: SERA wavelet_evidence 复用 + mokuai/194 DPCF 防淹没门控 + 022 Haar。

G 臂 (自注意力): 几何结构化 query 交互
  - 自注意力 logits 加零初始化几何偏置 bias_ij = γ_h · MLP([中心距/平均尺寸,
    |log 尺寸比|, IoU_ij]), MLP 输出层零初始化 -> step-0 严格等价 baseline;
  - 以加性 float mask 并进 self-attn 的 attn_mask(与 DN 分组掩码叠加)。
  素材: 2/156a TopoCorr(query间距离×关系偏置) + mokuai/090 MaSA(距离衰减)
        + 2/182 DMA(几何先验进注意力 logits)。

监督端一字不动(原版 DEIMCriterion); 不动 query 数量/选拔、不做内容回补、
不动已有采样点几何 —— 与全部雷区无交集。

张量约定:
  p2: [B,96,Hp,Wp](stride4 原始);  E: [B,1,H3,W3](SERA证据, detached, 均值1)
  boxes: [B,L,4] cxcywh 归一化;  memory: [B,ΣHW,C]
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init

from engine.deim.dfine_decoder import MSDeformableAttention
from engine.deim.box_ops import box_cxcywh_to_xyxy, box_iou

__all__ = ['P2ValueAdapter', 'GEARDeformableAttention', 'GeoRelationBias',
           'count_trainable_params']


# ----------------------------------------------------------------------------------
# E 臂-1: P2 -> 解码器 value 令牌 (证据门控, 防淹没)
# ----------------------------------------------------------------------------------
class P2ValueAdapter(nn.Module):
    """P2 原始特征 -> 证据门控的 value 令牌.

    tokens = flatten( (Conv1x1+BN)(p2) * gate ),  gate = clamp(E↑, 0, τ) + zero_conv(p2)
    - E 为 SERA 小波证据(逐样本均值 1, detached): 结构处 >1 增强, 杂波处 <1 压暗;
    - zero_conv 零初始化 -> 起点 = 纯物理先验门(SERA 同款 DNA: 先验主导+可学习修正);
    - 不改 query 选拔路径(P2 只进 value, 不进 enc_score/top-300)。
    """

    def __init__(self, p2_channels=96, hidden_dim=256, gate_clamp=3.0):
        super().__init__()
        self.proj = nn.Conv2d(p2_channels, hidden_dim, 1, bias=False)
        self.norm = nn.BatchNorm2d(hidden_dim)
        self.gate_corr = nn.Conv2d(p2_channels, 1, 1)
        init.zeros_(self.gate_corr.weight)
        init.zeros_(self.gate_corr.bias)
        self.gate_clamp = float(gate_clamp)
        self.last_stats = {}

    def forward(self, p2: torch.Tensor, E: torch.Tensor):
        """-> (tokens [B, Hp*Wp, C], (Hp, Wp))"""
        B, _, Hp, Wp = p2.shape
        e = E.float()
        if e.shape[-2:] != (Hp, Wp):
            e = F.interpolate(e, size=(Hp, Wp), mode='bilinear', align_corners=False)
        gate = e.clamp(0.0, self.gate_clamp).to(p2.dtype) + self.gate_corr(p2)
        v = self.norm(self.proj(p2)) * gate                       # [B,C,Hp,Wp]
        if not self.training:
            self.last_stats = {'gate_mean': float(gate.mean().detach().cpu()),
                               'n_tokens': Hp * Wp}
        return v.flatten(2).transpose(1, 2).contiguous(), (Hp, Wp)


# ----------------------------------------------------------------------------------
# E 臂-2: 4 层级可变形注意力 + P2 层级沉睡偏置
# ----------------------------------------------------------------------------------
class GEARDeformableAttention(MSDeformableAttention):
    """MSDeformableAttention(4 levels) + 末层级(P2)可学习沉睡偏置.

    softmax 前对属于 P2 层级的采样点 logits 加 level_bias(init -6):
    初始 P2 注意力质量 ≈ e^-6 量级(~0.1%), step-0 近似 baseline;
    偏置可学习, 模型自行决定唤醒程度。其余逻辑与基类逐行一致。
    """

    def __init__(self, embed_dim=256, num_heads=8, num_levels=4, num_points=4,
                 method='default', offset_scale=0.5, level_bias_init=-6.0):
        super().__init__(embed_dim, num_heads, num_levels, num_points,
                         method=method, offset_scale=offset_scale)
        self.p2_level_bias = nn.Parameter(
            torch.tensor(float(level_bias_init), dtype=torch.float32))
        self.n_last = self.num_points_list[-1]

    def forward(self, query, reference_points, value, value_spatial_shapes):
        bs, Len_q = query.shape[:2]

        sampling_offsets = self.sampling_offsets(query).reshape(
            bs, Len_q, self.num_heads, sum(self.num_points_list), 2)
        logits = self.attention_weights(query).reshape(
            bs, Len_q, self.num_heads, sum(self.num_points_list))
        # P2 层级沉睡偏置(层级按 num_points_list 顺序拼接, P2 恒为最后一段)
        bias = torch.zeros_like(logits)
        bias[..., -self.n_last:] = self.p2_level_bias.to(logits.dtype)
        attention_weights = F.softmax(logits + bias, dim=-1)

        if reference_points.shape[-1] == 2:
            offset_normalizer = torch.tensor(value_spatial_shapes)
            offset_normalizer = offset_normalizer.flip([1]).reshape(
                1, 1, 1, self.num_levels, 1, 2)
            sampling_locations = reference_points.reshape(
                bs, Len_q, 1, self.num_levels, 1, 2) + sampling_offsets / offset_normalizer
        elif reference_points.shape[-1] == 4:
            num_points_scale = self.num_points_scale.to(dtype=query.dtype).unsqueeze(-1)
            offset = sampling_offsets * num_points_scale \
                * reference_points[:, :, None, :, 2:] * self.offset_scale
            sampling_locations = reference_points[:, :, None, :, :2] + offset
        else:
            raise ValueError(
                f'Last dim of reference_points must be 2 or 4, got {reference_points.shape[-1]}')

        return self.ms_deformable_attn_core(
            value, value_spatial_shapes, sampling_locations, attention_weights,
            self.num_points_list)


# ----------------------------------------------------------------------------------
# G 臂: query 间几何关系偏置 (加性 float attn_mask)
# ----------------------------------------------------------------------------------
class GeoRelationBias(nn.Module):
    """由 query 当前框几何生成自注意力加性偏置.

    特征(逐对, 全部 detach 框): [中心距/平均尺寸(clamp 20), |log尺寸比|(clamp 5), IoU]
    bias_h = γ_h · MLP(feat),  MLP 输出层零初始化 -> step-0 偏置恒 0(严格 baseline)。
    输出 [B*nhead, L, L] float, 供 nn.MultiheadAttention attn_mask 使用。
    """

    def __init__(self, num_heads=8, hidden=16):
        super().__init__()
        self.num_heads = num_heads
        self.mlp = nn.Sequential(
            nn.Linear(3, hidden), nn.SiLU(inplace=True),
            nn.Linear(hidden, 1),
        )
        init.zeros_(self.mlp[-1].weight)
        init.zeros_(self.mlp[-1].bias)
        self.head_gamma = nn.Parameter(torch.ones(num_heads))

    @torch.no_grad()
    def _pair_features(self, boxes: torch.Tensor):
        """boxes [B,L,4] cxcywh(已detach) -> feat [B,L,L,3] fp32.

        数值防护(实战教训): DN 噪声框经边界 clip 后可能出现零宽/零高,
        box_iou 的 inter/union 会产生 0/0=NaN 并经 MLP 污染注意力 ->
        引擎 isfinite 保护跳过所有更新 -> 训练冻死。此处对 wh 下限钳位、
        对 IoU 与最终特征做 nan_to_num 双重防护。
        """
        bx = torch.nan_to_num(boxes.float(), nan=0.0, posinf=1.0, neginf=0.0)
        c = bx[..., :2]
        wh = bx[..., 2:].clamp_min(1e-4)                           # 防零面积
        s = wh.prod(-1).sqrt()                                     # [B,L]
        dist = torch.cdist(c, c)                                   # [B,L,L]
        mean_s = 0.5 * (s.unsqueeze(2) + s.unsqueeze(1))
        f1 = (dist / (mean_s + 1e-4)).clamp(0.0, 20.0)
        f2 = (s.clamp_min(1e-6).log().unsqueeze(2)
              - s.clamp_min(1e-6).log().unsqueeze(1)).abs().clamp(0.0, 5.0)
        xyxy = box_cxcywh_to_xyxy(torch.cat([c, wh], dim=-1))
        ious = torch.stack([box_iou(xyxy[b], xyxy[b])[0] for b in range(bx.shape[0])])
        ious = torch.nan_to_num(ious, nan=0.0).clamp(0.0, 1.0)
        feat = torch.stack([f1, f2, ious], dim=-1)                 # [B,L,L,3]
        return torch.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0)

    def forward(self, boxes: torch.Tensor, dtype=torch.float32):
        B, L, _ = boxes.shape
        feat = self._pair_features(boxes)
        bias = self.mlp(feat).squeeze(-1)                          # [B,L,L]
        bias = bias.unsqueeze(1) * self.head_gamma.view(1, -1, 1, 1)
        # 幅值保险: 防止后期学习把注意力 logits 推爆
        bias = torch.nan_to_num(bias, nan=0.0).clamp(-30.0, 30.0)
        return bias.reshape(B * self.num_heads, L, L).to(dtype)


def count_trainable_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
