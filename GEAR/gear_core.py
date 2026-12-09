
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


class P2ValueAdapter(nn.Module):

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
        B, _, Hp, Wp = p2.shape
        e = E.float()
        if e.shape[-2:] != (Hp, Wp):
            e = F.interpolate(e, size=(Hp, Wp), mode='bilinear', align_corners=False)
        gate = e.clamp(0.0, self.gate_clamp).to(p2.dtype) + self.gate_corr(p2)
        v = self.norm(self.proj(p2)) * gate
        if not self.training:
            self.last_stats = {'gate_mean': float(gate.mean().detach().cpu()),
                               'n_tokens': Hp * Wp}
        return v.flatten(2).transpose(1, 2).contiguous(), (Hp, Wp)


class GEARDeformableAttention(MSDeformableAttention):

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


class GeoRelationBias(nn.Module):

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
        bx = torch.nan_to_num(boxes.float(), nan=0.0, posinf=1.0, neginf=0.0)
        c = bx[..., :2]
        wh = bx[..., 2:].clamp_min(1e-4)
        s = wh.prod(-1).sqrt()
        dist = torch.cdist(c, c)
        mean_s = 0.5 * (s.unsqueeze(2) + s.unsqueeze(1))
        f1 = (dist / (mean_s + 1e-4)).clamp(0.0, 20.0)
        f2 = (s.clamp_min(1e-6).log().unsqueeze(2)
              - s.clamp_min(1e-6).log().unsqueeze(1)).abs().clamp(0.0, 5.0)
        xyxy = box_cxcywh_to_xyxy(torch.cat([c, wh], dim=-1))
        ious = torch.stack([box_iou(xyxy[b], xyxy[b])[0] for b in range(bx.shape[0])])
        ious = torch.nan_to_num(ious, nan=0.0).clamp(0.0, 1.0)
        feat = torch.stack([f1, f2, ious], dim=-1)
        return torch.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0)

    def forward(self, boxes: torch.Tensor, dtype=torch.float32):
        B, L, _ = boxes.shape
        feat = self._pair_features(boxes)
        bias = self.mlp(feat).squeeze(-1)
        bias = bias.unsqueeze(1) * self.head_gamma.view(1, -1, 1, 1)
        bias = torch.nan_to_num(bias, nan=0.0).clamp(-30.0, 30.0)
        return bias.reshape(B * self.num_heads, L, L).to(dtype)


def count_trainable_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
