"""
SFP-DEIM: Spectral-Faithful Pathways for DEIM (第二篇论文, VisDrone2019)
---------------------------------------------------------------------------------
在 HybridEncoder 基础上加入四个可独立开关的自研创新(消融友好, 全部关闭时与基线严格等价):
  use_wsgd : 创新1 WSGD  小波子带门控下采样, 替换 PAN 的 SCDown
             (engine/extre_module/custom_nn/downsample/WSGD.py)
  use_fdgf : (备选) FDGF  频率解耦门控融合, 替换 FPN/PAN 融合节点的 interpolate/concat
             (engine/extre_module/custom_nn/featurefusion/FDGF.py)
  use_cfpe : 创新2 CFPE  跨尺度频率极化编码器, 将尺度内全局交互扩展到 S3/S4
             (engine/extre_module/custom_nn/transformer/FreqPolaEncoder.py)
  use_wdip : (备选) WDIP  小波打包细节注入(仅P3, 学习门控) —— SERA 的稠密对照消融
             (engine/extre_module/custom_nn/featurefusion/WDIP.py)
  use_sera : 创新3 SERA  结构证据路由与分配: P2 细节按零参数持续性先验竞争分配注入 P3/P4/P5
             (engine/extre_module/custom_nn/featurefusion/SERA.py)
  use_wdip / use_sera 启用时要求 HGNetv2.return_idx=[0,1,2,3], backbone 额外输出
  P2(96ch@s4); 金字塔仍为 3 层, decoder 不变。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core import register
from .hybrid_encoder import HybridEncoder

from engine.extre_module.custom_nn.downsample.WSGD import WSGD
from engine.extre_module.custom_nn.featurefusion.FDGF import FDGF_TopDown, FDGF_BottomUp
from engine.extre_module.custom_nn.featurefusion.WDIP import WDIP
from engine.extre_module.custom_nn.featurefusion.SERA import SERA
from engine.extre_module.custom_nn.featurefusion.BDR import BDR
from engine.extre_module.custom_nn.featurefusion.BDRV2 import BDRV2
from engine.extre_module.custom_nn.transformer.FreqPolaEncoder import FreqPolaEncoderLayer

__all__ = ['HybridEncoder_SFP']


@register()
class HybridEncoder_SFP(HybridEncoder):

    def __init__(self,
                 in_channels=[512, 1024, 2048],
                 feat_strides=[8, 16, 32],
                 hidden_dim=256,
                 nhead=8,
                 dim_feedforward=1024,
                 dropout=0.0,
                 enc_act='gelu',
                 use_encoder_idx=[2],
                 num_encoder_layers=1,
                 pe_temperature=10000,
                 expansion=1.0,
                 depth_mult=1.0,
                 act='silu',
                 eval_spatial_size=None,
                 version='dfine',
                 # ---- SFP 创新开关 ----
                 use_wsgd=True,
                 use_fdgf=True,
                 use_cfpe=True,
                 use_wdip=False,
                 use_sera=False,
                 use_bdr=False,
                 use_bdrv2=False,
                 # ---- 创新超参 ----
                 wsgd_num_freq=8,        # WSGD 多频 DCT 基底数
                 wsgd_reduction=8,       # WSGD 门控 MLP 压缩率
                 fdgf_reduction=8,       # FDGF 自底向上门控压缩率
                 cfpe_levels=[0, 1],     # CFPE 作用层级(0=S3, 1=S4); S5 保留原 AIFI
                 cfpe_ffn_dim=256,       # CFPE 瘦身 FFN 维度(建议 AIFI 的 1/4)
                 wdip_p2_channels=96,    # WDIP/SERA: backbone P2 通道数(HGNetv2-B2 stage1=96)
                 wdip_reduction=8,       # WDIP 双门控压缩率
                 sera_alloc_mode='full', # SERA 分配模式: full(先验+修正)/prior(仅先验)/learned(仅学习)
                 sera_tau=1.0,           # SERA 竞争温度初值(可学习)
                 bdr_tau=1.0,            # BDR 跨方向竞争温度初值(可学习)
                 bdr_sfb_mode=False,     # BDR 对照臂: 退化为 EdgeFusionNet ScaleFusion Block 门控
                 bdr_detach_gate=False,  # BDR 缺口图是否阻断梯度
                 bdrv2_route_dim=64,      # BDR-V2 共享低维路由空间
                 bdrv2_tau=1.0,           # BDR-V2 方向/NULL 竞争温度
                 bdrv2_null_bias=0.5,     # BDR-V2 NULL route 起点保守偏置
                 bdrv2_demand_bias=2.0,   # D=1-sigmoid(.) 起点约 0.119
                 bdrv2_detach_demand=False,
                 bdrv2_delta_supply=True, # True: 注入 source-target 互补残差
                 emit_uerd_pack=False,   # 为 UERD/WISE 解码器输出 {'p2','E'}(需 return_idx=[0,1,2,3])
                 wsgd_alloc_gate=False,  # WISE 结构臂: WSGD 的分配感知保全门(需 emit_uerd_pack)
                 ):
        super().__init__(in_channels, feat_strides, hidden_dim, nhead, dim_feedforward,
                         dropout, enc_act, use_encoder_idx, num_encoder_layers,
                         pe_temperature, expansion, depth_mult, act, eval_spatial_size, version)
        self.use_wsgd = use_wsgd
        self.use_fdgf = use_fdgf
        self.use_cfpe = use_cfpe
        self.use_wdip = use_wdip
        self.use_sera = use_sera
        self.use_bdr = use_bdr
        self.use_bdrv2 = use_bdrv2
        assert not (use_bdr and use_bdrv2), 'use_bdr 与 use_bdrv2 不能同时开启；请做独立公平对比'
        self.cfpe_levels = list(cfpe_levels)

        num_fusion = len(in_channels) - 1

        # 创新1: WSGD 替换 PAN 下采样(SCDown)
        if use_wsgd:
            self.downsample_convs = nn.ModuleList([
                WSGD(hidden_dim, hidden_dim, reduction=wsgd_reduction, num_freq=wsgd_num_freq)
                for _ in range(num_fusion)
            ])

        # 创新2: FDGF 替换 FPN/PAN 融合节点的 interpolate+concat / concat
        if use_fdgf:
            self.fdgf_td = nn.ModuleList([FDGF_TopDown(hidden_dim) for _ in range(num_fusion)])
            self.fdgf_bu = nn.ModuleList([FDGF_BottomUp(hidden_dim, reduction=fdgf_reduction)
                                          for _ in range(num_fusion)])

        # 创新3: CFPE 为 S3/S4 提供 O(N) 尺度内全局交互
        if use_cfpe:
            self.cfpe_encoders = nn.ModuleList([
                FreqPolaEncoderLayer(hidden_dim, nhead=nhead, dim_feedforward=cfpe_ffn_dim,
                                     dropout=dropout, activation=enc_act)
                for _ in self.cfpe_levels
            ])

        # 创新4: WDIP 将 stride-4 P2 证据无损注入 S3(要求 backbone 额外输出 P2)
        if use_wdip:
            self.wdip = WDIP(wdip_p2_channels, hidden_dim, reduction=wdip_reduction)

        # 创新3(终版): SERA 结构证据路由与分配(P2 -> P3/P4/P5, 要求 backbone 额外输出 P2)
        if use_sera:
            self.sera = SERA(wdip_p2_channels, hidden_dim,
                             alloc_mode=sera_alloc_mode, tau_init=sera_tau)

        # 创新4 BDR: 双向缺口路由(作用于 PAN 输出的 P3/P4/P5, 与 SERA 缺口/证据互补)
        if use_bdr:
            self.bdr = BDR(hidden_dim, num_levels=len(in_channels), tau_init=bdr_tau,
                           sfb_mode=bdr_sfb_mode, detach_gate=bdr_detach_gate)

        # BDR-V2: demand-supply compatibility + NULL route + low-rank complementary supply
        if use_bdrv2:
            self.bdrv2 = BDRV2(hidden_dim, num_levels=len(in_channels),
                               route_dim=bdrv2_route_dim, tau_init=bdrv2_tau,
                               null_bias=bdrv2_null_bias, demand_bias=bdrv2_demand_bias,
                               detach_demand=bdrv2_detach_demand,
                               delta_supply=bdrv2_delta_supply)

        # 创新4 UERD/WISE 支撑: 输出 P2 与零参数证据给解码器(不依赖 SERA, 可独立启用)
        self.emit_uerd_pack = emit_uerd_pack
        self.wsgd_alloc_gate = wsgd_alloc_gate
        if wsgd_alloc_gate:
            assert use_wsgd and emit_uerd_pack, 'wsgd_alloc_gate 需要 use_wsgd 与 emit_uerd_pack'
        if emit_uerd_pack and not use_sera:
            from engine.extre_module.custom_nn.downsample.WSGD import HaarDWT2d
            self.uerd_dwt = HaarDWT2d(wdip_p2_channels)

    def forward(self, feats):
        # WDIP/SERA/UERD 启用时 backbone 返回 [P2, S3, S4, S5], 先取出 P2
        p2 = None
        if self.use_wdip or self.use_sera or self.emit_uerd_pack:
            assert len(feats) == len(self.in_channels) + 1, \
                'use_wdip/use_sera/emit_uerd_pack 需要 HGNetv2.return_idx=[0,1,2,3] 以输出 stride-4 P2'
            p2, feats = feats[0], feats[1:]
        assert len(feats) == len(self.in_channels)
        proj_feats = [self.input_proj[i](feat) for i, feat in enumerate(feats)]

        # ---- 创新4 WDIP: P2 细节注入 S3(先于全局交互, 让 CFPE/AIFI 看到增强后的令牌) ----
        if self.use_wdip:
            proj_feats[0] = self.wdip(proj_feats[0], p2)

        # ---- 创新3 SERA: P2 细节按持续性先验竞争分配注入 P3/P4/P5 ----
        if self.use_sera:
            proj_feats = self.sera(proj_feats, p2)

        # ---- UERD/WISE 支撑: 打包 P2 + 证据; WISE 结构臂再从证据分解出深层份额带 ----
        self._wise_cond = None
        if self.emit_uerd_pack:
            if self.use_sera:
                E = self.sera.last_evidence
            else:
                from engine.extre_module.custom_nn.featurefusion.SERA import wavelet_evidence
                E = wavelet_evidence(self.uerd_dwt, p2)
                if E.shape[-2:] != proj_feats[0].shape[-2:]:
                    E = F.interpolate(E, size=proj_feats[0].shape[-2:],
                                      mode='bilinear', align_corners=False)
                E = E.detach()
            self.uerd_pack = {'p2': p2, 'E': E}
            if self.wsgd_alloc_gate:
                # 拉普拉斯分解(与 SERA 先验同式, 零参数): b4=中尺度出生份额, b5=粗尺度存活份额
                Ef = E.float()
                e4 = F.interpolate(F.avg_pool2d(Ef, 2), size=Ef.shape[-2:], mode='nearest')
                e5 = F.interpolate(F.avg_pool2d(Ef, 4), size=Ef.shape[-2:], mode='nearest')
                self._wise_cond = (F.relu(e4 - e5).detach(), e5.detach())

        # ---- 原 AIFI: S5 尺度内全局交互(保持与基线一致) ----
        if self.num_encoder_layers > 0:
            for i, enc_ind in enumerate(self.use_encoder_idx):
                h, w = proj_feats[enc_ind].shape[2:]
                src_flatten = proj_feats[enc_ind].flatten(2).permute(0, 2, 1)
                if self.training or self.eval_spatial_size is None:
                    pos_embed = self.build_2d_sincos_position_embedding(
                        w, h, self.hidden_dim, self.pe_temperature).to(src_flatten.device)
                else:
                    pos_embed = getattr(self, f'pos_embed{enc_ind}', None).to(src_flatten.device)
                memory = self.encoder[i](src_flatten, pos_embed=pos_embed)
                proj_feats[enc_ind] = memory.permute(0, 2, 1).reshape(
                    -1, self.hidden_dim, h, w).contiguous()

        # ---- 创新3 CFPE: S3/S4 频率补偿线性全局交互 ----
        if self.use_cfpe:
            for i, lvl in enumerate(self.cfpe_levels):
                h, w = proj_feats[lvl].shape[2:]
                src_flatten = proj_feats[lvl].flatten(2).permute(0, 2, 1)
                pos_embed = self.build_2d_sincos_position_embedding(
                    w, h, self.hidden_dim, self.pe_temperature).to(src_flatten.device)
                memory = self.cfpe_encoders[i](src_flatten, h, w, pos_embed=pos_embed)
                proj_feats[lvl] = memory.permute(0, 2, 1).reshape(
                    -1, self.hidden_dim, h, w).contiguous()

        # ---- FPN 自顶向下 ----
        inner_outs = [proj_feats[-1]]
        for idx in range(len(self.in_channels) - 1, 0, -1):
            feat_heigh = inner_outs[0]
            feat_low = proj_feats[idx - 1]
            feat_heigh = self.lateral_convs[len(self.in_channels) - 1 - idx](feat_heigh)
            inner_outs[0] = feat_heigh
            if self.use_fdgf:  # 创新2: 低频语义门控 + 高频直通 + DySample 上采样
                fused = self.fdgf_td[len(self.in_channels) - 1 - idx](feat_low, feat_heigh)
            else:
                upsample_feat = F.interpolate(feat_heigh, scale_factor=2., mode='nearest')
                fused = torch.concat([upsample_feat, feat_low], dim=1)
            inner_out = self.fpn_blocks[len(self.in_channels) - 1 - idx](fused)
            inner_outs.insert(0, inner_out)

        # ---- PAN 自底向上 ----
        outs = [inner_outs[0]]
        for idx in range(len(self.in_channels) - 1):
            feat_low = outs[-1]
            feat_height = inner_outs[idx + 1]
            if self.use_wsgd and self._wise_cond is not None:   # 创新1 WSGD + WISE 分配感知门
                downsample_feat = self.downsample_convs[idx](feat_low, cond=self._wise_cond[idx])
            else:
                downsample_feat = self.downsample_convs[idx](feat_low)  # 创新1: WSGD / 基线 SCDown
            if self.use_fdgf:  # 创新2: 高频门控抑噪上行 + 低频直通
                fused = self.fdgf_bu[idx](downsample_feat, feat_height)
            else:
                fused = torch.concat([downsample_feat, feat_height], dim=1)
            out = self.pan_blocks[idx](fused)
            outs.append(out)

        # ---- 创新4 BDR: 双向缺口路由(金字塔各层按自身缺口跨方向竞争取信息) ----
        if self.use_bdr:
            outs = self.bdr(outs)

        # ---- BDR-V2: 需求-供给匹配式双向补偿 ----
        if self.use_bdrv2:
            outs = self.bdrv2(outs)

        return outs
