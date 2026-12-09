from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from engine.core import register
from engine.deim.hybrid_encoder_sfp import HybridEncoder_SFP
from CFPE_FULL_DCAR.cfpe_full_dcar_core import CFPEFullDCARCore
from CFPE_FULL_DCAR.corefix import CFPECoreFix


@register()
class CFPEFullDCARHybridEncoder(HybridEncoder_SFP):
    """
    Accuracy-first DCAR experiment:
      SERA -> AIFI / [CFPE + true Q-PE + FCG] -> Full V3R with DCAR(P4->P3) -> FPN/PAN

    - Original CFPE remains.
    - Original WaveletHFGate remains.
    - Q-PE is injected into the discovered actual query projection by hooks.
    - Factorized coherence is only a small complementary residual.
    - V3R is identical to the current GPU1 experiment.
    """
    def __init__(
        self,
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
        use_wsgd=True,
        use_fdgf=True,
        use_cfpe=True,
        use_wdip=False,
        use_sera=False,
        wsgd_num_freq=8,
        wsgd_reduction=8,
        fdgf_reduction=8,
        cfpe_levels=[0, 1],
        cfpe_ffn_dim=256,
        wdip_p2_channels=96,
        wdip_reduction=8,
        sera_alloc_mode='full',
        sera_tau=1.0,
        emit_uerd_pack=False,
        wsgd_alloc_gate=False,

        # V3R: keep identical to GPU1 reference.
        v3r_enabled=True,
        v3r_p2_scale=0.025,
        v3r_morph_scale=0.020,
        v3r_p4_context_scale=0.020,
        v3r_p5_p4_scale=0.015,
        v3r_p4_p3_scale=0.015,
        v3r_router_hidden=64,
        v3r_align_hidden=64,
        v3r_max_offset_px=2.0,

        # DCAR: ONLY P4->P3 routing changes. Parameter-free.
        dcar_spatial_lambda=0.50,
        dcar_channel_lambda=0.25,
        dcar_protect_floor=0.35,
        dcar_eps=1e-6,

        # CoreFix.
        corefix_enabled=True,
        qpe_p3_init=0.10,
        qpe_p4_init=0.08,
        qpe_limit=0.50,
        fcg_p3_scale=0.015,
        fcg_p4_scale=0.005,
        fcg_hidden=64,
        fcg_win=5,
        fcg_spatial_amp=0.35,
        print_contract=True,
    ):
        super().__init__(
            in_channels=in_channels,
            feat_strides=feat_strides,
            hidden_dim=hidden_dim,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            enc_act=enc_act,
            use_encoder_idx=use_encoder_idx,
            num_encoder_layers=num_encoder_layers,
            pe_temperature=pe_temperature,
            expansion=expansion,
            depth_mult=depth_mult,
            act=act,
            eval_spatial_size=eval_spatial_size,
            version=version,
            use_wsgd=use_wsgd,
            use_fdgf=use_fdgf,
            use_cfpe=use_cfpe,
            use_wdip=use_wdip,
            use_sera=use_sera,
            wsgd_num_freq=wsgd_num_freq,
            wsgd_reduction=wsgd_reduction,
            fdgf_reduction=fdgf_reduction,
            cfpe_levels=cfpe_levels,
            cfpe_ffn_dim=cfpe_ffn_dim,
            wdip_p2_channels=wdip_p2_channels,
            wdip_reduction=wdip_reduction,
            sera_alloc_mode=sera_alloc_mode,
            sera_tau=sera_tau,
            emit_uerd_pack=emit_uerd_pack,
            wsgd_alloc_gate=wsgd_alloc_gate,
        )
        if not use_cfpe:
            raise ValueError("CoreFix requires original CFPE: use_cfpe=True")
        if not use_sera:
            raise ValueError("This parallel experiment uses the same SERA+CFPE base: use_sera=True")
        if list(cfpe_levels) != [0, 1]:
            raise ValueError(f"Expected P3/P4 CFPE levels [0,1], got {cfpe_levels}")

        self.v3r_enabled = bool(v3r_enabled)
        self.corefix_enabled = bool(corefix_enabled)
        self.print_contract = bool(print_contract)
        self._contract_printed = False

        self.v3r = CFPEFullDCARCore(
            p2_channels=wdip_p2_channels,
            dim=hidden_dim,
            p2_scale=v3r_p2_scale,
            morph_scale=v3r_morph_scale,
            p4_context_scale=v3r_p4_context_scale,
            p5_p4_scale=v3r_p5_p4_scale,
            p4_p3_scale=v3r_p4_p3_scale,
            router_hidden=v3r_router_hidden,
            align_hidden=v3r_align_hidden,
            max_offset_px=v3r_max_offset_px,
            dcar_spatial_lambda=dcar_spatial_lambda,
            dcar_channel_lambda=dcar_channel_lambda,
            dcar_protect_floor=dcar_protect_floor,
            dcar_eps=dcar_eps,
        )

        # Strict discovery happens here. If this cannot identify true Q/QK/QKV,
        # model construction stops before any training.
        self.corefix = CFPECoreFix(
            self.cfpe_encoders,
            dim=hidden_dim,
            qpe_init=(qpe_p3_init, qpe_p4_init),
            qpe_limit=qpe_limit,
            fcg_scale=(fcg_p3_scale, fcg_p4_scale),
            fcg_hidden=fcg_hidden,
            fcg_win=fcg_win,
            fcg_spatial_amp=fcg_spatial_amp,
        )

    def forward(self, feats):
        p2 = None
        if self.use_wdip or self.use_sera or self.emit_uerd_pack:
            assert len(feats) == len(self.in_channels) + 1, \
                'use_wdip/use_sera/emit_uerd_pack requires HGNetv2.return_idx=[0,1,2,3]'
            p2, feats = feats[0], feats[1:]

        assert len(feats) == len(self.in_channels)
        proj_feats = [self.input_proj[i](feat) for i, feat in enumerate(feats)]

        if self.use_wdip:
            proj_feats[0] = self.wdip(proj_feats[0], p2)

        if self.use_sera:
            proj_feats = self.sera(proj_feats, p2)

        self._wise_cond = None
        if self.emit_uerd_pack:
            if self.use_sera:
                E = self.sera.last_evidence
            else:
                from engine.extre_module.custom_nn.featurefusion.SERA import wavelet_evidence
                E = wavelet_evidence(self.uerd_dwt, p2)
            if E.shape[-2:] != proj_feats[0].shape[-2:]:
                E = F.interpolate(E, size=proj_feats[0].shape[-2:], mode='bilinear', align_corners=False)
            E = E.detach()
            self.uerd_pack = {'p2': p2, 'E': E}
            if self.wsgd_alloc_gate:
                Ef = E.float()
                e4 = F.interpolate(F.avg_pool2d(Ef, 2), size=Ef.shape[-2:], mode='nearest')
                e5 = F.interpolate(F.avg_pool2d(Ef, 4), size=Ef.shape[-2:], mode='nearest')
                self._wise_cond = (F.relu(e4 - e5).detach(), e5.detach())

        # Original AIFI.
        if self.num_encoder_layers > 0:
            for i, enc_ind in enumerate(self.use_encoder_idx):
                h, w = proj_feats[enc_ind].shape[2:]
                src_flatten = proj_feats[enc_ind].flatten(2).permute(0, 2, 1)
                if self.training or self.eval_spatial_size is None:
                    pos_embed = self.build_2d_sincos_position_embedding(
                        w, h, self.hidden_dim, self.pe_temperature
                    ).to(src_flatten.device)
                else:
                    pos_embed = getattr(self, f'pos_embed{enc_ind}', None).to(src_flatten.device)
                memory = self.encoder[i](src_flatten, pos_embed=pos_embed)
                proj_feats[enc_ind] = memory.permute(0, 2, 1).reshape(
                    -1, self.hidden_dim, h, w
                ).contiguous()

        # Original CFPE + TRUE query PE + factorized coherence correction.
        if self.use_cfpe:
            for i, lvl in enumerate(self.cfpe_levels):
                h, w = proj_feats[lvl].shape[2:]
                src_flatten = proj_feats[lvl].flatten(2).permute(0, 2, 1)
                pos_embed = self.build_2d_sincos_position_embedding(
                    w, h, self.hidden_dim, self.pe_temperature
                ).to(src_flatten.device)

                if self.corefix_enabled:
                    with self.corefix.qpe[i].use(pos_embed):
                        memory = self.cfpe_encoders[i](
                            src_flatten, h, w, pos_embed=pos_embed
                        )
                    memory = self.corefix.fcg[i](
                        src_flatten, memory, h, w
                    )
                else:
                    memory = self.cfpe_encoders[i](
                        src_flatten, h, w, pos_embed=pos_embed
                    )

                proj_feats[lvl] = memory.permute(0, 2, 1).reshape(
                    -1, self.hidden_dim, h, w
                ).contiguous()

        # Same V3R as GPU1 run.
        if self.v3r_enabled:
            if p2 is None:
                raise RuntimeError("V3R requires raw P2.")
            proj_feats[0], proj_feats[1], proj_feats[2] = self.v3r(
                p2, proj_feats[0], proj_feats[1], proj_feats[2]
            )

        if self.print_contract and not self._contract_printed:
            print(
                "[CFPE-FULL-DCAR] contract | "
                f"P2={None if p2 is None else tuple(p2.shape)} | "
                f"proj={[tuple(x.shape) for x in proj_feats]} | "
                f"SERA={self.use_sera} | CFPE={self.use_cfpe} | "
                f"CoreFix={self.corefix_enabled} | V3R={self.v3r_enabled} | "
                f"QPE={self.corefix.describe()['qpe']} | "
                "order=SERA->AIFI/[CFPE+QPE+FCG]->V3R[DCAR:P4->P3]->FPN/PAN | "
                "SERA_explicit_conditioning=False"
            )
            self._contract_printed = True

        # Original FPN.
        inner_outs = [proj_feats[-1]]
        for idx in range(len(self.in_channels) - 1, 0, -1):
            feat_heigh = inner_outs[0]
            feat_low = proj_feats[idx - 1]
            feat_heigh = self.lateral_convs[len(self.in_channels) - 1 - idx](feat_heigh)
            inner_outs[0] = feat_heigh

            if self.use_fdgf:
                fused = self.fdgf_td[len(self.in_channels) - 1 - idx](feat_low, feat_heigh)
            else:
                upsample_feat = F.interpolate(feat_heigh, scale_factor=2, mode='nearest')
                if upsample_feat.shape[-2:] != feat_low.shape[-2:]:
                    upsample_feat = F.interpolate(feat_heigh, size=feat_low.shape[-2:], mode='nearest')
                fused = torch.concat([upsample_feat, feat_low], dim=1)

            inner_out = self.fpn_blocks[len(self.in_channels) - 1 - idx](fused)
            inner_outs.insert(0, inner_out)

        # Original PAN.
        outs = [inner_outs[0]]
        for idx in range(len(self.in_channels) - 1):
            feat_low = outs[-1]
            feat_height = inner_outs[idx + 1]
            if self.use_wsgd and self._wise_cond is not None:
                downsample_feat = self.downsample_convs[idx](feat_low, cond=self._wise_cond[idx])
            else:
                downsample_feat = self.downsample_convs[idx](feat_low)

            if self.use_fdgf:
                fused = self.fdgf_bu[idx](downsample_feat, feat_height)
            else:
                fused = torch.concat([downsample_feat, feat_height], dim=1)

            out = self.pan_blocks[idx](fused)
            outs.append(out)

        return outs
