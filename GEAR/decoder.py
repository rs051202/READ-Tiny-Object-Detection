"""
GEAR 解码器: GEARDFINETransformer / GEARTransformerDecoder / GEARDecoderLayer
=====================================================================================
非破坏式: 不修改 engine/deim/dfine_decoder.py。

- GEARDecoderLayer: 基类逐行拷贝的 forward, 两处新增 ——
    自注意力: attn_mask 并入 G 臂几何偏置(零初始化, step-0 严格等价);
    交叉注意力: 换成 GEARDeformableAttention(4 层级 + P2 沉睡偏置)。
- GEARTransformerDecoder: value 构造前把 P2 令牌(证据门控)拼为第 4 层级;
    其余(FDR/LQE/逐层精炼)与基类逐行一致。query 选拔路径不碰 P2。
- GEARDFINETransformer: forward 拷贝基类, 走 deim.py 的 uerd_pack 接口取 P2+E;
    监督端用原版 DEIMCriterion(配置里不换 criterion)。

step-0 契约: G 臂逐位等价(γ·MLP 零初始化); E 臂近似等价(P2 层级 logits
初始 -6, 注意力质量 ~0.1%)。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from engine.core import register
from engine.deim.dfine_decoder import (DFINETransformer, TransformerDecoder,
                                       TransformerDecoderLayer)
from engine.deim.denoising import get_contrastive_denoising_training_group
from engine.deim.dfine_utils import weighting_function, distance2bbox
from engine.deim.utils import inverse_sigmoid
from GEAR.gear_core import (P2ValueAdapter, GEARDeformableAttention,
                            GeoRelationBias, count_trainable_params)

__all__ = ['GEARDFINETransformer']


class GEARDecoderLayer(TransformerDecoderLayer):
    """TransformerDecoderLayer + G臂(自注意力几何偏置) + E臂(4层级交叉注意力)."""

    def __init__(self, d_model=256, n_head=8, dim_feedforward=1024, dropout=0.,
                 activation='relu', n_levels=4, n_points=4,
                 cross_attn_method='default', layer_scale=None,
                 use_geo=True, geo_hidden=16,
                 use_evalue=True, level_bias_init=-6.0):
        super().__init__(d_model, n_head, dim_feedforward, dropout, activation,
                         n_levels, n_points, cross_attn_method=cross_attn_method,
                         layer_scale=layer_scale)
        d_eff = d_model if layer_scale is None else round(layer_scale * d_model)
        if use_evalue:
            # E 臂: 换成带 P2 沉睡偏置的 4 层级可变形注意力
            self.cross_attn = GEARDeformableAttention(
                d_eff, n_head, n_levels, n_points, method=cross_attn_method,
                level_bias_init=level_bias_init)
        self.geo = GeoRelationBias(n_head, geo_hidden) if use_geo else None

    def forward(self, target, reference_points, value, spatial_shapes,
                attn_mask=None, query_pos_embed=None):
        # ---- 自注意力 (+ G 臂几何偏置) ----
        q = k = self.with_pos_embed(target, query_pos_embed)
        sa_mask = attn_mask
        if self.geo is not None:
            boxes = reference_points[:, :, 0, :]            # [B,L,4] 已 detach
            geo = self.geo(boxes, dtype=q.dtype)            # [B*nhead,L,L]
            if attn_mask is not None:
                am = attn_mask.unsqueeze(0) if attn_mask.dim() == 2 else attn_mask
                if attn_mask.dtype == torch.bool:
                    geo = geo.masked_fill(am, float('-inf'))
                else:
                    geo = geo + am.to(geo.dtype)
            sa_mask = geo
        target2, _ = self.self_attn(q, k, value=target, attn_mask=sa_mask)
        target = target + self.dropout1(target2)
        target = self.norm1(target)

        # ---- 交叉注意力 (E 臂在 cross_attn 内部) ----
        target2 = self.cross_attn(
            self.with_pos_embed(target, query_pos_embed),
            reference_points, value, spatial_shapes)
        target = self.gateway(target, self.dropout2(target2))

        # ---- FFN ----
        target2 = self.forward_ffn(target)
        target = target + self.dropout4(target2)
        target = self.norm3(target.clamp(min=-65504, max=65504))
        return target


class GEARTransformerDecoder(TransformerDecoder):
    """TransformerDecoder + E臂 value 扩展. 原逻辑逐行保留."""

    def __init__(self, hidden_dim, decoder_layer, decoder_layer_wide, num_layers,
                 num_head, reg_max, reg_scale, up, eval_idx=-1, layer_scale=2,
                 act='relu', adapter: P2ValueAdapter = None, print_contract=True):
        super().__init__(hidden_dim, decoder_layer, decoder_layer_wide, num_layers,
                         num_head, reg_max, reg_scale, up, eval_idx, layer_scale,
                         act=act)
        self.adapter = adapter                  # None = E 臂关闭(3层级)
        self.print_contract = bool(print_contract)
        self._contract_printed = False

    def _print_contract_once(self, n_p2_tokens):
        if not self.print_contract or self._contract_printed:
            return
        ca = self.layers[-1].cross_attn
        n_new = 0
        for ly in self.layers:
            if isinstance(ly.cross_attn, GEARDeformableAttention):
                base_pts = sum(ly.cross_attn.num_points_list[:-1])
                ext_pts = sum(ly.cross_attn.num_points_list)
                h = ly.cross_attn.num_heads
                d = ly.cross_attn.embed_dim
                n_new += (d * h * ext_pts * 3 + h * ext_pts * 3) \
                    - (d * h * base_pts * 3 + h * base_pts * 3) + 1
            if getattr(ly, 'geo', None) is not None:
                n_new += count_trainable_params(ly.geo)
        n_adapter = 0 if self.adapter is None else count_trainable_params(self.adapter)
        print(
            "[GEAR] contract | "
            f"E-arm={'off' if self.adapter is None else f'P2tokens={n_p2_tokens}'} "
            f"level_bias={float(ca.p2_level_bias.detach()) if isinstance(ca, GEARDeformableAttention) else None} | "
            f"G-arm={'on' if getattr(self.layers[-1], 'geo', None) is not None else 'off'} | "
            f"new_params attn+geo~{n_new} + adapter~{n_adapter} | "
            "order=[perLayer: SelfAttn+GeoBias -> CrossAttn(P3/P4/P5/+P2_sleeping) -> FFN] | "
            "query_select=UNCHANGED | supervision=UNCHANGED | "
            "step0: G-arm exact, E-arm ~0.1% mass"
        )
        self._contract_printed = True

    def forward(self,
                target,
                ref_points_unact,
                memory,
                spatial_shapes,
                bbox_head,
                score_head,
                query_pos_head,
                pre_bbox_head,
                integral,
                up,
                reg_scale,
                attn_mask=None,
                memory_mask=None,
                dn_meta=None,
                p2_pack=None):
        output = target
        output_detach = pred_corners_undetach = 0

        # ---- E 臂: P2 证据门控令牌 拼为 value 第 4 层级 ----
        if self.adapter is not None:
            if p2_pack is None or p2_pack[0] is None:
                raise RuntimeError(
                    'GEAR E-arm requires P2 via uerd_pack: '
                    'set emit_uerd_pack: True on the encoder config.')
            p2, E = p2_pack
            p2_tokens, (hp, wp) = self.adapter(p2, E)
            memory_v = torch.cat([memory, p2_tokens], dim=1)
            shapes_v = list(spatial_shapes) + [[hp, wp]]
            self._print_contract_once(hp * wp)
        else:
            memory_v, shapes_v = memory, list(spatial_shapes)
            self._print_contract_once(0)

        value = self.value_op(memory_v, None, None, memory_mask, shapes_v)

        dec_out_bboxes = []
        dec_out_logits = []
        dec_out_pred_corners = []
        dec_out_refs = []
        if not hasattr(self, 'project'):
            project = weighting_function(self.reg_max, up, reg_scale)
        else:
            project = self.project

        ref_points_detach = F.sigmoid(ref_points_unact)

        for i, layer in enumerate(self.layers):
            ref_points_input = ref_points_detach.unsqueeze(2)
            query_pos_embed = query_pos_head(ref_points_detach).clamp(min=-10, max=10)

            if i >= self.eval_idx + 1 and self.layer_scale > 1:
                query_pos_embed = F.interpolate(query_pos_embed, scale_factor=self.layer_scale)
                value = self.value_op(memory_v, None, query_pos_embed.shape[-1],
                                      memory_mask, shapes_v)
                output = F.interpolate(output, size=query_pos_embed.shape[-1])
                output_detach = output.detach()

            output = layer(output, ref_points_input, value, shapes_v,
                           attn_mask, query_pos_embed)

            if i == 0:
                pre_bboxes = F.sigmoid(pre_bbox_head(output) + inverse_sigmoid(ref_points_detach))
                pre_scores = score_head[0](output)
                ref_points_initial = pre_bboxes.detach()

            pred_corners = bbox_head[i](output + output_detach) + pred_corners_undetach
            inter_ref_bbox = distance2bbox(ref_points_initial,
                                           integral(pred_corners, project), reg_scale)

            if self.training or i == self.eval_idx:
                scores = score_head[i](output)
                scores = self.lqe_layers[i](scores, pred_corners)
                dec_out_logits.append(scores)
                dec_out_bboxes.append(inter_ref_bbox)
                dec_out_pred_corners.append(pred_corners)
                dec_out_refs.append(ref_points_initial)

                if not self.training:
                    break

            pred_corners_undetach = pred_corners
            ref_points_detach = inter_ref_bbox.detach()
            output_detach = output.detach()

        return torch.stack(dec_out_bboxes), torch.stack(dec_out_logits), \
               torch.stack(dec_out_pred_corners), torch.stack(dec_out_refs), \
               pre_bboxes, pre_scores


@register()
class GEARDFINETransformer(DFINETransformer):
    """DFINETransformer + GEAR(几何-证据感知可靠解码).

    - accepts_uerd_pack=True: 经 deim.py 透传取 P2 + SERA 证据;
    - E 臂: 解码器 value 扩到 4 层级(P2 沉睡接入), query 选拔不变;
    - G 臂: query 自注意力几何偏置(零初始化);
    - criterion 用原版 DEIMCriterion, 监督端零改动。
    消融: gear_use_evalue / gear_use_geo 两开关(仅E / 仅G / 全量)。
    """
    __share__ = ['num_classes', 'eval_spatial_size']
    accepts_uerd_pack = True

    def __init__(self,
                 num_classes=80,
                 hidden_dim=256,
                 num_queries=300,
                 feat_channels=[512, 1024, 2048],
                 feat_strides=[8, 16, 32],
                 num_levels=3,
                 num_points=4,
                 nhead=8,
                 num_layers=6,
                 dim_feedforward=1024,
                 dropout=0.,
                 activation="relu",
                 num_denoising=100,
                 label_noise_ratio=0.5,
                 box_noise_scale=1.0,
                 learn_query_content=False,
                 eval_spatial_size=None,
                 eval_idx=-1,
                 eps=1e-2,
                 aux_loss=True,
                 cross_attn_method='default',
                 query_select_method='default',
                 reg_max=32,
                 reg_scale=4.,
                 layer_scale=1,
                 mlp_act='relu',
                 # ---- GEAR 专属 ----
                 gear_use_evalue=True,
                 gear_use_geo=True,
                 gear_p2_points=6,
                 gear_p2_channels=96,
                 gear_level_bias_init=-6.0,
                 gear_gate_clamp=3.0,
                 gear_geo_hidden=16,
                 print_contract=True):
        super().__init__(num_classes=num_classes, hidden_dim=hidden_dim,
                         num_queries=num_queries, feat_channels=feat_channels,
                         feat_strides=feat_strides, num_levels=num_levels,
                         num_points=num_points, nhead=nhead, num_layers=num_layers,
                         dim_feedforward=dim_feedforward, dropout=dropout,
                         activation=activation, num_denoising=num_denoising,
                         label_noise_ratio=label_noise_ratio,
                         box_noise_scale=box_noise_scale,
                         learn_query_content=learn_query_content,
                         eval_spatial_size=eval_spatial_size, eval_idx=eval_idx,
                         eps=eps, aux_loss=aux_loss,
                         cross_attn_method=cross_attn_method,
                         query_select_method=query_select_method,
                         reg_max=reg_max, reg_scale=reg_scale,
                         layer_scale=layer_scale, mlp_act=mlp_act)
        self.gear_use_evalue = bool(gear_use_evalue)

        if self.gear_use_evalue:
            n_levels_eff = num_levels + 1
            if isinstance(num_points, (list, tuple)):
                n_points_eff = list(num_points) + [int(gear_p2_points)]
            else:
                n_points_eff = [num_points] * num_levels + [int(gear_p2_points)]
        else:
            n_levels_eff, n_points_eff = num_levels, num_points

        def _make_layer(ls=None):
            return GEARDecoderLayer(hidden_dim, nhead, dim_feedforward, dropout,
                                    activation, n_levels_eff, n_points_eff,
                                    cross_attn_method=cross_attn_method,
                                    layer_scale=ls,
                                    use_geo=gear_use_geo,
                                    geo_hidden=gear_geo_hidden,
                                    use_evalue=self.gear_use_evalue,
                                    level_bias_init=gear_level_bias_init)

        decoder_layer = _make_layer(None)
        decoder_layer_wide = _make_layer(None if layer_scale == 1 else layer_scale)
        adapter = P2ValueAdapter(gear_p2_channels, hidden_dim,
                                 gate_clamp=gear_gate_clamp) \
            if self.gear_use_evalue else None
        self.decoder = GEARTransformerDecoder(
            hidden_dim, decoder_layer, decoder_layer_wide, num_layers, nhead,
            reg_max, self.reg_scale, self.up, eval_idx, layer_scale,
            act=activation, adapter=adapter, print_contract=print_contract)

    def forward(self, feats, targets=None, uerd_pack=None):
        p2 = None if uerd_pack is None else uerd_pack.get('p2', None)
        E = None if uerd_pack is None else uerd_pack.get('E', None)
        if self.gear_use_evalue and (p2 is None or E is None):
            raise RuntimeError(
                'GEARDFINETransformer(E-arm) needs uerd_pack["p2"/"E"]: '
                'set emit_uerd_pack: True on the encoder config.')

        memory, spatial_shapes = self._get_encoder_input(feats)

        if self.training and self.num_denoising > 0:
            denoising_logits, denoising_bbox_unact, attn_mask, dn_meta = \
                get_contrastive_denoising_training_group(targets,
                    self.num_classes,
                    self.num_queries,
                    self.denoising_class_embed,
                    num_denoising=self.num_denoising,
                    label_noise_ratio=self.label_noise_ratio,
                    box_noise_scale=1.0,
                    )
        else:
            denoising_logits, denoising_bbox_unact, attn_mask, dn_meta = None, None, None, None

        init_ref_contents, init_ref_points_unact, enc_topk_bboxes_list, enc_topk_logits_list, enc_outputs_logits = \
            self._get_decoder_input(memory, spatial_shapes, denoising_logits, denoising_bbox_unact)

        out_bboxes, out_logits, out_corners, out_refs, pre_bboxes, pre_logits = \
            self.decoder(
                init_ref_contents,
                init_ref_points_unact,
                memory,
                spatial_shapes,
                self.dec_bbox_head,
                self.dec_score_head,
                self.query_pos_head,
                self.pre_bbox_head,
                self.integral,
                self.up,
                self.reg_scale,
                attn_mask=attn_mask,
                dn_meta=dn_meta,
                p2_pack=(p2, E) if self.gear_use_evalue else None)

        if self.training and dn_meta is not None:
            dn_pre_logits, pre_logits = torch.split(pre_logits, dn_meta['dn_num_split'], dim=1)
            dn_pre_bboxes, pre_bboxes = torch.split(pre_bboxes, dn_meta['dn_num_split'], dim=1)
            dn_out_logits, out_logits = torch.split(out_logits, dn_meta['dn_num_split'], dim=2)
            dn_out_bboxes, out_bboxes = torch.split(out_bboxes, dn_meta['dn_num_split'], dim=2)
            dn_out_corners, out_corners = torch.split(out_corners, dn_meta['dn_num_split'], dim=2)
            dn_out_refs, out_refs = torch.split(out_refs, dn_meta['dn_num_split'], dim=2)

        if self.training:
            out = {'pred_logits': out_logits[-1], 'pred_boxes': out_bboxes[-1],
                   'pred_corners': out_corners[-1], 'ref_points': out_refs[-1],
                   'up': self.up, 'reg_scale': self.reg_scale}
        else:
            out = {'pred_logits': out_logits[-1], 'pred_boxes': out_bboxes[-1]}

        if self.training and self.aux_loss:
            out['aux_outputs'] = self._set_aux_loss2(out_logits[:-1], out_bboxes[:-1],
                                                     out_corners[:-1], out_refs[:-1],
                                                     out_corners[-1], out_logits[-1])
            out['enc_aux_outputs'] = self._set_aux_loss(enc_topk_logits_list, enc_topk_bboxes_list)
            out['pre_outputs'] = {'pred_logits': pre_logits, 'pred_boxes': pre_bboxes}
            out['enc_meta'] = {'class_agnostic': self.query_select_method == 'agnostic'}

            if dn_meta is not None:
                out['dn_outputs'] = self._set_aux_loss2(dn_out_logits, dn_out_bboxes,
                                                        dn_out_corners, dn_out_refs,
                                                        dn_out_corners[-1], dn_out_logits[-1])
                out['dn_pre_outputs'] = {'pred_logits': dn_pre_logits, 'pred_boxes': dn_pre_bboxes}
                out['dn_meta'] = dn_meta

            out['enc_outputs_logits'] = enc_outputs_logits

        return out
