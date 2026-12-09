"""GEAR: Geometry-and-Evidence Aware Reliable Decoding (第三创新).

E臂 = 证据门控的 P2 高分辨率值接入(沉睡层级偏置)
G臂 = query 自注意力几何关系偏置(零初始化)
监督端零改动(原版 DEIMCriterion); P2/证据走 uerd_pack 接口。
"""

from GEAR.gear_core import (P2ValueAdapter, GEARDeformableAttention,
                            GeoRelationBias, count_trainable_params)
from GEAR.decoder import GEARDFINETransformer

__all__ = ['P2ValueAdapter', 'GEARDeformableAttention', 'GeoRelationBias',
           'count_trainable_params', 'GEARDFINETransformer']
