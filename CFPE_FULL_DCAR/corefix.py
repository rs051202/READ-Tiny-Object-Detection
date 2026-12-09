from __future__ import annotations

import math
from contextlib import contextmanager
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _gn(c: int) -> nn.GroupNorm:
    for g in (32, 16, 8, 4, 2, 1):
        if c % g == 0:
            return nn.GroupNorm(g, c)
    return nn.GroupNorm(1, c)


class BoundedScalar(nn.Module):
    """A learnable scalar bounded to [-limit, +limit]."""
    def __init__(self, init: float = 0.10, limit: float = 0.50):
        super().__init__()
        if not (0 < limit):
            raise ValueError("limit must be positive")
        init = max(-limit * 0.999, min(limit * 0.999, float(init)))
        raw = math.atanh(init / limit)
        self.raw = nn.Parameter(torch.tensor(raw, dtype=torch.float32))
        self.limit = float(limit)

    def value(self):
        return self.limit * torch.tanh(self.raw)


class QueryPEInjector(nn.Module):
    """
    True query-side positional injection via hooks on the actual query projection.

    Supported projection layouts:
      1) separate query Linear named q/q_proj/query/to_q
      2) combined qk Linear named qk/to_qk, Q is the first half
      3) combined qkv Linear named qkv/to_qkv, Q is the first third

    We add W_q(alpha * PE) to the projected Q output, leaving K/V untouched.
    If no strict target is found, integration_check FAILS rather than silently
    training a fake "Q-PE" experiment.
    """
    SEP_NAMES = {"q", "q_proj", "query", "to_q", "query_proj"}
    QG_NAMES = {"qg", "to_qg", "q_g", "query_gate"}
    QK_NAMES = {"qk", "to_qk", "q_k", "query_key"}
    QKV_NAMES = {"qkv", "to_qkv", "q_k_v", "query_key_value"}

    def __init__(self, init_alpha=0.10, alpha_limit=0.50):
        super().__init__()
        self.alpha = BoundedScalar(init_alpha, alpha_limit)
        self._pe: Optional[torch.Tensor] = None
        self._handles = []
        self.mode: Optional[str] = None
        self.target_name: Optional[str] = None
        self.target_type: Optional[str] = None
        self.last_alpha: float = float(init_alpha)

    def _add_projected_pe(self, module: nn.Linear, out: torch.Tensor, chunks: int = 1):
        pe = self._pe
        if pe is None:
            return out
        if not torch.is_tensor(out) or out.ndim < 3:
            return out
        if pe.ndim != 3 or pe.shape[0] not in (1, out.shape[0]) or pe.shape[1] != out.shape[1]:
            return out
        if module.in_features != pe.shape[-1]:
            return out

        alpha = self.alpha.value().to(dtype=out.dtype, device=out.device)
        self.last_alpha = float(alpha.detach().cpu())

        if chunks == 1:
            # q = Wq x + b  ->  q' = q + alpha Wq PE
            qpe = F.linear(pe.to(dtype=module.weight.dtype), module.weight, bias=None)
            return out + alpha * qpe.to(dtype=out.dtype)

        if module.out_features % chunks != 0:
            return out
        qdim = module.out_features // chunks
        # Assume canonical [Q,K] / [Q,K,V] ordering.
        wq = module.weight[:qdim]
        qpe = F.linear(pe.to(dtype=wq.dtype), wq, bias=None).to(dtype=out.dtype)
        out2 = out.clone()
        out2[..., :qdim] = out2[..., :qdim] + alpha * qpe
        return out2

    def _hook_sep(self, module, args, out):
        return self._add_projected_pe(module, out, chunks=1)

    def _hook_qg(self, module, args, out):
        # Real CFPE layout: self.qg(x).reshape(B,N,2,C).unbind(2) -> q, g
        # Therefore the first half is Q and the second half is gate g.
        return self._add_projected_pe(module, out, chunks=2)

    def _hook_qk(self, module, args, out):
        return self._add_projected_pe(module, out, chunks=2)

    def _hook_qkv(self, module, args, out):
        return self._add_projected_pe(module, out, chunks=3)

    @staticmethod
    def _leaf(name: str) -> str:
        return name.split(".")[-1].lower()

    def attach(self, root: nn.Module) -> Tuple[str, str]:
        # Strict candidate discovery: name + Linear type + shape sanity.
        candidates = list(root.named_modules())

        # Prefer a separate Q projection because semantics are unambiguous.
        for name, mod in candidates:
            leaf = self._leaf(name)
            if isinstance(mod, nn.Linear) and leaf in self.SEP_NAMES:
                self._handles.append(mod.register_forward_hook(self._hook_sep))
                self.mode = "separate_q"
                self.target_name = name
                self.target_type = type(mod).__name__
                return self.mode, name

        # Combined Q + gate. This is the real layout used by FreqPolaAttention:
        # q, g = self.qg(x).reshape(B,N,2,C).unbind(2)
        for name, mod in candidates:
            leaf = self._leaf(name)
            if isinstance(mod, nn.Linear) and leaf in self.QG_NAMES and mod.out_features % 2 == 0:
                self._handles.append(mod.register_forward_hook(self._hook_qg))
                self.mode = "combined_qg"
                self.target_name = name
                self.target_type = type(mod).__name__
                return self.mode, name

        # Combined QK.
        for name, mod in candidates:
            leaf = self._leaf(name)
            if isinstance(mod, nn.Linear) and leaf in self.QK_NAMES and mod.out_features % 2 == 0:
                self._handles.append(mod.register_forward_hook(self._hook_qk))
                self.mode = "combined_qk"
                self.target_name = name
                self.target_type = type(mod).__name__
                return self.mode, name

        # Combined QKV.
        for name, mod in candidates:
            leaf = self._leaf(name)
            if isinstance(mod, nn.Linear) and leaf in self.QKV_NAMES and mod.out_features % 3 == 0:
                self._handles.append(mod.register_forward_hook(self._hook_qkv))
                self.mode = "combined_qkv"
                self.target_name = name
                self.target_type = type(mod).__name__
                return self.mode, name

        # Do not guess. The whole point is to guarantee we hit a real query projection.
        raise RuntimeError(
            "Q-PE strict discovery failed: no Linear query projection named "
            "q/q_proj/query/to_q, qg, qk or qkv was found inside this CFPE encoder. "
            "Run inspect_qpe_targets.py and send its output; training is intentionally blocked."
        )

    @contextmanager
    def use(self, pos_embed: torch.Tensor):
        self._pe = pos_embed
        try:
            yield
        finally:
            self._pe = None

    def describe(self) -> Dict[str, object]:
        return {
            "mode": self.mode,
            "target": self.target_name,
            "target_type": self.target_type,
            "alpha": self.last_alpha,
        }


@torch.no_grad()
def structure_tensor_coherence(x: torch.Tensor, win: int = 5, eps: float = 1e-6):
    """
    Multi-channel structure-tensor coherence.
    x: [B,C,H,W] -> rho: [B,1,H,W] in [0,1]

    It avoids channel-sign cancellation by accumulating gx^2, gy^2 and gx*gy
    before channel reduction.
    """
    xf = x.float()
    gx = F.pad(xf[..., :, 1:] - xf[..., :, :-1], (0, 1, 0, 0))
    gy = F.pad(xf[..., 1:, :] - xf[..., :-1, :], (0, 0, 0, 1))

    jxx = (gx * gx).mean(dim=1, keepdim=True)
    jyy = (gy * gy).mean(dim=1, keepdim=True)
    jxy = (gx * gy).mean(dim=1, keepdim=True)

    if win > 1:
        pad = win // 2
        jxx = F.avg_pool2d(jxx, win, stride=1, padding=pad)
        jyy = F.avg_pool2d(jyy, win, stride=1, padding=pad)
        jxy = F.avg_pool2d(jxy, win, stride=1, padding=pad)

    num = torch.sqrt((jxx - jyy).square() + 4.0 * jxy.square() + eps)
    den = jxx + jyy + eps
    return (num / den).clamp_(0.0, 1.0)


class FactorizedCoherenceCorrection(nn.Module):
    """
    Channel x spatial coherence complementary correction.

    IMPORTANT:
    - Original WaveletHFGate remains untouched.
    - This module does NOT consume SERA.last_evidence.
    - Spatial factor uses gradient orientation coherence, not gradient magnitude.
    - It is a small residual correction after original CFPE, preserving the trusted anchor.

    gate = channel_reliability [B,C,1,1] * spatial_coherence [B,1,H,W]
    """
    def __init__(
        self,
        dim=256,
        hidden=64,
        win=5,
        residual_scale=0.015,
        spatial_amp=0.35,
    ):
        super().__init__()
        self.win = int(win)
        self.spatial_amp = float(spatial_amp)

        self.local = nn.Sequential(
            nn.Conv2d(dim, dim, 3, 1, 1, groups=dim, bias=False),
            _gn(dim),
            nn.SiLU(inplace=True),
            nn.Conv2d(dim, dim, 1, bias=False),
            _gn(dim),
        )

        self.channel_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, hidden, 1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, dim, 1, bias=True),
            nn.Sigmoid(),
        )

        self.gamma = nn.Parameter(torch.full((1, dim, 1, 1), float(residual_scale)))
        self.last_stats = {}

    def forward(self, x_tokens, y_tokens, h: int, w: int):
        b, n, c = x_tokens.shape
        assert n == h * w, (n, h, w)
        x = x_tokens.transpose(1, 2).reshape(b, c, h, w).contiguous()
        y = y_tokens.transpose(1, 2).reshape(b, c, h, w).contiguous()

        # Local candidate is measured from the pre-CFPE feature.
        local = self.local(x)
        # Complement rather than replacement: what local structure differs from current CFPE output.
        comp = local - y

        ch = self.channel_gate(comp.abs())

        rho = structure_tensor_coherence(x.detach(), win=self.win)
        # Relative spatial coherence: mean region remains ~1, structured regions >1,
        # incoherent clutter <1. No trainable SERA-like amplitude signal is reused.
        mu = rho.mean(dim=(2, 3), keepdim=True)
        sd = rho.std(dim=(2, 3), keepdim=True, unbiased=False).clamp_min(1e-4)
        z = (rho - mu) / sd
        sp = 1.0 + self.spatial_amp * torch.tanh(z)
        sp = sp.to(dtype=comp.dtype)

        delta = self.gamma.to(dtype=comp.dtype) * comp * ch * sp
        out = y + delta

        with torch.no_grad():
            self.last_stats = {
                "rho_mean": float(rho.mean().cpu()),
                "rho_std": float(rho.std(unbiased=False).cpu()),
                "channel_gate_mean": float(ch.mean().cpu()),
                "spatial_gate_min": float(sp.min().cpu()),
                "spatial_gate_max": float(sp.max().cpu()),
                "delta_abs": float(delta.abs().mean().cpu()),
                "gamma_abs": float(self.gamma.abs().mean().cpu()),
            }

        return out.flatten(2).transpose(1, 2).contiguous()


class CFPECoreFix(nn.Module):
    """Per-CFPE-level Q-PE + factorized coherence correction."""
    def __init__(
        self,
        cfpe_modules: nn.ModuleList,
        dim=256,
        qpe_init=(0.10, 0.08),
        qpe_limit=0.50,
        fcg_scale=(0.015, 0.005),
        fcg_hidden=64,
        fcg_win=5,
        fcg_spatial_amp=0.35,
    ):
        super().__init__()
        n = len(cfpe_modules)
        if len(qpe_init) != n or len(fcg_scale) != n:
            raise ValueError(
                f"qpe_init/fcg_scale must match number of CFPE levels ({n}), "
                f"got {len(qpe_init)} and {len(fcg_scale)}"
            )
        self.qpe = nn.ModuleList([
            QueryPEInjector(qpe_init[i], qpe_limit) for i in range(n)
        ])
        self.fcg = nn.ModuleList([
            FactorizedCoherenceCorrection(
                dim=dim,
                hidden=fcg_hidden,
                win=fcg_win,
                residual_scale=fcg_scale[i],
                spatial_amp=fcg_spatial_amp,
            )
            for i in range(n)
        ])
        self.discovery = []
        for i, m in enumerate(cfpe_modules):
            mode, target = self.qpe[i].attach(m)
            self.discovery.append((i, mode, target))

    def describe(self):
        return {
            "qpe": [m.describe() for m in self.qpe],
            "fcg": [m.last_stats for m in self.fcg],
            "discovery": self.discovery,
        }
