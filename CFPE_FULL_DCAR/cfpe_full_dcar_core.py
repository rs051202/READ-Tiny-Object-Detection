from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["CFPEFullDCARCore", "DetailConflictAwareSemanticComplement", "count_trainable_params"]


def _gn(c: int) -> nn.GroupNorm:
    # 32 groups when possible; falls back to a valid divisor.
    for g in (32, 16, 8, 4, 2, 1):
        if c % g == 0:
            return nn.GroupNorm(g, c)
    return nn.GroupNorm(1, c)


class ConvGNAct(nn.Sequential):
    def __init__(self, c1, c2, k=1, s=1, p=None, groups=1, dilation=1, act=True):
        if p is None:
            p = ((k - 1) // 2) * dilation if isinstance(k, int) else 0
        layers = [
            nn.Conv2d(c1, c2, k, s, p, groups=groups, dilation=dilation, bias=False),
            _gn(c2),
        ]
        if act:
            layers.append(nn.SiLU(inplace=True))
        super().__init__(*layers)


class LayerScale2d(nn.Module):
    """Per-channel small residual scale. Small init protects the CFPE anchor."""
    def __init__(self, c: int, init: float):
        super().__init__()
        self.gamma = nn.Parameter(torch.full((1, c, 1, 1), float(init)))

    def forward(self, x):
        return x * self.gamma


class P2DetailReconstruction(nn.Module):
    """
    P2 -> P3 complementary reconstruction.
    P2 content is used, not SERA.last_evidence, so this is representation complement
    rather than a second evidence-allocation gate.
    """
    def __init__(self, p2_channels=96, dim=256, init_scale=0.025):
        super().__init__()
        self.down = nn.Sequential(
            nn.Conv2d(p2_channels, p2_channels, 3, 2, 1, groups=p2_channels, bias=False),
            _gn(p2_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(p2_channels, dim, 1, bias=False),
            _gn(dim),
            nn.SiLU(inplace=True),
        )
        self.fuse = nn.Sequential(
            ConvGNAct(dim * 3, dim, 1),
            ConvGNAct(dim, dim, 3, groups=dim),
            nn.Conv2d(dim, dim, 1, bias=False),
            _gn(dim),
        )
        self.scale = LayerScale2d(dim, init_scale)

    def forward(self, p3, p2):
        d2 = self.down(p2)
        if d2.shape[-2:] != p3.shape[-2:]:
            d2 = F.interpolate(d2, size=p3.shape[-2:], mode="bilinear", align_corners=False)
        diff = torch.abs(d2 - p3)
        delta = self.fuse(torch.cat([p3, d2, diff], dim=1))
        return p3 + self.scale(delta), d2


class MorphologySupportBank(nn.Module):
    """
    Compact + elongated + extended + dilated support bank for P3.
    Inspired by the useful mechanism family in the user's module library
    (multi-kernel / H-V morphology), but implemented independently here.
    """
    def __init__(self, dim=256, router_hidden=64, init_scale=0.02):
        super().__init__()
        self.b0 = nn.Sequential(
            nn.Conv2d(dim, dim, 3, 1, 1, groups=dim, bias=False), _gn(dim), nn.SiLU(inplace=True)
        )
        self.bh = nn.Sequential(
            nn.Conv2d(dim, dim, (1, 7), 1, (0, 3), groups=dim, bias=False),
            _gn(dim), nn.SiLU(inplace=True),
            nn.Conv2d(dim, dim, (7, 1), 1, (3, 0), groups=dim, bias=False),
            _gn(dim), nn.SiLU(inplace=True),
        )
        self.bl = nn.Sequential(
            nn.Conv2d(dim, dim, (1, 11), 1, (0, 5), groups=dim, bias=False),
            _gn(dim), nn.SiLU(inplace=True),
            nn.Conv2d(dim, dim, (11, 1), 1, (5, 0), groups=dim, bias=False),
            _gn(dim), nn.SiLU(inplace=True),
        )
        self.bd = nn.Sequential(
            nn.Conv2d(dim, dim, 3, 1, 2, dilation=2, groups=dim, bias=False),
            _gn(dim), nn.SiLU(inplace=True),
        )
        self.router = nn.Sequential(
            nn.Conv2d(dim, router_hidden, 1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(router_hidden, 4, 1, bias=True),
        )
        self.mix = nn.Sequential(
            nn.Conv2d(dim * 4, dim, 1, bias=False),
            _gn(dim),
            nn.SiLU(inplace=True),
            nn.Conv2d(dim, dim, 1, bias=False),
            _gn(dim),
        )
        self.scale = LayerScale2d(dim, init_scale)
        self.last_route = None

    def forward(self, x):
        bs = [self.b0(x), self.bh(x), self.bl(x), self.bd(x)]
        w = torch.softmax(self.router(x), dim=1)
        # Route each support, but also retain concatenated branch diversity before mixing.
        routed = [b * w[:, i:i+1] for i, b in enumerate(bs)]
        delta = self.mix(torch.cat(routed, dim=1))
        self.last_route = w.detach().mean(dim=(0, 2, 3))
        return x + self.scale(delta)


class OffsetAlign(nn.Module):
    """
    Lightweight learned alignment. Offset head is zero-initialized, therefore it
    starts from ordinary bilinear alignment and learns only when detection loss asks.
    """
    def __init__(self, dim=256, hidden=64, max_offset_px=2.0):
        super().__init__()
        self.pre = nn.Sequential(
            nn.Conv2d(dim * 2, hidden, 1, bias=False),
            _gn(hidden),
            nn.SiLU(inplace=True),
        )
        self.flow = nn.Conv2d(hidden, 2, 3, 1, 1, bias=True)
        nn.init.zeros_(self.flow.weight)
        nn.init.zeros_(self.flow.bias)
        self.max_offset_px = float(max_offset_px)

    @staticmethod
    def _base_grid(b, h, w, device, dtype):
        yy = (torch.arange(h, device=device, dtype=dtype) + 0.5) * (2.0 / h) - 1.0
        xx = (torch.arange(w, device=device, dtype=dtype) + 0.5) * (2.0 / w) - 1.0
        gy, gx = torch.meshgrid(yy, xx, indexing="ij")
        return torch.stack([gx, gy], dim=-1).unsqueeze(0).expand(b, h, w, 2)

    def forward(self, src, target):
        up = F.interpolate(src, size=target.shape[-2:], mode="bilinear", align_corners=False)
        flow = torch.tanh(self.flow(self.pre(torch.cat([target, up], dim=1))))
        b, _, h, w = target.shape
        # Flow is in target-pixel units, then converted to normalized grid coordinates.
        fx = flow[:, 0] * self.max_offset_px * (2.0 / max(w, 1))
        fy = flow[:, 1] * self.max_offset_px * (2.0 / max(h, 1))
        fgrid = torch.stack([fx, fy], dim=-1)
        grid = self._base_grid(b, h, w, up.device, up.dtype) + fgrid
        return F.grid_sample(up, grid, mode="bilinear", padding_mode="border", align_corners=False)


class SemanticComplement(nn.Module):
    """Inject only the aligned cross-scale difference, not dense concatenation."""
    def __init__(self, dim=256, align_hidden=64, init_scale=0.015):
        super().__init__()
        self.align = OffsetAlign(dim, align_hidden)
        self.delta = nn.Sequential(
            ConvGNAct(dim * 3, dim, 1),
            ConvGNAct(dim, dim, 3, groups=dim),
            nn.Conv2d(dim, dim, 1, bias=False),
            _gn(dim),
        )
        self.gate = nn.Sequential(
            nn.Conv2d(dim * 2, dim // 2, 1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(dim // 2, dim, 1, bias=True),
            nn.Sigmoid(),
        )
        self.scale = LayerScale2d(dim, init_scale)
        self.last_gate = None

    def forward(self, target, source):
        src = self.align(source, target)
        diff = src - target
        d = self.delta(torch.cat([target, src, torch.abs(diff)], dim=1))
        g = self.gate(torch.cat([target, src], dim=1))
        self.last_gate = g.detach().mean()
        return target + self.scale(g * d)


class DetailConflictAwareSemanticComplement(SemanticComplement):
    """
    DCAR: Detail-Conflict-Aware Residual Routing.

    Drop-in replacement for ONLY the P4->P3 SemanticComplement.

    Learnable submodules are exactly the same as SemanticComplement:
      - align
      - delta
      - gate
      - per-channel LayerScale2d

    Therefore DCAR adds ZERO trainable parameters relative to Full.

    The extra routing is parameter-free and conservative:
      1) align P4 semantic source to P3;
      2) construct the SAME learned injection delta D used by Full;
      3) estimate P3 detail anchor H = X - AvgPool3x3(X);
      4) suppress semantic injection only where the ACTUAL injected D conflicts with H.

    Important:
      We deliberately do NOT use raw (aligned_source - target) for cosine,
      because it contains a structural -target term and would create an
      artificial negative correlation with target-derived detail.

    Spatial conflict:
        c_s = ReLU(-cos_c(D, H))    -> [B,1,H,W]

    Channel conflict:
        c_c = ReLU(-cos_hw(D, H))   -> [B,C,1,1]

    Protection:
        P = clamp((1-ls*c_s)*(1-lc*c_c), floor, 1)

    Final:
        Y = X + LayerScale( gate(X,S) * P * delta(X,S,|S-X|) )

    Conflict routing is computed under no_grad. It modulates the residual path
    but does not introduce a second optimization objective that could distort
    the CFPE anchor.
    """
    def __init__(
        self,
        dim=256,
        align_hidden=64,
        init_scale=0.015,
        spatial_lambda=0.50,
        channel_lambda=0.25,
        protect_floor=0.35,
        eps=1e-6,
    ):
        super().__init__(dim=dim, align_hidden=align_hidden, init_scale=init_scale)
        self.spatial_lambda = float(spatial_lambda)
        self.channel_lambda = float(channel_lambda)
        self.protect_floor = float(protect_floor)
        self.eps = float(eps)
        if not (0.0 <= self.spatial_lambda <= 1.0):
            raise ValueError("spatial_lambda must be in [0,1]")
        if not (0.0 <= self.channel_lambda <= 1.0):
            raise ValueError("channel_lambda must be in [0,1]")
        if not (0.0 < self.protect_floor <= 1.0):
            raise ValueError("protect_floor must be in (0,1]")
        self.last_dcar = {}

    def _protection(self, target, injected_delta):
        # Routing criterion only; no extra gradient objective.
        # Use the ACTUAL learned residual that will be injected.
        with torch.no_grad():
            x = target.float()
            r = injected_delta.float()

            # Local detail anchor from the current post-CFPE/post-detail P3.
            h = x - F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)

            # Per-location cosine across channels.
            dot_s = (r * h).sum(dim=1, keepdim=True)
            nr_s = torch.sqrt((r * r).sum(dim=1, keepdim=True).clamp_min(self.eps))
            nh_s = torch.sqrt((h * h).sum(dim=1, keepdim=True).clamp_min(self.eps))
            cos_s = (dot_s / (nr_s * nh_s + self.eps)).clamp(-1.0, 1.0)
            c_s = F.relu(-cos_s)

            # Per-channel cosine across spatial positions.
            dot_c = (r * h).sum(dim=(2, 3), keepdim=True)
            nr_c = torch.sqrt((r * r).sum(dim=(2, 3), keepdim=True).clamp_min(self.eps))
            nh_c = torch.sqrt((h * h).sum(dim=(2, 3), keepdim=True).clamp_min(self.eps))
            cos_c = (dot_c / (nr_c * nh_c + self.eps)).clamp(-1.0, 1.0)
            c_c = F.relu(-cos_c)

            p_s = 1.0 - self.spatial_lambda * c_s
            p_c = 1.0 - self.channel_lambda * c_c
            protect = (p_s * p_c).clamp(self.protect_floor, 1.0)

            self.last_dcar = {
                "spatial_cos_mean": float(cos_s.mean().cpu()),
                "spatial_conflict_mean": float(c_s.mean().cpu()),
                "spatial_conflict_rate": float((cos_s < 0).float().mean().cpu()),
                "channel_cos_mean": float(cos_c.mean().cpu()),
                "channel_conflict_mean": float(c_c.mean().cpu()),
                "channel_conflict_rate": float((cos_c < 0).float().mean().cpu()),
                "protect_mean": float(protect.mean().cpu()),
                "protect_min": float(protect.min().cpu()),
                "protect_max": float(protect.max().cpu()),
            }

        return protect.to(dtype=target.dtype)

    def forward(self, target, source):
        src = self.align(source, target)
        diff = src - target

        # Keep Full's learned delta and learned gate unchanged.
        d = self.delta(torch.cat([target, src, torch.abs(diff)], dim=1))
        g = self.gate(torch.cat([target, src], dim=1))

        # Protect against conflict of the ACTUAL learned injection, not raw P4-P3.
        protect = self._protection(target, d)
        effective_gate = g * protect

        with torch.no_grad():
            self.last_gate = g.detach().mean()
            self.last_dcar.update({
                "learned_gate_mean": float(g.detach().mean().cpu()),
                "effective_gate_mean": float(effective_gate.detach().mean().cpu()),
                "delta_abs": float(d.detach().abs().mean().cpu()),
                "effective_delta_abs": float((effective_gate * d).detach().abs().mean().cpu()),
                "gamma_abs": float(self.scale.gamma.detach().abs().mean().cpu()),
            })

        return target + self.scale(effective_gate * d)


class P4AdaptiveContext(nn.Module):
    """P4 role: context, not another P3-style detail enhancer."""
    def __init__(self, dim=256, router_hidden=64, init_scale=0.02):
        super().__init__()
        self.local = nn.Sequential(
            nn.Conv2d(dim, dim, 3, 1, 1, groups=dim, bias=False), _gn(dim), nn.SiLU(inplace=True)
        )
        self.mid = nn.Sequential(
            nn.Conv2d(dim, dim, 7, 1, 3, groups=dim, bias=False), _gn(dim), nn.SiLU(inplace=True)
        )
        self.wide = nn.Sequential(
            nn.Conv2d(dim, dim, 3, 1, 3, dilation=3, groups=dim, bias=False), _gn(dim), nn.SiLU(inplace=True)
        )
        self.p5_channel = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, dim // 4, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(dim // 4, dim, 1),
            nn.Sigmoid(),
        )
        self.router = nn.Sequential(
            nn.Conv2d(dim * 2, router_hidden, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(router_hidden, 3, 1),
        )
        self.out = nn.Sequential(
            nn.Conv2d(dim, dim, 1, bias=False), _gn(dim)
        )
        self.scale = LayerScale2d(dim, init_scale)
        self.last_route = None

    def forward(self, p4, p5):
        p5u = F.interpolate(p5, size=p4.shape[-2:], mode="bilinear", align_corners=False)
        w = torch.softmax(self.router(torch.cat([p4, p5u], dim=1)), dim=1)
        b0, b1, b2 = self.local(p4), self.mid(p4), self.wide(p4)
        ctx = w[:, 0:1] * b0 + w[:, 1:2] * b1 + w[:, 2:3] * b2
        ctx = ctx * (1.0 + self.p5_channel(p5))
        self.last_route = w.detach().mean(dim=(0, 2, 3))
        return p4 + self.scale(self.out(ctx))


class CFPEFullDCARCore(nn.Module):
    """
    CFPE Full-DCAR

    Inputs are the ORIGINAL CFPE/AIFI outputs before FPN/PAN:
      P2 raw: [B, 96, 2H, 2W]
      P3:     [B, D, H, W]
      P4:     [B, D, H/2, W/2]
      P5:     [B, D, H/4, W/4]

    Order:
      1) P4 adaptive context
      2) P5 -> P4 semantic complement with learned alignment
      3) P2 -> P3 detail reconstruction
      4) P3 morphology support
      5) restored P4 -> P3 semantic complement
    """
    def __init__(
        self,
        p2_channels=96,
        dim=256,
        p2_scale=0.025,
        morph_scale=0.020,
        p4_context_scale=0.020,
        p5_p4_scale=0.015,
        p4_p3_scale=0.015,
        router_hidden=64,
        align_hidden=64,
        max_offset_px=2.0,
        dcar_spatial_lambda=0.50,
        dcar_channel_lambda=0.25,
        dcar_protect_floor=0.35,
        dcar_eps=1e-6,
    ):
        super().__init__()
        self.p4_context = P4AdaptiveContext(dim, router_hidden, p4_context_scale)
        self.p5_to_p4 = SemanticComplement(dim, align_hidden, p5_p4_scale)
        self.p2_to_p3 = P2DetailReconstruction(p2_channels, dim, p2_scale)
        self.p3_morph = MorphologySupportBank(dim, router_hidden, morph_scale)
        self.p4_to_p3 = DetailConflictAwareSemanticComplement(
            dim=dim,
            align_hidden=align_hidden,
            init_scale=p4_p3_scale,
            spatial_lambda=dcar_spatial_lambda,
            channel_lambda=dcar_channel_lambda,
            protect_floor=dcar_protect_floor,
            eps=dcar_eps,
        )

        # Apply configured alignment bound to both learned aligners.
        self.p5_to_p4.align.max_offset_px = float(max_offset_px)
        self.p4_to_p3.align.max_offset_px = float(max_offset_px)
        self.last_stats = {}

    def forward(self, p2, p3, p4, p5):
        p4r = self.p4_context(p4, p5)
        p4r = self.p5_to_p4(p4r, p5)

        p3r, p2d = self.p2_to_p3(p3, p2)
        p3r = self.p3_morph(p3r)
        p3r = self.p4_to_p3(p3r, p4r)

        with torch.no_grad():
            self.last_stats = {
                "p2_detail_abs": float(p2d.abs().mean().detach().cpu()),
                "p3_route": None if self.p3_morph.last_route is None else [
                    float(x) for x in self.p3_morph.last_route.cpu()
                ],
                "p4_route": None if self.p4_context.last_route is None else [
                    float(x) for x in self.p4_context.last_route.cpu()
                ],
                "p5_p4_gate": None if self.p5_to_p4.last_gate is None else float(self.p5_to_p4.last_gate.cpu()),
                "p4_p3_gate": None if self.p4_to_p3.last_gate is None else float(self.p4_to_p3.last_gate.cpu()),
                "p4_p3_dcar": dict(self.p4_to_p3.last_dcar),
            }
        return p3r, p4r, p5


def count_trainable_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
