
import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ['BDR']


def _zero_conv(c1, c2, k=1):
    conv = nn.Conv2d(c1, c2, k, 1, k // 2)
    nn.init.zeros_(conv.weight)
    nn.init.zeros_(conv.bias)
    return conv


class BDR(nn.Module):

    def __init__(self, hidden_dim: int = 256, num_levels: int = 3,
                 tau_init: float = 1.0, sfb_mode: bool = False,
                 detach_gate: bool = False, eps: float = 1e-4):
        super().__init__()
        assert num_levels >= 2, 'BDR 需要至少 2 个尺度'
        self.num_levels = num_levels
        self.sfb_mode = sfb_mode
        self.detach_gate = detach_gate
        self.eps = eps

        self.gap_convs = nn.ModuleList()
        for _ in range(num_levels):
            c = nn.Conv2d(hidden_dim, 1, 1)
            nn.init.zeros_(c.weight)
            nn.init.constant_(c.bias, 2.0)
            self.gap_convs.append(c)

        if not sfb_mode:
            self.dir_convs = nn.ModuleList([_zero_conv(hidden_dim, 2) for _ in range(num_levels)])
            self.raw_tau = nn.Parameter(torch.log(torch.expm1(torch.tensor(float(tau_init)))))

        self.up_proj = nn.ModuleList([
            nn.Conv2d(hidden_dim, hidden_dim, 1) if i < num_levels - 1 else nn.Identity()
            for i in range(num_levels)
        ])
        self.dn_proj = nn.ModuleList([
            nn.Conv2d(hidden_dim, hidden_dim, 1) if i > 0 else nn.Identity()
            for i in range(num_levels)
        ])

        self.inject = nn.ModuleList([_zero_conv(hidden_dim, hidden_dim) for _ in range(num_levels)])

    def _resize(self, x, size):
        if x.shape[-2:] == size:
            return x
        return F.interpolate(x, size=size, mode='bilinear', align_corners=False)

    def forward(self, feats):
        assert len(feats) == self.num_levels, \
            f'BDR 期望 {self.num_levels} 个尺度, 收到 {len(feats)}'
        L = self.num_levels
        outs = []

        for i, f in enumerate(feats):
            size = f.shape[-2:]

            A = torch.sigmoid(self.gap_convs[i](f))
            D = 1.0 - A
            if self.detach_gate:
                D = D.detach()

            src_up = None
            if i < L - 1:
                src_up = self._resize(self.up_proj[i](feats[i + 1]), size)
            src_dn = None
            if i > 0:
                src_dn = self._resize(self.dn_proj[i](feats[i - 1]), size)

            if self.sfb_mode:
                cross = 0.0
                if src_up is not None:
                    cross = cross + src_up
                if src_dn is not None:
                    cross = cross + src_dn
                routed = D * cross
            else:
                if src_up is not None and src_dn is not None:
                    z = self.dir_convs[i](f).float()
                    tau = F.softplus(self.raw_tau).float() + 1e-3
                    g = torch.softmax(z / tau, dim=1).to(f.dtype)
                    routed = g[:, 0:1] * src_up + g[:, 1:2] * src_dn
                elif src_up is not None:
                    routed = src_up
                elif src_dn is not None:
                    routed = src_dn
                else:
                    routed = torch.zeros_like(f)

                routed = D * routed

            outs.append(f + self.inject[i](routed))

        return outs


if __name__ == '__main__':
    GREEN, YELLOW, RESET = "\033[92m", "\033[93m", "\033[0m"
    torch.manual_seed(0)

    def _assert_all_grads_finite(module, tag):
        bad = []
        for name, param in module.named_parameters():
            if param.grad is not None and not torch.isfinite(param.grad).all():
                bad.append(name)
        assert not bad, f'{tag}: 发现 NaN/Inf 梯度: {bad}'

    def _assert_all_params_finite(module, tag):
        bad = [name for name, p in module.named_parameters() if not torch.isfinite(p).all()]
        assert not bad, f'{tag}: 参数出现 NaN/Inf: {bad}'

    for sfb in [False, True]:
        m = BDR(256, num_levels=3, sfb_mode=sfb)
        tag = 'sfb_mode(对照臂)' if sfb else 'BDR(方向竞争)'

        for hw in [80, 60, 100]:
            p3 = torch.randn(2, 256, hw, hw)
            p4 = torch.randn(2, 256, hw // 2, hw // 2)
            p5 = torch.randn(2, 256, hw // 4, hw // 4)
            o3, o4, o5 = m([p3, p4, p5])
            err = max((o3 - p3).abs().max().item(),
                      (o4 - p4).abs().max().item(),
                      (o5 - p5).abs().max().item())
            assert o3.shape == p3.shape and o4.shape == p4.shape and o5.shape == p5.shape
            print(f'{tag} P3 {hw}x{hw}: out {tuple(o3.shape)}/{tuple(o4.shape)}/{tuple(o5.shape)}'
                  f'  init_err={err:.2e}')
            assert err < 1e-6, '零初始化起点必须严格等价 baseline'

        m.zero_grad(set_to_none=True)
        p3 = torch.randn(2, 256, 32, 32)
        p4 = torch.randn(2, 256, 16, 16)
        p5 = torch.randn(2, 256, 8, 8)
        outs = m([p3, p4, p5])
        loss = sum(o.square().mean() for o in outs)
        loss.backward()
        _assert_all_grads_finite(m, tag + '/first_backward')
        g_inject = sum(p.grad.abs().sum().item() for p in m.inject.parameters() if p.grad is not None)
        assert g_inject > 0, 'inject 必须有非零梯度，否则模块无法从恒等起点打开'
        if not sfb:
            assert m.raw_tau.grad is not None, 'raw_tau 应参与中间层 P4 的图'
            assert torch.isfinite(m.raw_tau.grad).all(), f'raw_tau.grad 非有限: {m.raw_tau.grad}'
        print(GREEN + f'{tag} first backward finite, |grad_inject|={g_inject:.3e}' + RESET)

        opt0 = torch.optim.AdamW(m.parameters(), lr=0.0)
        opt0.step()
        _assert_all_params_finite(m, tag + '/adamw_lr0')
        print(GREEN + f'{tag} AdamW(lr=0) step finite' + RESET)

        m2 = BDR(64, num_levels=3, sfb_mode=sfb)
        opt = torch.optim.AdamW(m2.parameters(), lr=1e-3)
        feats = [torch.randn(2, 64, 16, 16),
                 torch.randn(2, 64, 8, 8),
                 torch.randn(2, 64, 4, 4)]
        out = m2(feats)
        loss = sum(o.square().mean() for o in out)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        _assert_all_grads_finite(m2, tag + '/step1')
        opt.step()
        _assert_all_params_finite(m2, tag + '/step1')

        feats2 = [torch.randn(2, 64, 16, 16),
                  torch.randn(2, 64, 8, 8),
                  torch.randn(2, 64, 4, 4)]
        out2 = m2(feats2)
        loss2 = sum(o.square().mean() for o in out2)
        opt.zero_grad(set_to_none=True)
        loss2.backward()
        _assert_all_grads_finite(m2, tag + '/step2')

        upstream = 0.0
        groups = [m2.gap_convs, m2.up_proj, m2.dn_proj]
        if not sfb:
            groups.append(m2.dir_convs)
        for group in groups:
            for param in group.parameters():
                if param.grad is not None:
                    upstream += param.grad.abs().sum().item()
        assert upstream > 0, 'inject 打开后，上游 gap/dir/proj 应获得非零梯度'
        print(GREEN + f'{tag} second backward upstream finite/nonzero, sum={upstream:.3e}' + RESET)

    m = BDR(256, num_levels=3)
    f4 = torch.randn(2, 256, 40, 40)
    z = m.dir_convs[1](f4).float()
    g = torch.softmax(z / (F.softplus(m.raw_tau).float() + 1e-3), dim=1)
    budget_err = (g.sum(dim=1) - 1).abs().max().item()
    assert budget_err < 1e-6
    print('P4 cross-direction budget |g_up+g_dn-1| =', budget_err)

    with torch.no_grad():
        nn.init.normal_(m.inject[0].weight, std=0.02)
        nn.init.normal_(m.inject[2].weight, std=0.02)
        p3 = torch.randn(1, 256, 80, 80)
        p4 = torch.randn(1, 256, 40, 40)
        p5 = torch.randn(1, 256, 20, 20)
        o = m([p3, p4, p5])
        assert all(torch.isfinite(t).all() for t in o), '端点直接路由后不得出现 NaN/Inf'
    print(GREEN + '端点直接路由 OK (无 -inf / 无 NaN/Inf)' + RESET)

    if torch.cuda.is_available():
        m16 = BDR(256).cuda().half()
        p3h = p3.cuda().half()
        p4h = p4.cuda().half()
        p5h = p5.cuda().half()
        o = m16([p3h, p4h, p5h])
        assert all(torch.isfinite(t).all() for t in o)
        print(GREEN + 'fp16(cuda) forward OK' + RESET)

    print(GREEN + 'BDR SAFE FIX self-test PASS' + RESET)
