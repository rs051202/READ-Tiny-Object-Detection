'''
SFP-DEIM 自研模块 4：BDR (Bidirectional Deficiency Routing) 双向缺口路由
=====================================================================================
动机 (与 SERA 严格互补的"另一半"):
    SERA 解决的是"哪里有细小结构 -> 把 P2 证据分给谁"(证据驱动 / 看优势)。
    但金字塔各层在 FPN/PAN 之后仍然各自独立地决定自身表征: 一个位置若自身语义不足
    (远处密集人群)或自身细节不足(大目标内部), 没有任何机制让它主动去别的尺度"取"。
    BDR 把跨尺度交互重构为 "缺口驱动的有限预算路由问题" (deficiency-driven routing):
        自身越不确定的位置, 越应该从其他尺度取信息; 而"向上取"与"向下取"语义不同,
        必须解耦并在同一份缺口预算下竞争。

融合来源(本项目模块库 + 同赛道 2026 工作):
    1. EdgeFusionNet (PR 179, 2026) 的 ScaleFusion Block
         -> 互补门 (1 - A) ⊙ Cross(F') 的"缺口"思想 (本模块的 sfb_mode 即其复现)
    2. DFFormer (TGRS 2026) 的 MPFM
         -> 相邻尺度联合统计生成互条件门
    3. mokuai/002 AFPN (2024 一区)
         -> 非相邻跨层通路
    4. 本项目 SERA
         -> softmax 有限预算竞争分配的方法论(此处从"跨尺度"迁移到"跨方向")

核心机制(区别于全部来源的两处创新):
    (1) 方向解耦 (Direction Decoupling):
        SFB/MPFM 的门是"方向盲"的标量: 同一个 (1-A) 同时决定从上层取和从下层取。
        但两个方向的语义完全不同 ——
            向上取(coarse->fine): 取语义/上下文, 对 8px 目标是污染;
            向下取(fine->coarse): 取细节/边界, 对大目标是噪声。
        BDR 为两个方向分设通路, 使"取什么"可按位置区分。
    (2) 跨方向预算竞争 (Cross-Direction Budget Competition):
            [g_up, g_dn] = softmax([z_up, z_dn] / tau, dim=direction)
        两个方向在同一份缺口预算 D 下竞争(g_up + g_dn = 1), 而 SFB/MPFM 是逐位置
        独立 sigmoid、无预算概念 —— 这与 SERA 的跨尺度竞争同源, 使两个创新共享
        统一的"有限预算分配"理论线索, 而非机制拼盘。
    (3) 缺口图承自 SFB 但改为零参数可退化: D = 1 - sigmoid(Conv(F)),
        sfb_mode=True 时关闭方向竞争并退化为公式(13)(14), 直接作为对照臂。
    (4) 注入器单层零初始化: step-0 严格逐位等价 baseline。
        不再叠加零初值外层门，避免双零死锁。

与 SERA 的正交性(可写入论文):
    SERA:  证据驱动, 看"哪里有优势", 信号来自 P2 的 Haar 高频能量, 单向注入。
    BDR :  缺口驱动, 看"哪里有劣势", 信号来自各层自身置信度, 双向路由。
    两者无共同计算项(BDR 完全不计算小波/高频), 数学上互补。

接口: BDR(hidden_dim, num_levels=3)
      forward([P3,P4,P5]) -> [P3',P4',P5']
      P3:[B,C,H,W] P4:[B,C,H/2,W/2] P5:[B,C,H/4,W/4]
依赖: 仅 PyTorch
'''

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ['BDR']


def _zero_conv(c1, c2, k=1):
    """零初始化 1x1/3x3 卷积: 输出恒为 0, 保证 step-0 等价 baseline。"""
    conv = nn.Conv2d(c1, c2, k, 1, k // 2)
    nn.init.zeros_(conv.weight)
    nn.init.zeros_(conv.bias)
    return conv


class BDR(nn.Module):
    """双向缺口路由: 各尺度按自身缺口, 在"向上取/向下取"之间竞争分配有限预算。

    Args:
        hidden_dim:  各层通道数(FPN/PAN 输出后各层同为 hidden_dim)
        num_levels:  金字塔层数(默认 3, 对应 P3/P4/P5)
        tau_init:    跨方向竞争温度初值(可学习)
        sfb_mode:    True 时退化为 EdgeFusionNet ScaleFusion Block 的门控形式
                     (关闭方向解耦与竞争), 用作对照消融臂
        detach_gate: True 时缺口图不回传梯度(更稳, 但表达力略弱); 默认 False
    """

    def __init__(self, hidden_dim: int = 256, num_levels: int = 3,
                 tau_init: float = 1.0, sfb_mode: bool = False,
                 detach_gate: bool = False, eps: float = 1e-4):
        super().__init__()
        assert num_levels >= 2, 'BDR 需要至少 2 个尺度'
        self.num_levels = num_levels
        self.sfb_mode = sfb_mode
        self.detach_gate = detach_gate
        self.eps = eps

        # (1) 缺口图预测头: D = 1 - sigmoid(conv(F)); bias 初始化为 +2.0 使 sigmoid≈0.88,
        #     即起点缺口 D≈0.12(小而非零), 避免训练初期大量跨尺度信息涌入。
        self.gap_convs = nn.ModuleList()
        for _ in range(num_levels):
            c = nn.Conv2d(hidden_dim, 1, 1)
            nn.init.zeros_(c.weight)
            nn.init.constant_(c.bias, 2.0)
            self.gap_convs.append(c)

        # (2) 方向 logit 头(仅非 sfb_mode): 每层预测 [z_up, z_dn], 零初始化 -> 起点均分
        if not sfb_mode:
            self.dir_convs = nn.ModuleList([_zero_conv(hidden_dim, 2) for _ in range(num_levels)])
            self.raw_tau = nn.Parameter(torch.log(torch.expm1(torch.tensor(float(tau_init)))))

        # (3) 跨尺度对齐投影: 把邻层特征投到本层空间(1x1, 非零初始化, 需具备表达力)
        #     up_proj[i]: 来自更粗层 (i+1) 的上采样通路; dn_proj[i]: 来自更细层 (i-1) 的下采样通路
        self.up_proj = nn.ModuleList([
            nn.Conv2d(hidden_dim, hidden_dim, 1) if i < num_levels - 1 else nn.Identity()
            for i in range(num_levels)
        ])
        self.dn_proj = nn.ModuleList([
            nn.Conv2d(hidden_dim, hidden_dim, 1) if i > 0 else nn.Identity()
            for i in range(num_levels)
        ])

        # (4) 零初始化注入器 -> step-0 严格等价 baseline。
        #     注意: 此处只允许"单层"零初始化。若再叠一个零初值的标量门 gamma,
        #     则 dL/dgamma = inject(routed) = 0 且 dL/dinject = gamma * routed = 0,
        #     形成双零死锁, 模块永久无梯度(与 SERA 的 inject 单层零初始化约定一致)。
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

            # ---- 缺口图: 自身越确定(A->1) 缺口越小 ----
            A = torch.sigmoid(self.gap_convs[i](f))
            D = 1.0 - A
            if self.detach_gate:
                D = D.detach()

            # ---- 两个方向的跨尺度来源 ----
            src_up = None   # 来自更粗尺度 (i+1): 语义/上下文
            if i < L - 1:
                src_up = self._resize(self.up_proj[i](feats[i + 1]), size)
            src_dn = None   # 来自更细尺度 (i-1): 细节/边界
            if i > 0:
                src_dn = self._resize(self.dn_proj[i](feats[i - 1]), size)

            if self.sfb_mode:
                # ---- 对照臂: 退化为 SFB 公式(13)(14) 的方向盲互补门 ----
                cross = 0.0
                if src_up is not None:
                    cross = cross + src_up
                if src_dn is not None:
                    cross = cross + src_dn
                routed = D * cross
            else:
                # ---- 创新: 方向解耦 + 跨方向预算竞争 ----
                # 重要数值修复:
                #   旧版在端点层把缺失方向写成 -inf，再做 z / learnable_tau。
                #   forward 虽然 finite，但 backward 对 tau 会出现 0 * inf -> NaN，
                #   raw_tau 在第一个 optimizer.step 后被污染，随后整网 loss 归零/异常。
                #   因此：只有当两个方向都真实存在时才进行 softmax 竞争；
                #   端点层只有一个来源，直接走该来源，不构造 -inf，也不让 tau 参与。
                if src_up is not None and src_dn is not None:
                    z = self.dir_convs[i](f).float()                # [B,2,H,W]
                    tau = F.softplus(self.raw_tau).float() + 1e-3
                    g = torch.softmax(z / tau, dim=1).to(f.dtype)   # g_up + g_dn = 1
                    routed = g[:, 0:1] * src_up + g[:, 1:2] * src_dn
                elif src_up is not None:
                    # P3: 仅存在 coarse -> fine 来源
                    routed = src_up
                elif src_dn is not None:
                    # P5: 仅存在 fine -> coarse 来源
                    routed = src_dn
                else:
                    # 理论上 num_levels>=2 时不会进入；保留安全退化。
                    routed = torch.zeros_like(f)

                routed = D * routed

            # ---- 零初始化注入(单层, 见 __init__ 中关于双零死锁的说明) ----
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

        # 1) 多尺度 + step-0 严格等价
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

        # 2) 第一次 backward: inject 应有梯度；上游因 inject=0 可为 0，但所有梯度必须 finite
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

        # 3) AdamW lr=0 安全性: 模拟真实 warmup iter0，step 后所有参数仍必须 finite
        opt0 = torch.optim.AdamW(m.parameters(), lr=0.0)
        opt0.step()
        _assert_all_params_finite(m, tag + '/adamw_lr0')
        print(GREEN + f'{tag} AdamW(lr=0) step finite' + RESET)

        # 4) 用非零 lr 打开 inject 后，再做一次 backward，确认上游开始获得 finite 梯度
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

    # 5) 中间层方向预算竞争验证（仅 P4 同时存在 up/down）
    m = BDR(256, num_levels=3)
    f4 = torch.randn(2, 256, 40, 40)
    z = m.dir_convs[1](f4).float()
    g = torch.softmax(z / (F.softplus(m.raw_tau).float() + 1e-3), dim=1)
    budget_err = (g.sum(dim=1) - 1).abs().max().item()
    assert budget_err < 1e-6
    print('P4 cross-direction budget |g_up+g_dn-1| =', budget_err)

    # 6) 端点层数值安全：不再使用 -inf mask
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
