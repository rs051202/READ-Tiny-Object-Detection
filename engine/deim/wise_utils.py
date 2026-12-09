
import math
import torch
import torch.nn.functional as F

__all__ = ['wise_scale_gate', 'wise_evidence_gates', 'wise_resid_gate',
           'wise_calibrate', 'nwd_cost', 'wise_o2m_augment', 'aligned_iou_cxcywh']


def wise_scale_gate(wh, thr: float = 0.025, temp: float = 0.00625):
    d = (wh[..., 0] * wh[..., 1]).clamp(min=0).sqrt()
    return torch.sigmoid((thr - d) / temp)


def _grid_offsets(win: int, device, dtype):
    r = torch.arange(win, device=device, dtype=dtype) - win // 2
    dy, dx = torch.meshgrid(r, r, indexing='ij')
    offs = torch.stack([dx.flatten(), dy.flatten()], dim=-1)
    w = torch.exp(-(offs * offs).sum(-1) / (2 * 0.8 ** 2))
    return offs, w / w.sum()


def _sample_win(E_i, xy, win: int):
    _, _, H, W = E_i.shape
    offs, _ = _grid_offsets(win, xy.device, torch.float32)
    cell = torch.tensor([1.0 / W, 1.0 / H], device=xy.device)
    pts = xy[:, None, :] + offs[None] * cell[None, None]
    grid = (pts * 2.0 - 1.0).unsqueeze(0)
    v = F.grid_sample(E_i.float(), grid, mode='bilinear',
                      padding_mode='border', align_corners=False)
    return v[0, 0]


def wise_evidence_gates(E, batch_idx, gt_xy, pred_xy,
                        win: int = 3, ring: int = 7, t_e: float = 1.0, eps: float = 1e-6):
    M = gt_xy.shape[0]
    R = torch.zeros(M, device=E.device)
    C = torch.zeros(M, device=E.device)
    _, gw = _grid_offsets(win, E.device, torch.float32)
    inner = win * win
    for b in torch.unique(batch_idx):
        m = batch_idx == b
        E_i = E[int(b)][None]
        v_gt_ring = _sample_win(E_i, gt_xy[m], ring)
        r_off, _ = _grid_offsets(ring, E.device, torch.float32)
        is_outer = (r_off.abs().amax(-1) > win // 2)
        ring_vals = v_gt_ring[:, is_outer]
        ring_mean = ring_vals.mean(-1)
        ring_std = ring_vals.std(-1, unbiased=False)
        gp_gt = (_sample_win(E_i, gt_xy[m], win) * gw[None]).sum(-1)
        z = (gp_gt - ring_mean) / (ring_std + 0.05 * ring_mean.abs() + eps)
        R[m] = F.relu(torch.tanh(z / t_e))
        gp_pred = (_sample_win(E_i, pred_xy[m], win) * gw[None]).sum(-1)
        C[m] = (gp_pred / (gp_gt + eps)).clamp(0.0, 1.0)
    return R, C


def aligned_iou_cxcywh(a, b, eps: float = 1e-9):
    ax0, ay0 = a[..., 0] - a[..., 2] / 2, a[..., 1] - a[..., 3] / 2
    ax1, ay1 = a[..., 0] + a[..., 2] / 2, a[..., 1] + a[..., 3] / 2
    bx0, by0 = b[..., 0] - b[..., 2] / 2, b[..., 1] - b[..., 3] / 2
    bx1, by1 = b[..., 0] + b[..., 2] / 2, b[..., 1] + b[..., 3] / 2
    iw = (torch.min(ax1, bx1) - torch.max(ax0, bx0)).clamp(min=0)
    ih = (torch.min(ay1, by1) - torch.max(ay0, by0)).clamp(min=0)
    inter = iw * ih
    union = (ax1 - ax0).clamp(min=0) * (ay1 - ay0).clamp(min=0) \
        + (bx1 - bx0).clamp(min=0) * (by1 - by0).clamp(min=0) - inter
    return inter / (union + eps)


def wise_resid_gate(layer_boxes, gt_boxes, tau_u: float = 0.05):
    ious = aligned_iou_cxcywh(layer_boxes, gt_boxes[None])
    return torch.tanh(ious.std(dim=0, unbiased=False) / tau_u)


def wise_calibrate(q, s, R, C, gu, lam: float = 0.3):
    return (q + lam * s * R * C * gu * (1.0 - q)).clamp(max=1.0)


def nwd_cost(out_bbox, tgt_bbox, c: float = 0.02):
    ga = torch.cat([out_bbox[..., :2], out_bbox[..., 2:] / 2], dim=-1)
    gb = torch.cat([tgt_bbox[..., :2], tgt_bbox[..., 2:] / 2], dim=-1)
    d = torch.cdist(ga.float(), gb.float(), p=2)
    return 1.0 - 2.0 * torch.exp(-d / c)


def wise_o2m_augment(pred_boxes, targets, indices,
                     k: int = 2, iou_thr: float = 0.25, tiny_thr: float = 0.0625):
    out = []
    for b, (src, tgt) in enumerate(indices):
        boxes_t = targets[b]['boxes']
        T = boxes_t.shape[0]
        if T == 0:
            out.append((src, tgt))
            continue
        tiny = (boxes_t[:, 2] * boxes_t[:, 3]).clamp(min=0).sqrt() < tiny_thr
        if not bool(tiny.any()):
            out.append((src, tgt))
            continue
        iou = aligned_iou_cxcywh(pred_boxes[b][:, None], boxes_t[None])
        used = torch.zeros(pred_boxes.shape[1], dtype=torch.bool, device=iou.device)
        used[src] = True
        iou_m = iou.masked_fill(used[:, None], -1.0)
        iou_m = iou_m.masked_fill(~tiny[None, :], -1.0)
        vals, qidx = torch.topk(iou_m, min(k, iou_m.shape[0]), dim=0)
        cand = [(float(vals[j, t]), int(qidx[j, t]), int(t))
                for t in range(T) for j in range(vals.shape[0]) if float(vals[j, t]) > iou_thr]
        cand.sort(key=lambda x: -x[0])
        ex_s, ex_t, taken = [], [], set()
        for _, qi, ti in cand:
            if qi in taken or used[qi]:
                continue
            taken.add(qi)
            ex_s.append(qi)
            ex_t.append(ti)
        if ex_s:
            dev = src.device
            src = torch.cat([src, torch.tensor(ex_s, dtype=torch.int64, device=dev)])
            tgt = torch.cat([tgt, torch.tensor(ex_t, dtype=torch.int64, device=dev)])
        out.append((src, tgt))
    return out


if __name__ == '__main__':
    torch.manual_seed(0)
    wh = torch.tensor([[0.009, 0.009], [0.025, 0.025], [0.0625, 0.0625]])
    s = wise_scale_gate(wh)
    print('scale gate:', [round(float(v), 3) for v in s])
    assert s[0] > 0.9 and abs(s[1] - 0.5) < 0.02 and s[2] < 0.01

    E = torch.zeros(1, 1, 40, 40) + 0.2
    E[0, 0, 18:22, 18:22] = 5.0
    E = E / E.mean()
    gt = torch.tensor([[0.5, 0.5], [0.2, 0.2]])
    pred_on = torch.tensor([[0.5, 0.5], [0.2, 0.2]])
    R, C = wise_evidence_gates(E, torch.zeros(2, dtype=torch.long), gt, pred_on)
    print(f'R blob={R[0]:.3f} flat={R[1]:.3f} | C on={C[0]:.3f}')
    assert R[0] > 0.6 and R[1] < 0.1 and C[0] > 0.9
    _, C_off = wise_evidence_gates(E, torch.zeros(1, dtype=torch.long),
                                   gt[:1], torch.tensor([[0.30, 0.30]]))
    print(f'C off-evidence={C_off[0]:.3f}')
    assert C_off[0] < 0.3, 'query off the evidence must get low consistency'

    gtb = torch.tensor([[0.5, 0.5, 0.02, 0.02]])
    stable = gtb[None].repeat(4, 1, 1) + 0.00005 * torch.randn(4, 1, 4)
    jitter = gtb[None].repeat(4, 1, 1)
    jitter[:, 0, 0] += torch.tensor([0.0, 0.01, 0.002, 0.02])
    g_s = wise_resid_gate(stable, gtb)
    g_j = wise_resid_gate(jitter, gtb)
    print(f'resid gate: stable={g_s[0]:.3f} jitter={g_j[0]:.3f}')
    assert g_s[0] < 0.1 and g_j[0] > 0.5

    q = torch.tensor([0.4, 0.9])
    qh = wise_calibrate(q, torch.tensor([1.0, 0.0]), torch.tensor([0.9, 0.9]),
                        torch.tensor([0.9, 0.9]), torch.tensor([0.8, 0.8]))
    print('calibrate:', [round(float(v), 4) for v in qh])
    assert qh[0] > q[0] and abs(float(qh[1] - q[1])) < 1e-6 and qh.max() <= 1.0

    t = torch.tensor([[0.5, 0.5, 0.01, 0.01]])
    shifts = [0.0, 0.002, 0.004, 0.02]
    preds = torch.tensor([[0.5 + dx, 0.5, 0.01, 0.01] for dx in shifts])
    cn = nwd_cost(preds, t).squeeze(1)
    print('nwd cost by shift:', [round(float(v), 3) for v in cn])
    assert torch.all(cn[1:] >= cn[:-1] - 1e-6) and cn[-1] > cn[0]

    pred = torch.zeros(1, 6, 4)
    pred[0, 0] = torch.tensor([0.30, 0.30, 0.020, 0.020])
    pred[0, 1] = torch.tensor([0.301, 0.30, 0.020, 0.020])
    pred[0, 2] = torch.tensor([0.302, 0.301, 0.020, 0.020])
    pred[0, 3] = torch.tensor([0.7, 0.7, 0.2, 0.2])
    pred[0, 4] = torch.tensor([0.71, 0.7, 0.2, 0.2])
    pred[0, 5] = torch.tensor([0.9, 0.1, 0.01, 0.01])
    targets = [{'boxes': torch.tensor([[0.30, 0.30, 0.02, 0.02], [0.7, 0.7, 0.2, 0.2]]),
                'labels': torch.tensor([1, 2])}]
    ind = [(torch.tensor([0, 3]), torch.tensor([0, 1]))]
    aug = wise_o2m_augment(pred, targets, ind, k=2, iou_thr=0.25)
    src_a, tgt_a = aug[0]
    print('o2m: src', src_a.tolist(), 'tgt', tgt_a.tolist())
    assert set(src_a.tolist()) == {0, 3, 1, 2} and tgt_a.tolist().count(0) == 3, \
        'tiny GT must gain 2 extras; large GT must gain none'
    assert len(set(src_a.tolist())) == len(src_a), 'no duplicated query claims'

    print('ALL WISE-UTILS TESTS PASSED')
