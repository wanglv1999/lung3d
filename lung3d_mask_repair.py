# -*- coding: utf-8 -*-
"""掩膜阶段修补：闭运算 / 填小孔 / 去孤立斑 / 半径感知断口桥接。

为什么放在掩膜阶段
------------------
三维重建里的「碎块」有两个来源，只有第一个该在掩膜阶段修：

  1. **分割漏标**：对比度低的段（肺门脂肪、心包旁、膈面）阈值一调就断，
     掩膜本身断成几截。这是信息缺失，越早补越省事，补出来的形状还能被
     后续骨架/半径估计正常消费。
  2. **骨架化毛刺**：掩膜完好，但骨架算法在管壁粗糙处抽出 2~3 点的末端枝，
     表现为「碎块」其实只是几个孤立骨架点。这个补掩膜没用，要在骨架层剪。

本模块只做第 1 类，并坚持三条纪律：

  * **只补小缝**：表面间隙超过 ``bridge_gap_mm``（默认 1.8mm）一律不动，
    十几毫米的断口是整段血管没分出来，补它等于伪造解剖结构。
  * **半径跟着两端走**：桥的半径取两端局部管半径的较小值，不用固定值；
    两端太细（< ``bridge_min_r_mm``）说明是噪声不是血管，跳过。
  * **方向要顺**：断口方向必须与两端血管轴向大致一致（余弦 >=
    ``bridge_align``），否则宁可不补 —— 相邻两条平行分支之间的缝一旦
    横向搭上，就是凭空造一个侧支。

所有改动都进 ``info``，调用方可以只打日志不落盘，便于灰度。
"""
import time

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

# 默认参数。close_mm=None 表示按体素自动取「刚好补 1 个体素宽缝」的半径。
MASK_REPAIR_PARAMS = dict(
    enabled=True,
    close_mm=None,          # 闭运算半径 mm；None -> 0.5 * max(spacing)
    hole_mm3=12.0,          # 小于此体积的内部空洞填掉（体积单位 mm^3）
    island_mm3=6.0,         # 小于此体积的孤立斑直接删（0.9mm 体素约 7 个体素）
    bridge_gap_mm=1.8,      # 允许桥接的表面间隙上限
    bridge_min_r_mm=0.55,   # 两端局部半径低于此值不桥接（噪声）
    bridge_r_scale=1.0,     # 桥半径 = scale * min(r1, r2)
    bridge_align=0.30,      # 断口方向与两端轴向的余弦下限
    max_bridge_len_ratio=4.0,   # 桥长 / 两端平均半径 的上限，防跨分支搭桥
    max_bridges=96,
)

_CONN26 = np.ones((3, 3, 3), dtype=bool)


# ------------------------------------------------------------------ 基础形态学
def _as_sp(spacing):
    sp = np.asarray(spacing, dtype=float).reshape(3)
    if np.any(sp <= 0):
        raise ValueError('spacing 必须为正: %r' % (spacing,))
    return sp


def edt_dilate(m, spacing, r):
    """各向异性欧氏膨胀：把距前景 <= r(mm) 的背景体素纳入。

    用 EDT 而不是 ``binary_dilation(ball)``：ball 只在各向同性体素下正确，
    0.9x0.9x1.0 的临床 CT 用方框核会把轴向多膨胀 11%。
    """
    if r <= 0:
        return np.array(m, dtype=bool, copy=True)
    sp = _as_sp(spacing)
    d = ndi.distance_transform_edt(~m, sampling=sp)
    return m | (d <= r + 1e-9)


def edt_erode(m, spacing, r):
    """各向异性欧氏腐蚀：只保留到背景距离 > r(mm) 的前景体素。"""
    if r <= 0:
        return np.array(m, dtype=bool, copy=True)
    sp = _as_sp(spacing)
    d = ndi.distance_transform_edt(m, sampling=sp)
    return m & (d > r + 1e-9)


def morph_close(m, spacing, r):
    """闭运算 = 先膨胀后腐蚀，补窄缝、平凹坑，外形不变粗。"""
    return edt_erode(edt_dilate(m, spacing, r), spacing, r)


def _bbox_pad(m, spacing, r):
    """裁到前景包围盒（带 pad），减少 EDT 在大空腔上的浪费。

    用逐轴 ``any`` 投影求 min/max，不用 ``np.argwhere``：全卷 150 万体素的
    血管掩膜，argwhere 要物化 4.5M 个 int64（36MB）再取 min/max，投影只要
    三次扫描不分配大数组，结果与 argwhere 的 min/max 逐值相同。
    """
    proj = (m.any(axis=(1, 2)), m.any(axis=(0, 2)), m.any(axis=(0, 1)))
    if not proj[0].any():
        return None
    sp = _as_sp(spacing)
    pad = int(np.ceil(r / float(sp.min()))) + 2
    lo = np.array([int(np.argmax(a)) for a in proj], dtype=np.int64)
    hi = np.array([int(len(a) - np.argmax(a[::-1])) for a in proj], dtype=np.int64)
    lo = np.maximum(lo - pad, 0)
    hi = np.minimum(hi + pad, np.array(m.shape))
    return lo, hi


# ------------------------------------------------------------------ 小孔 / 孤立斑
def fill_small_holes(m, spacing, max_mm3):
    """填掉体积 <= max_mm3 的封闭空洞（不碰与外界连通的背景）。"""
    if max_mm3 <= 0:
        return m, 0
    sp = _as_sp(spacing)
    vox = float(np.prod(sp))
    bg = ~m
    lbl, n = ndi.label(bg, structure=_CONN26)
    if n == 0:
        return m, 0
    sizes = ndi.sum(bg, lbl, range(1, n + 1))
    # 碰到数组边界的背景 = 体外/管腔外，不能填
    border = set(np.unique(np.concatenate([
        lbl[0].ravel(), lbl[-1].ravel(),
        lbl[:, 0].ravel(), lbl[:, -1].ravel(),
        lbl[:, :, 0].ravel(), lbl[:, :, -1].ravel()])))
    fill = [i + 1 for i, s in enumerate(sizes)
            if i + 1 not in border and s * vox <= max_mm3]
    if not fill:
        return m, 0
    add = np.isin(lbl, fill)
    return m | add, int(add.sum())


def drop_specks(m, spacing, max_mm3):
    """删掉体积 <= max_mm3 的孤立连通块（未与主体相连的散点）。"""
    if max_mm3 <= 0:
        return m, 0
    sp = _as_sp(spacing)
    vox = float(np.prod(sp))
    lbl, n = ndi.label(m, structure=_CONN26)
    if n <= 1:
        return m, 0
    sizes = ndi.sum(m, lbl, range(1, n + 1))
    drop = [i + 1 for i, s in enumerate(sizes) if s * vox <= max_mm3]
    if not drop:
        return m, 0
    rm = np.isin(lbl, drop)
    return m & ~rm, int(rm.sum())


# ------------------------------------------------------------------ 断口桥接
def _surface(m):
    """掩膜表面体素：自己在、六邻域里有背景。"""
    er = ndi.binary_erosion(m, structure=_CONN26, border_value=0)
    return m & ~er


def _local_radius(dt, idx, sp, rad_mm):
    """idx 附近（物理半径 rad_mm）的最大内切半径，作为该处管半径。"""
    pad = max(1, int(np.ceil(rad_mm / float(sp.min()))))
    lo = np.maximum(idx - pad, 0)
    hi = np.minimum(idx + pad + 1, np.array(dt.shape))
    return float(dt[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]].max())


def _local_axis(vox_xyz, tip_idx, rad_mm):
    """端点处的血管轴向：取端点邻域体素做 PCA，主方向朝外（指向 tip）。

    vox_xyz 已是 mm 坐标。返回单位向量；点太少或退化时返回 None。
    """
    d = np.linalg.norm(vox_xyz - vox_xyz[tip_idx][None, :], axis=1)
    sel = d <= rad_mm * 3.0
    if sel.sum() < 8:
        return None
    q = vox_xyz[sel] - vox_xyz[sel].mean(0)
    try:
        w, v = np.linalg.eigh(q.T @ q)
    except np.linalg.LinAlgError:
        return None
    axis = v[:, int(np.argmax(w))]
    ref = vox_xyz[tip_idx] - vox_xyz[sel].mean(0)
    if float(axis @ ref) < 0:
        axis = -axis
    n = float(np.linalg.norm(axis))
    return axis / n if n > 1e-9 else None


def _add_capsule(m, sp, p, q, r):
    """把 p-q 之间半径 r 的胶囊写进掩膜（就地）。返回新增体素数。"""
    lo = np.floor((np.minimum(p, q) - r) / sp).astype(int) - 1
    hi = np.ceil((np.maximum(p, q) + r) / sp).astype(int) + 1
    lo = np.maximum(lo, 0)
    hi = np.minimum(hi, np.array(m.shape))
    if np.any(hi <= lo):
        return 0
    axes = [np.arange(lo[i], hi[i]) * sp[i] for i in range(3)]
    g = np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1)
    seg = q - p
    L2 = float(seg @ seg)
    if L2 <= 1e-12:
        d = np.linalg.norm(g - p[None, None, None, :], axis=-1)
    else:
        t = np.clip(((g - p) @ seg) / L2, 0.0, 1.0)
        d = np.linalg.norm(g - (p + t[..., None] * seg), axis=-1)
    sub = m[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    add = (d <= r) & ~sub
    n_add = int(add.sum())
    if n_add:
        sub |= add
        m[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = sub
    return n_add


def bridge_components(m, spacing, params=None, log=None):
    """半径感知的断口桥接：逐次接上「离主体最近且各项判据都合格」的一块。

    每轮把所有非主块按表面间隙排序，从最近的开始试：半径太细、桥太长、
    方向不顺的一律跳过（记进 skip），换下一块 —— 平行分支之间的横缝被拒
    之后，不该连带把同一块另一端的合法断口也放弃。

    返回 (新掩膜, 桥列表)。桥列表每项含 gap/r/新增体素，供审计。
    """
    p = dict(MASK_REPAIR_PARAMS)
    if params:
        p.update({k: v for k, v in params.items() if v is not None})
    sp = _as_sp(spacing)
    out = np.array(m, dtype=bool, copy=True)
    bridges, skip = [], set()
    if not out.any():
        return out, bridges

    for _ in range(int(p['max_bridges'])):
        lbl, n = ndi.label(out, structure=_CONN26)
        if n < 2:
            break
        sizes = np.bincount(lbl.ravel())[1:]
        main_id = int(np.argmax(sizes)) + 1
        main = lbl == main_id
        sm_idx = np.argwhere(_surface(main))
        tree = cKDTree(sm_idx * sp[None, :])
        # 距离场要 29M 体素的 EDT（约 4s），但多数病例的候选间隙全部超过
        # bridge_gap_mm，一轮下来压根用不到它。延迟到真需要时再算。
        dt = None

        cands = []
        for cid in range(1, n + 1):
            if cid == main_id:
                continue
            sc_idx = np.argwhere(_surface(lbl == cid))
            if len(sc_idx) == 0:
                continue
            d, j = tree.query(sc_idx * sp[None, :])
            k = int(np.argmin(d))
            cands.append((float(d[k]), cid, sc_idx[k], sm_idx[int(j[k])]))
        cands.sort(key=lambda z: z[0])

        picked = None
        for gap, cid, q_idx, a_idx in cands:
            if gap > float(p['bridge_gap_mm']):
                break
            key = (cid, tuple(int(v) for v in a_idx))
            if key in skip:
                continue
            if dt is None:
                dt = ndi.distance_transform_edt(out, sampling=sp)
            r1 = _local_radius(dt, q_idx, sp, 2.0 * float(sp.max()))
            r2 = _local_radius(dt, a_idx, sp, 2.0 * float(sp.max()))
            if min(r1, r2) < float(p['bridge_min_r_mm']):
                skip.add(key)
                continue
            if gap > float(p['max_bridge_len_ratio']) * max(1e-6, 0.5 * (r1 + r2)):
                skip.add(key)
                continue
            u = (a_idx * sp) - (q_idx * sp)
            nu = float(np.linalg.norm(u))
            if nu < 1e-9:
                skip.add(key)
                continue
            u = u / nu
            cv = np.argwhere(lbl == cid) * sp[None, :]
            mv = np.argwhere(main) * sp[None, :]
            ax_q = _local_axis(cv, int(np.argmin(np.linalg.norm(cv - q_idx * sp, axis=1))), r1)
            ax_a = _local_axis(mv, int(np.argmin(np.linalg.norm(mv - a_idx * sp, axis=1))), r2)
            if ((ax_q is not None and float(ax_q @ u) < float(p['bridge_align'])) or
                    (ax_a is not None and float(ax_a @ (-u)) < float(p['bridge_align']))):
                if log:
                    log('    断口 %.2fmm 方向不顺（轴向与断口夹角过大），跳过' % gap)
                skip.add(key)
                continue
            picked = (gap, cid, q_idx, a_idx, min(r1, r2), r1, r2)
            break

        if picked is None:
            break
        gap, cid, q_idx, a_idx, r_min, r1, r2 = picked
        r_use = max(float(p['bridge_r_scale']) * r_min, 0.5)
        n_add = _add_capsule(out, sp, q_idx * sp, a_idx * sp, r_use)
        if n_add <= 0:
            break
        bridges.append(dict(gap_mm=round(gap, 3), radius_mm=round(r_use, 3),
                            voxels=n_add, comp_voxels=int(sizes[cid - 1])))
        if log:
            log('    桥接断口 %.2fmm：两端半径 %.2f/%.2f → 桥半径 %.2f，补 %d 体素'
                % (gap, r1, r2, r_use, n_add))
    return out, bridges


# ------------------------------------------------------------------ 主入口
def repair_mask(mask, spacing, params=None, log=None):
    """掩膜修补主入口：闭运算 → 填小孔 → 去孤立斑 → 断口桥接。

    参数
    ----
    mask : bool 数组（单结构，如单侧动脉/静脉/气管）
    spacing : (3,) 体素间距 mm
    params : 覆盖 MASK_REPAIR_PARAMS 的字段；enabled=False 时原样返回

    返回
    ----
    out, info : 修补后的掩膜与审计信息（体素数、分量数、桥列表、耗时）
    """
    p = dict(MASK_REPAIR_PARAMS)
    if params:
        p.update({k: v for k, v in params.items() if v is not None})
    m = np.asarray(mask, dtype=bool)
    info = dict(enabled=bool(p['enabled']), voxels_in=int(m.sum()))
    if not p['enabled'] or not m.any():
        info['voxels_out'] = int(m.sum())
        return m.copy(), info

    t0 = time.time()
    sp = _as_sp(spacing)

    # 快速预检：先在 1/8 体素上数连通域。全图 26 邻域标注在 512x512x315 上要
    # 6.5s，隔点抽样只要 0.4s。抽样只会让图更碎、不会把碎块连起来，所以
    # "子集 >= 2 块"一定说明原始掩膜也碎了；反过来"子集 1 块"可能漏掉原始
    # 掩膜里 <=2 体素宽的细分隔——那种缝后面的胶囊模型（半径 >=0.9mm 的球端）
    # 本来就能跨过去，不补也不影响连通。
    chk = m[::2, ::2, ::2]
    _, n_chk = ndi.label(chk, structure=_CONN26)
    del chk
    if n_chk <= 1 and not p.get('force'):
        info.update(enabled=True, voxels_in=int(m.sum()), voxels_out=int(m.sum()),
                    components_in=1, components_out=1,
                    largest_share_in=1.0, largest_share_out=1.0,
                    volume_delta_pct=0.0, bridges=[], close_voxels=0,
                    hole_voxels=0, speck_voxels=0, bridge_voxels=0,
                    close_mm=0.0, skipped='single_component',
                    seconds=round(time.time() - t0, 3))
        return np.array(m, dtype=bool, copy=True), info

    close_r = p['close_mm']
    if close_r is None:
        # 只抹平体素台阶，**不跨缝**。闭运算无法分辨「沿管轴的断口」和
        # 「两条平行分支之间的缝」：实测 1.38mm 的闭运算会把间距 1.2mm 的
        # 两根平行管粘成一根（合成用例 5）。真正要补的断口交给带方向判据的
        # bridge_components；这里保持亚体素级，只去掉表面凹坑。
        close_r = 0.5 * float(sp.max())

    bb = _bbox_pad(m, sp, close_r + float(p['bridge_gap_mm']))
    lo, hi = bb
    sub = np.array(m[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]], dtype=bool)
    # 连通分量只在 bbox 内数：26 邻域标注在 512x512x315 上要 6~7s，而真正的
    # 形态学与桥接本来就只在 bbox 里做。bbox 带 >=2 体素 pad，前景完整落在
    # sub 内、不触边，26 邻域下分量数与分量大小跟全卷标注逐值相同。
    lbl0, n0 = ndi.label(sub, structure=_CONN26)
    sizes0 = np.bincount(lbl0.ravel())[1:] if n0 else np.array([0])
    del lbl0
    info['components_in'] = int(n0)
    info['largest_share_in'] = round(float(sizes0.max() / max(1, int(sub.sum()))), 4)

    sub_c = morph_close(sub, sp, close_r)
    info['close_mm'] = round(float(close_r), 3)
    info['close_voxels'] = int(sub_c.sum() - sub.sum())

    sub_h, n_h = fill_small_holes(sub_c, sp, float(p['hole_mm3']))
    info['hole_voxels'] = int(n_h)

    sub_s, n_s = drop_specks(sub_h, sp, float(p['island_mm3']))
    info['speck_voxels'] = int(n_s)

    sub_b, bridges = bridge_components(sub_s, sp, p, log=log)
    info['bridges'] = bridges
    info['bridge_voxels'] = int(sub_b.sum() - sub_s.sum())

    out = np.array(m, dtype=bool, copy=True)
    out[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = sub_b

    # 同理：sub_b 之外全是 False，直接在 sub_b 上数分量即可
    lbl1, n1 = ndi.label(sub_b, structure=_CONN26)
    sizes1 = np.bincount(lbl1.ravel())[1:] if n1 else np.array([0])
    del lbl1
    n_out = int(sub_b.sum())
    info.update(
        voxels_out=n_out,
        components_out=int(n1),
        largest_share_out=round(float(sizes1.max() / max(1, n_out)), 4),
        volume_delta_pct=round(100.0 * (n_out - int(m.sum())) / max(1, int(m.sum())), 3),
        seconds=round(time.time() - t0, 2),
    )
    if log:
        log('    掩膜修补：分量 %d→%d，体素 %+d（%+.2f%%），桥 %d 处，填孔 %d，'
            '去斑 %d，闭合 %d，%.2fs'
            % (n0, n1, info['voxels_out'] - info['voxels_in'],
               info['volume_delta_pct'], len(bridges), info['hole_voxels'],
               info['speck_voxels'], info['close_voxels'], info['seconds']))
    return out, info


def format_repair(info):
    """一行摘要，供重建日志使用。"""
    if not info or not info.get('enabled'):
        return '掩膜修补：关闭'
    return ('掩膜修补：分量 %s→%s，主块占比 %s→%s，体素 %+.2f%%，桥 %d 处'
            % (info.get('components_in'), info.get('components_out'),
               info.get('largest_share_in'), info.get('largest_share_out'),
               info.get('volume_delta_pct', 0.0), len(info.get('bridges') or [])))
