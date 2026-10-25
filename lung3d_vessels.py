#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Lung3D 血管骨架重建子模块

把「先建骨架 -> 再沿骨架算直径 -> 分支级剪枝 -> 胶囊并集」这套细径化算法
封装成 refine_vessel_mask()，供 lung3d_reconstruct.process_case 调用。

另外提供标签元数据（含结构名称）写入 NIfTI 扩展的函数，方便小程序端读取。

不依赖 vtk，只用 numpy / scipy / skimage。
"""
import json

import numpy as np
from scipy import ndimage as ndi, sparse
from scipy.sparse import csgraph

# 默认参数。delta: 统一削薄量(mm)；frac: 肺门起内 1/frac 全保留；
# rmax: 外周要求的最小半径(mm)；rmin: 分支平均半径低于此值整条省略；
# r_floor: 半径下限(mm)，None 时自动取 max(0.5*最厚体素, 0.9*rmin)；
# step: 沿骨架放置球体的间隔(mm)，必须小于 2*r_floor 才能保证相邻球体相交
#
# rmin / rmax 是「按肺门距离分级」的两个半径阈值（单位 mm 半径，直径 = 2 倍）：
#   * 肺门内 1/frac（默认 1/3）：只要求 r >= rmin，低于它的分支整条省略；
#   * 出肺门以后：要求随距离线性抬升 rmax*t，t=1（最远端）时要求 r >= rmax。
# 现状等价于「近端保留约 2mm 直径、外周只留 3mm 以上」，与医生阅片习惯一致：
# 肺门附近要看到段级分支，外周细支太多反而糊成一片。
# r_floor 自动取 max(0.5*最厚体素, 0.9*rmin) ≈ 0.9mm，保证不低于半个体素，
# 否则等值面在层间时有时无，表现为「血管断成虚线」。
VESSEL_REFINE_PARAMS = dict(delta=0.30, frac=0.33, rmax=1.5, rmin=1.0,
                            step=0.6, r_floor=None)

_OFFS = [(dz, dy, dx)
         for dz in (-1, 0, 1) for dy in (-1, 0, 1) for dx in (-1, 0, 1)
         if not (dz == 0 and dy == 0 and dx == 0)]


# ---------------------------------------------------------------- 骨架图
def _build_graph(skel):
    pts = np.argwhere(skel)
    flat = np.ravel_multi_index(pts.T, skel.shape)
    lookup = {int(f): i for i, f in enumerate(flat)}
    adj = [[] for _ in range(len(pts))]
    shp = np.array(skel.shape)
    for i in range(len(pts)):
        p = pts[i]
        for d in _OFFS:
            q = p + np.array(d)
            if np.all(q >= 0) and np.all(q < shp):
                j = lookup.get(int(np.ravel_multi_index(q, skel.shape)))
                if j is not None and j > i:
                    adj[i].append(j)
                    adj[j].append(i)
    deg = np.array([len(a) for a in adj])
    return pts, adj, deg


def _extract_paths(adj, deg):
    nodes = np.where(deg != 2)[0]
    used = set()
    paths = []
    for n in nodes:
        for nb in adj[n]:
            e = (min(n, nb), max(n, nb))
            if e in used:
                continue
            used.add(e)
            path = [int(n), int(nb)]
            prev, cur = int(n), int(nb)
            while deg[cur] == 2:
                nxt = [x for x in adj[cur] if x != prev]
                if not nxt:
                    break
                nxt = nxt[0]
                e2 = (min(cur, nxt), max(cur, nxt))
                if e2 in used:
                    break
                used.add(e2)
                path.append(int(nxt))
                prev, cur = cur, int(nxt)
            paths.append(path)
    return paths


def _neighbor_mean_op(adj, n):
    rows, cols = [], []
    for i, nb in enumerate(adj):
        for j in nb:
            rows.append(i)
            cols.append(j)
    A = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    d = np.asarray(A.sum(1)).ravel()
    d[d == 0] = 1.0
    return sparse.diags(1.0 / d) @ A


def _graph_smooth(X, M, iters, keep=0.5):
    X = np.array(X, dtype=float)
    for _ in range(iters):
        X = keep * X + (1.0 - keep) * (M @ X)
    return X


def _resample(path, pts, sp, step):
    P = pts[path].astype(float)
    if len(P) < 2:
        return P
    if len(P) >= 3:
        Q = P.copy()
        Q[1:-1] = 0.25 * P[:-2] + 0.5 * P[1:-1] + 0.25 * P[2:]
        P = Q
    seg = np.linalg.norm(np.diff(P, axis=0) * sp, axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] < 1e-6:
        return P
    n = max(2, int(np.ceil(s[-1] / step)) + 1)
    ns = np.linspace(0, s[-1], n)
    return np.stack([np.interp(ns, s, P[:, j]) for j in range(3)], axis=1)


def _rechain(paths, flags, n):
    adj2 = [[] for _ in range(n)]
    for p, ok in zip(paths, flags):
        if not ok:
            continue
        for a, b in zip(p[:-1], p[1:]):
            adj2[a].append(b)
            adj2[b].append(a)
    deg2 = np.array([len(x) for x in adj2])
    return _extract_paths(adj2, deg2)


def _repair_connectivity(paths, flags, radius, n):
    """保证剪枝后每个连通域仍连通。

    骨架图基本是树，删掉一条「中间段」（两端都是分叉点）会把血管切断——
    这类断口在外行看来就是「血管凭空断开」。这里做一次并查集修复：
    先按保留的边合并，再把被删的段按半径从粗到细依次尝试接回，
    只有能合并两个不同连通域的段才恢复（末端枝叶仍然照删）。
    """
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra == rb:
            return False
        parent[rb] = ra
        return True

    for p, ok in zip(paths, flags):
        if not ok:
            continue
        for a, b in zip(p[:-1], p[1:]):
            union(a, b)

    dropped = [i for i, ok in enumerate(flags) if not ok]
    if not dropped:
        return flags, 0
    # 粗的先接：粗段通常是主干，恢复它对形态影响最小
    dropped.sort(key=lambda i: -0.5 * (float(radius[paths[i][0]]) +
                                      float(radius[paths[i][-1]])))
    flags = list(flags)
    n_fix = 0
    for i in dropped:
        p = paths[i]
        if len(p) < 2 or find(p[0]) == find(p[-1]):
            continue
        for a, b in zip(p[:-1], p[1:]):
            union(a, b)
        flags[i] = True
        n_fix += 1
    return flags, n_fix



def _collect_balls(paths, pts, radius, sp, step):
    allP, allR = [], []
    for path in paths:
        r_s = float(radius[path[0]])
        r_e = float(radius[path[-1]])
        P = _resample(path, pts, sp, step)
        if len(P) < 2:
            continue
        allP.append(P)
        allR.append(np.linspace(r_s, r_e, len(P)))
    if not allP:
        return np.zeros((0, 3)), np.zeros((0,))
    return np.vstack(allP), np.concatenate(allR)


def _balls_sdf(P, R, sp, shape, margin=2.0):
    sdf = np.full(shape, 1e6, dtype=np.float32)
    for i in range(len(P)):
        r = float(R[i])
        kk = [int(np.ceil(r / sp[j] + margin)) for j in range(3)]
        c = np.round(P[i]).astype(int)
        lo = np.maximum(c - np.array(kk), 0)
        hi = np.minimum(c + np.array(kk) + 1, np.array(shape))
        if np.any(hi <= lo):
            continue
        gz, gy, gx = np.mgrid[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        d = np.sqrt(((gz - P[i][0]) * sp[0]) ** 2 +
                    ((gy - P[i][1]) * sp[1]) ** 2 +
                    ((gx - P[i][2]) * sp[2]) ** 2) - r
        sl = (slice(lo[0], hi[0]), slice(lo[1], hi[1]), slice(lo[2], hi[2]))
        np.minimum(sdf[sl], d, out=sdf[sl])
    return sdf


# ---------------------------------------------------------------- 主函数
def refine_vessel_mask(mask, spacing, delta=None, frac=None, rmax=None,
                       rmin=None, step=None, log=print):
    """血管细径化：骨架 -> 分支 -> 分支级剪枝 -> 沿线半径 -> 胶囊并集

    参数
    ----
    mask : bool 数组，单根血管（动脉或静脉）的二值掩膜，全图尺寸
    spacing : (3,) 体素间距 mm
    其余见 VESSEL_REFINE_PARAMS

    返回
    ----
    out : bool 数组，与 mask 同形状
    info : dict，含体积、分支数、丢弃数等
    """
    from skimage.morphology import skeletonize

    p = dict(VESSEL_REFINE_PARAMS)
    if delta is not None:
        p['delta'] = delta
    if frac is not None:
        p['frac'] = frac
    if rmax is not None:
        p['rmax'] = rmax
    if rmin is not None:
        p['rmin'] = rmin
    if step is not None:
        p['step'] = step

    sp = np.asarray(spacing, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    out = np.zeros(mask.shape, dtype=bool)
    if not mask.any():
        return out, {'voxels_in': 0, 'voxels_out': 0}

    idx = np.argwhere(mask)
    pad = 12
    lo = np.maximum(idx.min(0) - pad, 0)
    hi = np.minimum(idx.max(0) + pad + 1, mask.shape)
    sub = mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]

    skel = skeletonize(sub)
    pts, adj, deg = _build_graph(skel)
    if len(pts) < 4:
        log('    骨架点过少，跳过细径化')
        return mask.copy(), {'voxels_in': int(mask.sum()), 'voxels_out': int(mask.sum())}
    paths = _extract_paths(adj, deg)

    M = _neighbor_mean_op(adj, len(pts))
    Psm = _graph_smooth(pts.astype(float), M, 25, keep=0.5)
    Psm = np.clip(Psm, 0.0, np.array(sub.shape) - 1.0)

    dt = ndi.distance_transform_edt(sub, sampling=sp)
    dt_max = ndi.maximum_filter(dt, size=3)
    r_raw = ndi.map_coordinates(dt_max, Psm.T, order=1)
    r_floor = p['r_floor']
    if r_floor is None:
        # 半径小于半个最厚体素时，等值面不再稳定（同一根管有的层有体素、有的层没有），
        # 表现为「血管断成虚线」。下限取 0.5*max(spacing)，约等于 1 体素直径；
        # 同时跟随 rmin：既然细于 rmin 的分支整条不要，留下的管子就不该比它细太多。
        r_floor = max(0.5 * float(np.max(sp)), 0.9 * float(p['rmin']))
    r_floor = max(float(r_floor), 0.2)
    r0 = np.maximum(r_raw - p['delta'], r_floor)
    r = _graph_smooth(r0, M, 120, keep=0.5)
    r = np.maximum(r, r_floor)

    # 分连通域独立找根：左右肺静脉各自算「肺门内 1/3」
    rows, cols = [], []
    for i, nb in enumerate(adj):
        for j in nb:
            rows.append(i)
            cols.append(j)
    A = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(pts),) * 2)
    ncomp, comp_id = csgraph.connected_components(A, directed=False)
    comp_of_path = np.array([comp_id[q[0]] for q in paths])

    pw = (Psm + lo[None, :]) * sp[None, :]
    d_all = np.zeros(len(pts))
    d_ref = {}
    for c in range(ncomp):
        sel = np.where(comp_id == c)[0]
        if len(sel) == 0:
            continue
        i_root = int(sel[np.argmax(r0[sel])])
        dc = np.linalg.norm(pw[sel] - pw[i_root][None, :], axis=1)
        d_all[sel] = dc
        d_ref[c] = max(1e-6, float(np.percentile(dc, 98)))

    # 每条分支的「实测半径」：用**未削薄**的半径做判据，这样 rmin/rmax 就是
    # 医生说的真实管径（2mm/3mm），不会被 delta 削薄量带偏。中位数代表整段。
    r_raw_sm = _graph_smooth(np.maximum(r_raw, 0.0), M, 120, keep=0.5)
    r_meas = np.array([float(np.median(r_raw_sm[q])) for q in paths])

    # 分级判据：肺门内 1/frac 只要求 rmin，出肺门以后要求 rmax（台阶，不渐变）。
    # 用台阶而不是线性抬升：实测线性抬升在肺内几乎永远到不了满值（分支中位
    # 距离只有 d_ref 的一半左右），结果 1432 条分支只剪掉 20 条，等于没剪。
    req = np.empty(len(paths))
    for i, (q, c) in enumerate(zip(paths, comp_of_path)):
        t = float(np.median(d_all[q])) / d_ref[c]
        req[i] = p['rmax'] if t > p['frac'] else p['rmin']

    # 从**末梢**往内逐圈收缩：只允许删「自由端（度=1）且实测半径不够」的段，
    # 这样永远不会把血管剪断，也就不需要事后再把中间段接回来
    # （原来用 _repair_connectivity：树里每条边都是桥，被删的中间段会被
    #   全部接回 —— 实测 200 条待删里接回 180 条，剪枝形同失效）。
    alive = [bool(r_meas[i] >= req[i]) for i in range(len(paths))]
    for _ in range(len(paths)):
        degn = {}
        for q, ok in zip(paths, alive):
            if not ok:
                continue
            for nd in (q[0], q[-1]):
                degn[nd] = degn.get(nd, 0) + 1
        changed = False
        for i, q in enumerate(paths):
            if not alive[i] or r_meas[i] >= req[i]:
                continue
            if degn.get(q[0], 0) <= 1 or degn.get(q[-1], 0) <= 1:
                alive[i] = False
                changed = True
        if not changed:
            break

    flags = alive
    n_thin = int(sum(1 for i in range(len(paths)) if not flags[i] and req[i] <= p['rmin']))
    n_far = int(sum(1 for i in range(len(paths)) if not flags[i] and req[i] > p['rmin']))
    n_fix = 0
    if not any(flags):
        log('    所有分支都被判为过细，保留原掩膜')
        return mask.copy(), {'voxels_in': int(mask.sum()), 'voxels_out': int(mask.sum())}

    paths2 = _rechain(paths, flags, len(pts))
    P, Rb = _collect_balls(paths2, Psm, r, sp, p['step'])
    sdf = _balls_sdf(P, Rb, sp, sub.shape)

    cap = sdf < 0
    # 兜底：把重采样后的骨架点本身也标为实心，保证体素层面不会断成一颗颗珠子
    if len(P):
        pc = np.clip(np.round(P).astype(int), 1, np.array(sub.shape) - 2)
        cap[pc[:, 0], pc[:, 1], pc[:, 2]] = True
    lbl, ncc = ndi.label(cap)

    if ncc > 1:
        sizes = ndi.sum(cap, lbl, range(1, ncc + 1))
        keep = [i + 1 for i, s in enumerate(sizes) if s >= sizes.max() * 0.02]
        for i in range(1, ncc + 1):
            if i not in keep:
                sdf[lbl == i] = 1e3

    out[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = sdf < 0
    info = {
        'voxels_in': int(mask.sum()),
        'voxels_out': int(out.sum()),
        'branches_total': len(paths),
        'branches_kept': int(sum(flags)),
        'dropped_thin': int(n_thin),
        'dropped_peripheral': int(n_far),
        'reconnected': int(n_fix),
        'radius_median_mm': round(float(np.median(r)), 3),
        'radius_floor_mm': round(float(r_floor), 3),
        'params': {**{k: p[k] for k in ('delta', 'frac', 'rmax', 'rmin', 'step')},
                   'r_floor': round(float(r_floor), 3)},
    }
    return out, info


# ---------------------------------------------------------------- 上传前自检
def downsample_break_report(mask, factor=2, thresh=0.5):
    """模拟「后端把掩膜降采样 factor 倍再做等值面」后的连通性。

    小程序的网格在后端生成，如果后端对掩膜做了降采样，细管子会被直接抹掉，
    在手机上就表现为血管一段一段断开。这个函数在导出前先算一遍，把风险
    写进日志和 report.json，不用等上传后才发现。

    返回 dict：components_before / components_after / voxels_after_ratio /
              broken(bool)
    """
    m = np.asarray(mask, dtype=bool)
    if not m.any():
        return {'components_before': 0, 'components_after': 0,
                'voxels_after_ratio': 0.0, 'broken': False}
    n_before = int(ndi.label(m)[1])
    if factor <= 1:
        return {'components_before': n_before, 'components_after': n_before,
                'voxels_after_ratio': 1.0, 'broken': False}
    # 用 2x2x2 块的平均覆盖率模拟后端 zoom(order=1) 再取阈值
    z = ndi.zoom(m.astype(np.float32), 1.0 / factor, order=1) > thresh
    if not z.any():
        return {'components_before': n_before, 'components_after': 0,
                'voxels_after_ratio': 0.0, 'broken': True}
    n_after = int(ndi.label(z)[1])
    ratio = float(z.sum()) / (m.sum() / (factor ** 3))
    return {'components_before': n_before, 'components_after': n_after,
            'voxels_after_ratio': round(ratio, 3),
            'broken': bool(n_after > n_before and n_after > 1)}


# ---------------------------------------------------------------- 标签元数据
LABEL_DEF_FULL = [
    # (标签id, key, 中文名, 英文名, RGB(0~255), 不透明度, 处理角色)
    # 配色/角色与主线 v1.3.2 的 STRUCTURE_LABELS 对齐：肺动脉走缺氧血(蓝)、
    # 肺静脉是含氧血(红)；role 决定后端如何生成网格。
    (1, 'lung_arteries', '肺动脉', 'Pulmonary artery', [51, 102, 255], 1.0, 'vessel'),
    (2, 'lung_veins', '肺静脉', 'Pulmonary vein', [217, 43, 43], 1.0, 'vessel'),
    (3, 'lung_airways', '气管', 'Trachea and bronchi', [51, 255, 77], 1.0, 'airway'),
    (4, 'lung_airways_wall', '气道壁', 'Airway wall', [230, 153, 51], 0.85, 'wall'),
    (5, 'lung_nodules', '肺结节', 'Pulmonary nodule', [255, 255, 26], 1.0, 'lesion'),
    (6, 'lung_upper_lobe_left', '左肺上叶', 'Left upper lobe', [243, 168, 182], 0.42, 'lobe'),
    (7, 'lung_lower_lobe_left', '左肺下叶', 'Left lower lobe', [228, 132, 150], 0.42, 'lobe'),
    (8, 'lung_upper_lobe_right', '右肺上叶', 'Right upper lobe', [160, 190, 240], 0.42, 'lobe'),
    (9, 'lung_middle_lobe_right', '右肺中叶', 'Right middle lobe', [138, 172, 232], 0.42, 'lobe'),
    (10, 'lung_lower_lobe_right', '右肺下叶', 'Right lower lobe', [118, 154, 222], 0.42, 'lobe'),
    # 磨玻璃灶：1~10 已被血管/气管/壁/结节/五叶占满，续到 11。
    # role 用 lesion（不走 vessel 的细径剪枝，否则 3mm 的球会被整块剪没）。
    # 配色与肺结节(5)同一条黄色：都属于「病灶」，医生一眼归成一类。
    (11, 'lung_ggo', '磨玻璃灶', 'Ground-glass opacity', [255, 255, 26], 1.0, 'lesion'),
]

# 上传包里的 combined.nii.gz 只装这 5 个结构（4 气道壁排除：表面毛刺多，且会被肺叶盖住）
# 肺叶不放进来：单个标签体一个体素只能有一个值，血管占位会在肺叶上挖出管状隧道，
# 渲成半透明后满屏都是内壁噪点。肺叶改为「实心区域」单独出 nii（见 UPLOAD_LOBE_KEYS）。
UPLOAD_LABEL_IDS = (1, 2, 3, 5, 11)
# 肺叶单独上传的文件名（= 结构 key），源是 seg_lobes/<key>.nii.gz
UPLOAD_LOBE_KEYS = ('lung_upper_lobe_left', 'lung_lower_lobe_left',
                    'lung_upper_lobe_right', 'lung_middle_lobe_right',
                    'lung_lower_lobe_right')
# labels.json 里要写进来的全部结构（含肺叶，供前端取名称/配色/role）
UPLOAD_META_IDS = UPLOAD_LABEL_IDS + (6, 7, 8, 9, 10)


def make_label_meta(combined, affine, variant, name='Lung3D 分割结果',
                    case='', label_ids=None, include_absent=True, roles=None):
    """生成标签元数据 dict（含结构名称、颜色、体积、处理角色）

    输出同时满足两套读取方：
      * structures[]  —— 新版后端 lung3d_api.py 的标注配置格式
        （schema = lung3d.labels/1，按 label / key / name / color / role 解析，
          key 要与后端拆标签时生成的键一致，否则名字会退化成「结构 N」）
      * labels[]      —— 桌面旧版脚本、labels.csv 等仍在用的同内容副本

    roles: {标签id: 'vessel'|'wall'|''}，role=vessel 时后端会按管径再剪一次细支，
    已经做过骨架细径化的掩膜不要再标 vessel，否则细端会被二次剪断。
    """
    ids = label_ids or tuple(range(1, 12))
    roles = roles or {}
    sp = np.linalg.norm(np.asarray(affine)[:3, :3], axis=0)
    vv = float(np.prod(sp) / 1000.0)
    labels = []
    for lid, key, cn, en, col, al, role in LABEL_DEF_FULL:
        included = lid in ids
        if not included and not include_absent:
            continue
        n = int((combined == lid).sum())
        labels.append({
            'id': lid, 'label': lid, 'key': key,
            'name': cn, 'name_cn': cn, 'name_en': en,
            'color': [round(float(c) / 255.0, 4) for c in col],
            'color255': list(col), 'alpha': al,
            'role': roles.get(lid, role),
            'included': bool(included),
            'present': bool(n > 0),
            'voxels': n, 'volume_cm3': round(n * vv, 2),
        })
    return {
        'schema': 'lung3d.labels/1',
        'name': name,
        'case': case,
        'variant': variant,
        'variant_cn': {'original': '原始血管',
                       'refined': '骨架重建血管'}.get(variant, variant),
        'included_ids': sorted(int(x) for x in ids),
        'space': {
            'shape': [int(x) for x in combined.shape],
            'spacing_mm': [round(float(x), 4) for x in sp],
            'affine': [[round(float(x), 6) for x in row] for row in np.asarray(affine)],
            'orientation': 'RAS',
        },
        'structures': labels,   # 新版后端读取这一项
        'labels': labels,       # 旧脚本兼容，内容相同
    }


def save_labeled_nifti(data, affine, path, meta):
    """保存 NIfTI 并把标签元数据（含中文结构名）写进扩展字段"""
    import nibabel as nib

    img = nib.Nifti1Image(np.asarray(data, dtype=np.uint8), np.asarray(affine))
    img.set_data_dtype(np.uint8)
    try:
        # 扩展码 4 = Comment，与主线 v1.3.2 的 save_combined_nifti 一致
        ext = nib.nifti1.Nifti1Extension(
            4, json.dumps(meta, ensure_ascii=False).encode('utf-8'))
        img.header.extensions.append(ext)
    except Exception:
        pass
    brief = ' '.join(f"{x['id']}={x['key']}" for x in meta.get('labels', [])
                     if x.get('included', True))
    img.header['descrip'] = ('Lung3D|' + brief).encode()[:79]
    nib.save(img, str(path))
    return path

