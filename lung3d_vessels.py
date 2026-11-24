#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Lung3D 血管骨架重建子模块

把「先建骨架 -> 再沿骨架算直径 -> 分支级剪枝 -> 胶囊并集」这套细径化算法
封装成 refine_vessel_mask()，供 lung3d_reconstruct.process_case 调用。

另外提供标签元数据（含结构名称）写入 NIfTI 扩展的函数，方便小程序端读取。

不依赖 vtk，只用 numpy / scipy / skimage。
"""
import json
from collections import deque

import numpy as np
from scipy import ndimage as ndi, sparse
from scipy.sparse import csgraph

# 默认参数。delta: 统一削薄量(mm)；frac: 内 1/frac 全保留；
# rmax: 外周要求的最小半径(mm)；rmin: 分支平均半径低于此值整条省略；
# r_floor: 半径下限(mm)，None 时自动取 max(0.5*最厚体素, 0.9*rmin)；
# step: 沿骨架放置球体的间隔(mm)，必须小于 2*r_floor 才能保证相邻球体相交
# origin: 「内/外」的判据原点，'midline'=人体垂直中心线（默认）｜'hilum'=各连通域主干根点
#
# rmin / rmax 是按「横向内外」分级的两个半径阈值（单位 mm 半径，直径 = 2 倍）：
#   * 内 1/frac（默认 1/3，靠近纵隔）：只要求 r >= rmin，低于它的分支整条省略；
#   * 外 2/3（靠近胸膜）：要求 r >= rmax。
# 现状等价于「近端保留约 2mm 直径、外周只留 3mm 以上」，与医生阅片习惯一致：
# 肺门附近要看到段级分支，外周细支太多反而糊成一片。
#
# 为什么默认用 midline 而不是 hilum（2026-10-25 用户反馈后改）：
#   原来的 t = 距肺门主干根点的三维距离 / 该连通域最远点距离。肺门在肺中段，
#   肺尖到肺门和肺底到肺门的路程都不短，结果**双侧肺上部的分支一出门槛就被判成
#   「外周」**，被砍得比下叶狠。改成以人体垂直中心线为原点取横向距离后，
#   「内」= 靠近纵隔、「外」= 靠近胸膜，与上下位置无关，肺尖靠内侧的分支自然保留。
#
# r_floor 自动取 max(0.5*最厚体素, 0.9*rmin) ≈ 0.9mm，保证不低于半个体素，
# 否则等值面在层间时有时无，表现为「血管断成虚线」。
# rtaper 是「远端额外收细」的比例：0.12 表示到最远端再收 12%。半径先做沿程
# 单调化（去掉分叉鼓包），再乘这条线性权重，所以只是把渐细做得更明显，
# 不会破坏单调性。只用于前端扫掠的显示半径，重建掩膜用不带 taper 的那份。
VESSEL_REFINE_PARAMS = dict(delta=0.30, frac=0.33, rmax=1.0, rmin=1.0,
                            step=0.6, r_floor=None, origin='midline', cut='node',
                            rtaper=0.12)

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


def _prune_short_spurs(paths, pts, spacing, min_len_mm=1.5, max_round=4):
    """剪掉骨架末端的短毛刺（只删「一端自由 + 够短」的段）。

    气管这类结构走 mask_centerlines，没有血管那套半径剪枝；骨架化在管壁
    粗糙处会冒出 2~3 点的毛刺，到了前端就是一根根悬空的小短棒（体检里
    气管 33 个连通分量几乎全是它，间隙 0.12~1mm，本质是体素分辨率极限）。

    判据只有一条：长度 < min_len_mm，且至少一端在剩余分支里度数为 1。
    两端都是分叉口的短段一律不动 —— 那种段是两棵子树之间唯一的通路，删了
    整棵树就断成两半。**不要**按点数判：payload 里的折线是 Douglas-Peucker
    简化过的，一段 5mm 的直管只剩 2 个点，按点数删会把主干切碎
    （实测按点数删，20 例动脉分量从 24 涨到 70）。

    返回保留下来的分支列表（点索引不变，centerline_payload 会自行跳过废点）。
    """
    sp = np.asarray(spacing, dtype=float)
    P = np.asarray(pts, dtype=float) * sp[None, :]
    keep = [True] * len(paths)
    for _ in range(max(1, int(max_round))):
        deg = {}
        for i, q in enumerate(paths):
            if not keep[i] or len(q) < 2:
                continue
            for nd in (int(q[0]), int(q[-1])):
                deg[nd] = deg.get(nd, 0) + 1
        changed = False
        for i, q in enumerate(paths):
            if not keep[i] or len(q) < 2:
                continue
            seg = P[q]
            L = float(np.linalg.norm(np.diff(seg, axis=0), axis=1).sum())
            if L >= min_len_mm:
                continue
            free = (deg.get(int(q[0]), 0) == 1) or (deg.get(int(q[-1]), 0) == 1)
            if not free:
                continue
            keep[i] = False
            changed = True
        if not changed:
            break
    return [q for i, q in enumerate(paths) if keep[i]]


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


# ---------------------------------------------------------------------------
# 半径沿程单调渐细
#
# 实测过两条弯路，记在这里免得重走：
#
#   1) 加大扩散平滑（120→800 次，keep 0.5→0.3）：主干的鼓包确实平了，但扩散会把
#      每个节点拉向**全树均值**——主干被削细（静脉根部 25.0→19.3 mm，-23%），
#      末端反而变粗（中位 1.26→1.43 mm）。方向正好反了。
#   2) 单纯「每条分支内部」平滑：节点处两条分支用同一个骨架点半径，但各自的
#      样条在节点附近被邻点带走，节点处仍会出现台阶。
#
# 正确做法是在**整棵骨架树**上做「沿程不增」的约束回归（PAVA 的松弛近似）：
# 血管、气管在解剖上必然是越分越细，任何「下游比上游粗」都是测量噪声（分叉处
# 两管并入，距离变换必然读大）。把半径压成单调后，鼓包自动消失，根部一点不动，
# 末端变细，符合阅片预期。
# ---------------------------------------------------------------------------

def _tree_parent(adj, r, n):
    """每个连通域以最粗节点为根做 BFS，返回 (parent, 到根距离 mm)。

    parent=-1 表示根或孤立点。距离用索引步长的欧氏近似即可（只用于按位置分档）。
    """
    parent = np.full(n, -1, dtype=np.int64)
    dist = np.zeros(n, dtype=float)
    seen = np.zeros(n, dtype=bool)
    roots = []
    for s in range(n):
        if seen[s] or not adj[s]:
            continue
        # 收集连通域
        stack = [s]
        seen[s] = True
        comp = []
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in adj[u]:
                if not seen[v]:
                    seen[v] = True
                    stack.append(v)
        roots.append(int(max(comp, key=lambda u: r[u])))
    # 从根出发 BFS（边权先按 1，后面再用坐标换真实距离由调用方处理）
    order = np.zeros(n, dtype=bool)
    for root in roots:
        queue = deque([root])
        order[root] = True
        while queue:
            u = queue.popleft()
            for v in adj[u]:
                if order[v]:
                    continue
                order[v] = True
                parent[v] = u
                dist[v] = dist[u] + 1.0
                queue.append(v)
    return parent, dist, roots


def _radius_monotone(val, parent, iters=2000):
    """把半径压成「沿程不增」：反复对违反约束的父子对做配对平均。

    这就是树上的 PAVA（pool adjacent violators）。配对平均是它的松弛版本，
    收敛后违反量接近 0，得到的分段常值序列再交给 _graph_smooth 抹平。
    """
    v = np.array(val, dtype=float)
    has = parent >= 0
    if not has.any():
        return v
    cidx = np.where(has)[0]
    for _ in range(iters):
        p = parent[cidx]
        bad = v[p] < v[cidx] - 1e-9
        if not bad.any():
            break
        p2, c2 = p[bad], cidx[bad]
        tgt = 0.5 * (v[p2] + v[c2])
        np.maximum.at(v, p2, tgt)
        v[c2] = np.minimum(v[c2], tgt)
    return v


def _radius_profile(r, paths, pts_mm, sp, taper=0.12, mono_iters=2000,
                    smooth_iters=200, floor=0.5, log=None,
                    trunk_mm=None, trunk_ref=None, trunk_feather=0.20):
    """由实测半径得到「沿程单调渐细」的显示半径。

    r         实测半径（已削薄、已平滑）
    paths     保留的分支（节点索引序列），用它们建树
    pts_mm    节点毫米坐标（算真实到根距离）
    taper     远端额外收细比例，1.0 表示不额外收
    trunk_mm  主干保护阈值(mm)。>= 该半径的点视为「主干」，不参与任何渐细
              （气管主干是等粗的软骨环，解剖上不该像血管那样越远越细）。
              None = 不启用（血管保持原行为）。
    trunk_ref 主干点要恢复到的半径，通常是未做平滑的实测值。None 表示用 r。
    返回 (r_mask, r_disp, meta)
      r_mask  用于重建掩膜：单调化+抹平，不加额外收细（体积不被低估）
      r_disp  用于前端扫掠：r_mask × 远端权重
    """
    n = len(r)
    adj = [[] for _ in range(n)]
    for q in paths:
        for a, b in zip(q[:-1], q[1:]):
            adj[int(a)].append(int(b))
            adj[int(b)].append(int(a))
    parent, hop, roots = _tree_parent(adj, r, n)

    # 真实到根距离（mm），只用于决定远端权重
    dist = np.zeros(n, dtype=float)
    pts = np.asarray(pts_mm, dtype=float)
    for root in roots:
        queue = deque([root])
        seen = np.zeros(n, dtype=bool)
        seen[root] = True
        while queue:
            u = queue.popleft()
            for v in adj[u]:
                if seen[v]:
                    continue
                seen[v] = True
                dist[v] = dist[u] + float(np.linalg.norm(pts[v] - pts[u]))
                queue.append(v)

    val = _radius_monotone(r, parent, iters=mono_iters)
    M = _neighbor_mean_op(adj, n)
    val = _graph_smooth(val, M, smooth_iters, keep=0.5)

    dmax = max(1e-6, float(dist.max()))
    t = np.clip(dist / dmax, 0.0, 1.0)
    w = 1.0 - float(taper) * t
    r_mask = np.maximum(val, floor)
    r_disp = np.maximum(r_mask * w, 0.8 * floor)

    # 主干保护：单调化和两轮平滑都会把最粗处磨掉几个百分点（气管实测 8.26 →
    # 7.99mm）。主干不是"渐细"的对象，这里把它拉回实测值，阈值附近用 feather
    # 线性过渡，避免在 5mm 处出现一圈半径台阶。血管不传 trunk_mm。
    n_prot = 0
    if trunk_mm:
        t0 = float(trunk_mm)
        ref = r if trunk_ref is None else np.asarray(trunk_ref, dtype=float)
        band = max(1e-6, t0 * float(trunk_feather))
        protect = np.clip((ref - (t0 - band)) / band, 0.0, 1.0)
        r_mask = r_mask + protect * np.maximum(0.0, ref - r_mask)
        r_disp = r_disp + protect * np.maximum(0.0, ref - r_disp)
        n_prot = int(np.sum(protect > 0))

    has = parent >= 0
    viol = float(np.sum(np.maximum(0.0, val[np.where(has)[0]] - val[parent[has]]))) if has.any() else 0.0
    meta = {
        'taper': float(taper),
        'monotone_violation_mm': round(viol, 2),
        'r_root_mm': round(float(r_mask.max()), 2),
        'r_disp_median_mm': round(float(np.median(r_disp)), 2),
        'trunk_mm': (float(trunk_mm) if trunk_mm else None),
        'trunk_points_protected': n_prot,
    }
    if log:
        log('    半径单调渐细：根 %.1fmm，末端收细 %.0f%%，单调残差 %.2fmm'
            % (meta['r_root_mm'], 100 * taper, viol))
        if trunk_mm:
            log('    主干保护：>= %.1fmm 不收缩，%d 个点拉回实测值'
                % (float(trunk_mm), n_prot))
    return r_mask, r_disp, meta


# ---------------------------------------------------------------------------
# 主干开口端（气管起始端）修正
#
# 气管在颈部被掩膜截断（扫描上界 / 分割上界），截断面附近的骨架点不再是管腔
# 中心：它们贴着截断面的内壁绕行，于是 DT 读到的不是"管腔半径"而是"到端面的
# 距离"。实测 752 层病例（0.73×0.73×1.0）：
#     z=278  8.26mm（根点，中段主干）
#     z=300  7.43   z=318  5.29（掩膜该层等效半径其实还有 7.2）
#     z=335  5.63   z=341  1.98   z=344  0.73
# 即最后 45mm 被削成一支铅笔尖。**主干阈值 5mm 的保护在这里无从生效**——读数
# 本身就只有 1~6mm，所以「>5mm 不收缩」这条规则永远盖不到起始端。
#
# 气管主干解剖上是等粗的软骨环，且这一端是被截断的、真实管径不会变小。
# 所以按主干轴向把它拉直成等粗圆柱：
#   1. 根点（最粗点，必在主干上）所在分支向两端各看一遍；
#   2. 取「沿程半径掉下去、末端远细于主干」的那一侧 = 开口端；
#   3. 开口端第一个掉到 rel*R0 以下的点之前算可靠主干，用它拟合轴向；
#   4. 可靠主干以外的点（含贴在内壁上的小毛刺分支）投影到轴向、半径拉回 R0。
# 只挪位置与半径，分支数不变；距离不变（沿轴向投影，不改管长）。
# ---------------------------------------------------------------------------
TRUNK_OPEN_PARAMS = dict(
    rel=0.85,          # 半径 >= rel*R0 视为可靠主干
    tip_rel=0.65,      # 开口端末点半径 < tip_rel*R0 才认为是被截断的主干口
    max_len_mm=110.0,  # 开口端到根点的距离上限（再长就不是"主干口"）
    axis_mm=15.0,      # 用根部最近这段拟合主干方向
    max_pts=400,       # 开口端区域点数上限（超了说明不是主干口）
)


def _repair_open_trunk(paths, pts, r_raw, params=None, log=None):
    """把被掩膜截断的主干开口端拉直成等粗圆柱。

    返回 (pts, r_raw, info)。没识别到开口端时原样返回、info 为 None。
    """
    p = dict(TRUNK_OPEN_PARAMS)
    p.update(params or {})
    pts = np.asarray(pts, dtype=float)
    r = np.asarray(r_raw, dtype=float).copy()
    if r.size < 8 or not len(paths):
        return pts, r, None

    adj = [[] for _ in range(len(r))]
    for q in paths:
        for a, b in zip(q[:-1], q[1:]):
            adj[int(a)].append(int(b))
            adj[int(b)].append(int(a))

    root = int(np.argmax(r))
    R0 = float(r[root])
    q = next((np.asarray(x, dtype=int) for x in paths if root in x), None)
    if q is None or len(q) < 6:
        return pts, r, None
    i0 = int(np.where(q == root)[0][0])

    pick = None
    for run in (q[i0::-1], q[i0:]):            # 两个方向，都以根点为起点
        if len(run) < 5:
            continue
        seg = np.linalg.norm(np.diff(pts[run], axis=0), axis=1)
        if float(seg.sum()) > p['max_len_mm']:
            continue                            # 太长：是往下的支气管树
        if float(r[run[-1]]) > p['tip_rel'] * R0:
            continue                            # 末端仍和主干同粗：不是截断口
        low = np.where(r[run] < p['rel'] * R0)[0]
        if len(low) == 0 or int(low[0]) < 2:
            continue
        jk = int(low[0]) - 1                     # 可靠主干的最后一环
        if float(seg[:jk].sum()) < 8.0:
            continue                            # 可靠段太短，不敢当主干
        pick = (run, jk)
        break
    if pick is None:
        return pts, r, None
    run, jk = pick

    # 主干方向：可靠段末端 axis_mm 内的点做 PCA（单点差分太容易被骨架抖动带偏）
    seg = np.linalg.norm(np.diff(pts[run[:jk + 1]], axis=0), axis=1)
    back = np.concatenate(([0.0], np.cumsum(seg)))
    sel = run[:jk + 1][back >= back[-1] - float(p['axis_mm'])]
    if len(sel) < 3:
        return pts, r, None
    P = pts[sel]
    d = np.linalg.svd(P - P.mean(0), full_matrices=False)[2][0]
    pk = pts[run[jk]]
    if float((pts[run[jk + 1]] - pk) @ d) < 0:   # 方向指向开口端
        d = -d

    # 开口端区域：可靠主干以外的点 + 贴着内壁的细毛刺分支
    region, seen = [], set()
    for v in run[jk + 1:]:
        region.append(int(v))
        seen.add(int(v))
    stack = list(region)
    while stack:
        u = stack.pop()
        for v in adj[u]:
            if v in seen or r[v] >= p['rel'] * R0:
                continue
            seen.add(v)
            region.append(int(v))
            stack.append(v)
    region = np.asarray(region, dtype=int)
    if len(region) > int(p['max_pts']):
        return pts, r, None

    s = np.maximum(0.0, (pts[region] - pk[None, :]) @ d)   # 沿轴向的高度
    pts[region] = pk[None, :] + s[:, None] * d[None, :]
    r[region] = R0

    info = dict(r_trunk_mm=round(R0, 2), n_pts=int(len(region)),
                extend_mm=round(float(s.max()), 1),
                reliable_mm=round(float(back[-1]), 1))
    if log:
        log('    主干开口端：%d 点拉直（半径 %.2fmm，外推 %.1fmm，'
            '可靠主干 %.1fmm）'
            % (info['n_pts'], info['r_trunk_mm'], info['extend_mm'],
               info['reliable_mm']))
    return pts, r, info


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


def _keep_main_tree_paths(paths, r_node, n_pts, min_node_ratio=0.12,
                          min_nodes=12, log=None):
    """剪枝后只保留与主干连通的子树，剔除中段被切断后悬空的碎块。

    为什么需要：`cut='node'` 是按局部读数逐点判生死的，一段血管在分叉附近
    读数偏低就会被判死；即使加了「两端存活则整段保留」的约束，仍可能整段
    外侧子树与主干脱开。脱开的部分照样进 centerlines/implicit，前端就是
    一块悬在空中的血管。

    判据只按「分量大小」：节点数 >= max(min_nodes, min_node_ratio * 最大分量)
    的一律保留 —— **不设"最多保留 N 棵"的上限**，因为肺静脉有 4 个开口、
    左右肺动脉也可能各自独立成树，硬性只留 2 棵会把两条肺静脉整条删掉。

    返回 (保留的分支, 统计)。统计进日志/报告，便于核对丢了什么。
    """
    if not paths:
        return paths, {}
    parent = list(range(n_pts))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for q in paths:
        for a, b in zip(q[:-1], q[1:]):
            ra, rb = find(int(a)), find(int(b))
            if ra != rb:
                parent[rb] = ra

    comp = {}
    for q in paths:
        comp.setdefault(find(int(q[0])), []).append(q)
    if len(comp) <= 1:
        return paths, {'components': 1, 'kept': 1, 'dropped': 0}

    stats = []
    for root, qs in comp.items():
        nodes = set()
        for q in qs:
            nodes.update(int(v) for v in q)
        rmax = float(np.max(r_node[list(nodes)])) if nodes else 0.0
        stats.append((root, len(nodes), rmax, qs))

    max_cnt = max(t[1] for t in stats)
    thresh = max(int(min_nodes), int(max_cnt * float(min_node_ratio)))
    keep = [t for t in stats if t[1] >= thresh]
    drop = [t for t in stats if t[1] < thresh]
    kept = [q for t in keep for q in t[3]]
    info = dict(components=len(stats), kept=len(keep), dropped=len(drop),
                dropped_nodes=int(sum(t[1] for t in drop)),
                dropped_max_r=round(max([t[2] for t in drop] or [0.0]), 3))
    if log:
        log('    主干连通过滤：%d 个连通域 → 保留 %d 个（节点门槛 %d），'
            '丢弃 %d 个悬空块（共 %d 节点，最粗 %.2fmm）'
            % (len(stats), len(keep), thresh, len(drop),
               info['dropped_nodes'], info['dropped_max_r']))
    return kept, info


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


def _dp_simplify(points, tol):
    """Douglas-Peucker 折线简化，返回保留点的下标。端点必留。"""
    n = len(points)
    if n <= 2:
        return np.arange(n)
    keep = np.zeros(n, dtype=bool)
    keep[0] = keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        i, j = stack.pop()
        if j - i < 2:
            continue
        a, b = points[i], points[j]
        ab = b - a
        L2 = float(ab @ ab)
        seg = points[i + 1:j]
        if L2 < 1e-12:
            d = np.linalg.norm(seg - a, axis=1)
        else:
            t = np.clip(((seg - a) @ ab) / L2, 0.0, 1.0)
            d = np.linalg.norm(seg - (a + t[:, None] * ab), axis=1)
        k = int(np.argmax(d))
        if d[k] > tol:
            m = i + 1 + k
            keep[m] = True
            stack.append((i, m))
            stack.append((m, j))
    return np.where(keep)[0]


def to_world(pts_mm, affine):
    """「索引×spacing」的 mm 坐标 -> 与 GLB 一致的 RAS 世界坐标。

    后端 mask_to_trimesh 导出 GLB 时用的是 `verts @ affine[:3,:3].T + affine[:3,3]`
    （verts 是索引），中心线如果只做索引×spacing，会缺这一层：x/y 镜像、原点偏移，
    扫出来的管子和肺叶对不上。

    **注意**：传进来的 pts_mm 已经是毫米（索引乘过 spacing），所以这里只能用
    affine 的**纯旋转部分** R = A / spacing。直接用 A 会再乘一次 spacing——
    实测那样会让血管整体缩到 0.713 倍并向一侧平移，看着像"只有半边肺有血管"。
    """
    a = np.asarray(affine, dtype=np.float64)
    if a.shape != (4, 4):
        return np.asarray(pts_mm, dtype=np.float64)
    sp = np.linalg.norm(a[:3, :3], axis=0)
    R = a[:3, :3] / np.where(sp > 1e-9, sp, 1.0)[None, :]
    return np.asarray(pts_mm, dtype=np.float64) @ R.T + a[:3, 3]


def centerline_payload(paths, pts_mm, radius_mm, tol=0.05):
    """把骨架折线打包成前端可扫掠的紧凑数组。

    返回 dict(pos[N,3] float32 mm, rad[N] float32 mm, offs[B+1] int32)，
    每个分支 = pos[offs[i]:offs[i+1]] 一条折线，rad 为对应半径。

    tol 是 Douglas-Peucker 简化容差(mm)。别调大：段长一旦接近管半径，
    扫掠出来就是一节节"短棒 + 折角"，视觉上像一串香肠；0.05mm 时点数是
    0.15mm 的约 2 倍（约 350~400 KB），弯曲才够顺。这个量相比几 MB 的
    三角网格仍然可以忽略。
    """
    parts_p, parts_r, offs = [], [], [0]
    for q in paths:
        if len(q) < 2:
            continue
        P = np.asarray(pts_mm)[q]
        idx = _dp_simplify(P, tol)
        if len(idx) < 2:
            idx = np.array([0, len(q) - 1])
        parts_p.append(P[idx])
        parts_r.append(np.asarray(radius_mm, dtype=float)[q][idx])
        offs.append(offs[-1] + len(idx))
    if not parts_p:
        return None
    return dict(pos=np.vstack(parts_p).astype(np.float32),
                rad=np.concatenate(parts_r).astype(np.float32),
                offs=np.asarray(offs, dtype=np.int32))


def mask_centerlines(mask, spacing, tol=0.05, smooth=25, affine=None, taper=0.10,
                     prune_spur_mm=1.5, trunk_mm=5.0, log=None,
                     repair_open=True, repair_params=None):
    """非血管结构（气管）直接骨架化出中心线，不做剪枝、不削薄。

    气管不需要「细径化」那套分级剪枝，但同样适合用中心线+扫掠来画，
    这样支气管树也不用传三角网格。
    prune_spur_mm : 末端毛刺长度上限(mm)，小于它的自由端短枝直接剪掉；
                    0 表示不剪。气管实测 33 个连通分量几乎全是 2 点毛刺。
    trunk_mm      : 主干保护阈值(mm)。半径 >= 该值的点（主气管/主支气管近端）
                    不参与渐细，保持实测粗细；0/None 表示不保护。
                    气管主干是等粗的软骨环，单调化 + 两轮平滑会把它从 8.26
                    磨到 7.99mm，视觉上"上段变细"，所以这里拉回实测值。
    repair_open   : 是否修正「被掩膜截断的主干开口端」（气管起始端）。
                    截断面附近骨架贴内壁走、DT 只剩 1~6mm，trunk_mm 保护
                    盖不到，前端就是一支铅笔尖；这里按主干轴向拉直成等粗圆柱。
    affine 给了就输出 RAS 世界坐标（与 GLB 同一坐标系），否则输出索引×spacing。
    """
    from skimage.morphology import skeletonize

    m = np.asarray(mask) > 0
    if not m.any():
        return None
    sp = np.asarray(spacing, dtype=float)
    pad = 2
    idx = np.argwhere(m)
    lo = np.maximum(idx.min(0) - pad, 0)
    hi = np.minimum(idx.max(0) + pad + 1, np.array(m.shape))
    sub = m[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]

    # 1) 26 邻域闭运算：弥合薄壁支气管在 1mm 层厚下丢掉的 1~2 体素缺口。
    #    只在气管掩膜内部做，不会跨结构粘连。
    st26 = np.ones((3, 3, 3), dtype=bool)
    sub = ndi.binary_closing(sub, structure=st26, iterations=1)

    # 2) 解剖上气管是一棵连通的树：只保留最大连通域，清掉游离末梢小段。
    #    否则每段碎支气管都会各自找根建树，前端就是一堆悬空的小绿棒。
    lbl, ncc = ndi.label(sub, structure=st26)
    if ncc > 1:
        cnts = np.bincount(lbl.ravel())[1:]
        sub = lbl == (int(np.argmax(cnts)) + 1)

    skel = skeletonize(sub)
    pts, adj, deg = _build_graph(skel)
    if len(pts) < 4:
        return None
    paths = _extract_paths(adj, deg)
    # 3) 树内短毛刺（2~3 点）剪掉：闭运算之后仍会有，留着就是一根根小短棒
    paths = _prune_short_spurs(paths, pts, sp, min_len_mm=prune_spur_mm)
    M = _neighbor_mean_op(adj, len(pts))
    Psm = _graph_smooth(pts.astype(float), M, smooth, keep=0.5)
    Psm = np.clip(Psm, 0.0, np.array(sub.shape) - 1.0)
    dt = ndi.distance_transform_edt(sub, sampling=sp)
    dt_max = ndi.maximum_filter(dt, size=3)
    r_raw = ndi.map_coordinates(dt_max, Psm.T, order=1)
    # 气管在颈部被掩膜截断，开口端骨架贴着截断面内壁走、DT 只剩 1~6mm，
    # 主干阈值保护盖不到它。这里按主干轴向把开口端拉直成等粗圆柱。
    if repair_open:
        _Psm2, r_raw, _tinfo = _repair_open_trunk(
            paths, Psm, r_raw, repair_params, log=log)
        if _tinfo is not None:
            Psm = np.clip(_Psm2, 0.0, np.array(sub.shape) - 1.0)
    # 下限抬到 0.55*最厚体素（且不低于 0.55mm）：隐式场网格 0.7mm 时，半径
    # 0.36mm 的细支会整段落在采样格外被切碎成"虚线"。
    _r_floor = max(0.55 * float(np.max(sp)), 0.55)
    r = np.maximum(_graph_smooth(r_raw, M, 60, keep=0.5), _r_floor)
    pts_mm = (Psm + lo[None, :]) * sp[None, :]
    # 气管同样越分越细：单调化去掉隆突附近的鼓包，远端再收 taper。
    # 根点会自动取到「最粗的节点」，也就是主气管，所以单调方向天然正确。
    # 但主干（>= trunk_mm）例外：拉回未平滑的实测半径，不做任何渐细。
    _floor = _r_floor
    _rm, r_disp, _meta = _radius_profile(r, paths, pts_mm, sp, taper=taper,
                                         floor=_floor, log=log,
                                         trunk_mm=trunk_mm, trunk_ref=r_raw)
    if affine is not None:
        pts_mm = to_world(pts_mm, affine)
    return centerline_payload(paths, pts_mm, r_disp, tol=tol)


CENTERLINE_MAGIC = b'L3DCL01\n'


def write_centerlines_bin(payloads, path):
    """把 {key: payload} 写成前端可解析的紧凑二进制（小端）。

    布局：
      8B   magic b'L3DCL01\\n'
      u32  结构数 N
      每结构：
        u8   key 长度 K; K 字节 utf8 key
        u32  点数 npts; u32 分支数 nbranch
        f32  pos[3*npts]（mm，与 GLB 同一坐标系）
        f32  rad[npts]（mm）
        u32  offs[nbranch+1]
    """
    import struct

    items = []
    for key, d in (payloads or {}).items():
        if not d:
            continue
        pos_a = d.get('pos')
        if pos_a is None or len(pos_a) == 0:
            continue
        pos = np.ascontiguousarray(pos_a, dtype='<f4')
        rad = np.ascontiguousarray(d['rad'], dtype='<f4')
        offs = np.ascontiguousarray(d['offs'], dtype='<u4')
        if len(pos) != len(rad) or len(offs) < 2:
            continue
        items.append((str(key).encode('utf-8'), pos, rad, offs))
    if not items:
        return 0
    with open(path, 'wb') as f:
        f.write(CENTERLINE_MAGIC)
        f.write(struct.pack('<I', len(items)))
        for kb, pos, rad, offs in items:
            f.write(struct.pack('<B', len(kb)))
            f.write(kb)
            f.write(struct.pack('<II', len(pos), len(offs) - 1))
            f.write(pos.tobytes(order='C'))
            f.write(rad.tobytes(order='C'))
            f.write(offs.tobytes(order='C'))
    return len(items)


def read_centerlines_bin(path):
    """读回 write_centerlines_bin 写的文件（服务端校验/桌面自检用）。"""
    import struct

    buf = open(path, 'rb').read()
    if not buf.startswith(CENTERLINE_MAGIC):
        raise ValueError('不是中心线文件')
    o = len(CENTERLINE_MAGIC)
    (n,) = struct.unpack_from('<I', buf, o)
    o += 4
    out = {}
    for _ in range(n):
        (kl,) = struct.unpack_from('<B', buf, o)
        o += 1
        key = buf[o:o + kl].decode('utf-8')
        o += kl
        npts, nb = struct.unpack_from('<II', buf, o)
        o += 8
        pos = np.frombuffer(buf, dtype='<f4', count=npts * 3, offset=o).reshape(-1, 3).copy()
        o += npts * 12
        rad = np.frombuffer(buf, dtype='<f4', count=npts, offset=o).copy()
        o += npts * 4
        offs = np.frombuffer(buf, dtype='<u4', count=nb + 1, offset=o).copy()
        o += (nb + 1) * 4
        out[key] = dict(pos=pos, rad=rad, offs=offs)
    return out


# ------------------------------------------------------------ 隐式曲面网格
# 中心线扫掠（web/tube.js）的瓶颈是「每根管子 + 每个关节一个过渡球」，
# 球与管壁相切的交线在 6 倍放大下是一圈浅色折痕（"领口"），且节点处法线跳变，
# 看着有节段感。改成隐式曲面：每段骨架是一个锥形胶囊的有符号距离场（SDF），
# 分支之间用 polynomial smooth-min 求并，圆角自然生成，最后 marching cubes
# 一次成形 —— 表面天生 C1 连续，没有交线也没有折痕。
#
# 代价是网格必须由服务端生成（浏览器算不动 4000 万体素），于是又要传几何体。
# 用 uint16 量化 + uint16 索引压到十几万三角 1.1 MB 左右（gzip 后 ~0.9 MB），
# 比中心线（238 KB）大，但换来真正的曲面质量。
IMPLICIT_PARAMS = dict(
    spacing=0.7,          # 体素边长 mm。要小于最细支直径的 1/2，否则细支断成虚线
    max_faces=128000,     # 三角数上限。压在 131000 以下是为了让顶点数 <65536，
                          # 索引就能用 uint16（体积直接省一半）
    smooth_k=0.5,         # 分叉圆角 = smooth_k × 入射分支半径
    smooth_k_min=0.35,
    smooth_k_max=2.4,
    tip_mode='shrink',    # 'shrink' 末段半径内收（不改变长度）/ 'extend' 末端外延造锥
    tip_shrink_k=3.5,     # shrink：收缩段长度 = k × 末端半径（再受 tip_max_mm 与分支自身长度限制）
    tip_end_mm=0.25,      # shrink：末端收到的绝对半径（mm）
    tip_gamma=1.0,        # shrink：收缩曲线指数。1 = 恒定锥角的圆锥（最接近解剖）
    tip_ext=3.5,          # extend：末点外再延伸 ext×r，半径收到 tip_rad×r
    tip_rad=0.10,
    tip_max_mm=5.0,       # 锥长/收缩长上限。末端半径实测 0.9-2.2mm，偏粗的多是被肺门/
                          # 纵隔截断的假末梢（>1.5mm），按 k×r 会拖出一根长针
    clean_seg=0.25,
    min_part_verts=40,    # 等值面里少于这么多顶点的孤立小块直接丢掉（碎点）
)

IMPLICIT_MAGIC = b'L3DIM01\n'


def _clean_payload(P, R, offs, min_seg=0.25, log=None):
    """清掉长度近乎为 0 的退化分支。

    骨架转边列表后会产生大量「两个几乎重合的节点连成一条边」——实测一条
    肺动脉 1408 条分支里有 43 条长度正好 0.00mm、602 条短于 1mm。在 SDF 里
    每条就是一颗孤立的小球，半径还是节点处偏大的 DT 读数，于是管壁上鼓出
    一个个包。扫掠版看不出来是因为过渡球本来就在那儿，隐式曲面会原样暴露。
    """
    P = np.asarray(P, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)
    nb = len(offs) - 1

    # 端点出现次数：>=2 说明这个坐标被多条分支共用，也就是分叉/汇合点。
    # 两个相邻分叉簇之间那条很短的「内部桥边」长度也可能 < min_seg，但删了
    # 分叉口就直接裂开，所以这类边要放行。
    end_cnt = {}
    for b in range(nb):
        s, e = int(offs[b]), int(offs[b + 1])
        if e - s < 2:
            continue
        for idx in (s, e - 1):
            k = (round(P[idx, 0], 3), round(P[idx, 1], 3), round(P[idx, 2], 3))
            end_cnt[k] = end_cnt.get(k, 0) + 1

    newP, newR, newoffs = [], [], [0]
    n_drop = n_cut = n_bridge = 0
    for b in range(nb):
        s, e = int(offs[b]), int(offs[b + 1])
        q, rq = P[s:e], R[s:e]
        if len(q) < 2:
            n_drop += 1
            continue
        keep = [0]
        for i in range(1, len(q) - 1):
            if np.linalg.norm(q[i] - q[keep[-1]]) >= min_seg:
                keep.append(i)
        if keep[-1] != len(q) - 1:
            keep.append(len(q) - 1)
        ks = (round(q[0, 0], 3), round(q[0, 1], 3), round(q[0, 2], 3))
        ke = (round(q[-1, 0], 3), round(q[-1, 1], 3), round(q[-1, 2], 3))
        is_bridge = end_cnt.get(ks, 0) >= 2 and end_cnt.get(ke, 0) >= 2
        seg_len = float(np.linalg.norm(q[keep[-1]] - q[keep[0]]))
        if len(keep) < 2:
            n_drop += 1
            continue
        if seg_len < min_seg:
            if is_bridge and seg_len > 1e-4:
                n_bridge += 1          # 两端口都是分叉点，短也要留
            else:
                n_drop += 1
                continue
        n_cut += len(q) - len(keep)
        newP.append(q[keep])
        newR.append(rq[keep])
        newoffs.append(newoffs[-1] + len(keep))
    if not newP:
        return P, R, offs
    if log and (n_drop or n_cut):
        log(f'      清理退化点：丢 {n_drop} 条空分支 / 合并 {n_cut} 点'
            f'（{nb} -> {len(newoffs)-1} 分支）')
    return np.vstack(newP), np.concatenate(newR), np.asarray(newoffs, np.int64)


def _tip_taper(P, R, offs, ext=3.5, rad=0.10, max_mm=5.0, min_tip_r=0.20,
               log=None):
    """把「叶子末点」的半球帽改成锥形收尖。

    骨架端点是 t clamp 出来的半球，半径与管体同粗，在 0.7mm 网格上视觉上
    是明显比管子粗的小圆球（"火柴棍"）。血管末梢实际是渐细收窄的，所以在
    末点外沿切线再走 ext×r、半径收到 rad×r，变成圆锥。

    ext×r 受 max_mm 限住：末端半径并不均匀（实测 0.9-2.2mm），若末端偏粗
    （>1.5mm，通常是被肺门/纵隔截断的假末梢），ext×r 会拖出一根长针；
    截断后这类末端自然落成短钝锥，正好符合解剖。
    最粗的那个叶子是根部（mask 被肺门截断），保持半球封闭。
    """
    P = np.asarray(P, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)
    nb = len(offs) - 1
    key = {}
    for i in range(len(P)):
        k = (round(P[i, 0], 1), round(P[i, 1], 1), round(P[i, 2], 1))
        key[k] = key.get(k, 0) + 1
    root_i = -1
    for b in range(nb):
        e = int(offs[b + 1]) - 1
        if key[(round(P[e, 0], 1), round(P[e, 1], 1), round(P[e, 2], 1))] == 1:
            if root_i < 0 or R[e] > R[root_i]:
                root_i = e
    newP, newR, newoffs = [], [], [0]
    n_tip = 0
    for b in range(nb):
        s, e = int(offs[b]), int(offs[b + 1])
        if e - s < 2:
            continue
        seg_p = [P[i] for i in range(s, e)]
        seg_r = [R[i] for i in range(s, e)]
        last = e - 1
        if key[(round(P[last, 0], 1), round(P[last, 1], 1),
                round(P[last, 2], 1))] == 1 and last != root_i:
            d = P[last] - P[last - 1]
            L = float(np.linalg.norm(d))
            if L > 1e-6:
                r0 = float(R[last])
                ltip = ext * r0 if not max_mm else min(ext * r0, float(max_mm))
                seg_p.append(P[last] + d / L * ltip)
                seg_r.append(max(rad * r0, float(min_tip_r)))
                n_tip += 1
        newP.extend(seg_p)
        newR.extend(seg_r)
        newoffs.append(len(newP))
    if log and n_tip:
        log(f'      {n_tip} 个叶子末梢收尖（根部保持半球）')
    return np.asarray(newP), np.asarray(newR), np.asarray(newoffs, np.int64)


def _tip_shrink(P, R, offs, k=3.5, end_mm=0.25, max_mm=5.0, gamma=1.5,
                min_r=0.12, log=None):
    """把叶子末梢在「原有长度内」收缩成尖锥，末点一个都不动。

    与 _tip_taper 的区别：_tip_taper 要在末点之外再走 ext×r 造一段锥，整棵树
    的包围盒和总线长都会长出一截；这里 P 完全不改，只把末段 Lc 内的半径按
    (1-x)^gamma 从原值收到 end_mm。_payload_sdf 的锥形胶囊在段内本来就是半径
    线性插值（ra + t*(rb-ra)），所以曲面自然收成尖，长度、分支数、包围盒全不变。

    Lc = min(k×r0, max_mm, 该叶子分支自身长度)。**不跨分叉点**，否则会把分叉
    处的父管径一起收细，管身上出现「糖葫芦」。
    最粗的那个叶子是根部（mask 被肺门/纵隔截断），保持原样不收缩。
    """
    P = np.asarray(P, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64).copy()
    if len(P) < 2:
        return P, R, offs
    nb = len(offs) - 1

    key = {}
    for i in range(len(P)):
        kk = (round(P[i, 0], 1), round(P[i, 1], 1), round(P[i, 2], 1))
        key[kk] = key.get(kk, 0) + 1
    root_i = -1
    for b in range(nb):
        e = int(offs[b + 1]) - 1
        if key[(round(P[e, 0], 1), round(P[e, 1], 1), round(P[e, 2], 1))] == 1:
            if root_i < 0 or R[e] > R[root_i]:
                root_i = e

    n_tip = 0
    shrink_total = 0.0
    for b in range(nb):
        s, e = int(offs[b]), int(offs[b + 1])
        if e - s < 2:
            continue
        last = e - 1
        if key[(round(P[last, 0], 1), round(P[last, 1], 1),
                round(P[last, 2], 1))] != 1 or last == root_i:
            continue
        r0 = float(R[last])
        if r0 <= 1e-6:
            continue

        q = P[s:e]
        seg = np.linalg.norm(np.diff(q, axis=0), axis=1)   # 相邻点间距
        branch_len = float(seg.sum())
        if branch_len <= 1e-6:
            continue

        Lc = float(k * r0)
        if max_mm:
            Lc = min(Lc, float(max_mm))
        Lc = min(Lc, branch_len)          # 不跨分叉点
        if Lc <= 1e-3:
            continue

        dist = np.concatenate([[0.0], np.cumsum(seg)])[::-1]   # 各点到末点的弧长
        x = np.clip(dist / Lc, 0.0, 1.0)          # 末点 x=0，收缩起点 x=1
        ratio = float(np.clip(end_mm / r0, 0.05, 0.85))
        mult = 1.0 - (1.0 - ratio) * np.power(1.0 - x, gamma)
        idx = np.arange(s, e)
        R[idx] = np.maximum(R[idx] * mult, float(min_r))
        n_tip += 1
        shrink_total += Lc

    # 首端也是叶子时同样收缩。_extract_paths 产生的分支里，首端是末梢的
    # 大约占一半，只处理尾端会漏掉这些"火柴棍"（半径与管体同粗的圆头）。
    for b in range(nb):
        s, e = int(offs[b]), int(offs[b + 1])
        if e - s < 2 or s == root_i:
            continue
        if key[(round(P[s, 0], 1), round(P[s, 1], 1), round(P[s, 2], 1))] != 1:
            continue
        r0 = float(R[s])
        if r0 <= 1e-6:
            continue
        seg = np.linalg.norm(np.diff(P[s:e], axis=0), axis=1)
        branch_len = float(seg.sum())
        if branch_len <= 1e-6:
            continue
        Lc = float(k * r0)
        if max_mm:
            Lc = min(Lc, float(max_mm))
        Lc = min(Lc, branch_len)
        if Lc <= 1e-3:
            continue
        dist = np.concatenate([[0.0], np.cumsum(seg)])     # 各点到首点的弧长
        x = np.clip(dist / Lc, 0.0, 1.0)
        ratio = float(np.clip(end_mm / r0, 0.05, 0.85))
        mult = 1.0 - (1.0 - ratio) * np.power(1.0 - x, gamma)
        idx = np.arange(s, e)
        R[idx] = np.maximum(R[idx] * mult, float(min_r))
        n_tip += 1
        shrink_total += Lc

    if log and n_tip:
        log(f'      {n_tip} 个叶子末梢段内收缩（平均 {shrink_total / n_tip:.1f}mm，'
            f'骨架长度不变，根部保持半球）')
    return P, R, offs


def _payload_sdf_legacy(P, R, offs, spacing=0.7, log=None):
    """锥形胶囊 SDF 顺序并集。返回 (sdf, origin)。

    分支内相邻段用普通 min（共端点 + 半径渐变，天然连续）；只是每段首段
    与已有场做 smooth-min，圆角就只发生在分叉处，管身不会被反复膨胀
    （顺序 smooth-min 有累积膨胀，全段都做会让整棵树胖一圈）。
    """
    nb = len(offs) - 1
    pad = float(R.max()) + IMPLICIT_PARAMS['smooth_k_max'] + 2.0 * spacing
    origin = P.min(0) - pad
    shape = np.ceil((P.max(0) + pad - origin) / spacing).astype(int) + 1
    xs = [origin[j] + np.arange(shape[j]) * spacing for j in range(3)]
    sdf = np.full(shape, 1e3, dtype=np.float32)

    n_seg = n_sm = 0
    for b in range(nb):
        s, e = int(offs[b]), int(offs[b + 1])
        for i in range(s, e - 1):
            pa, pb = P[i], P[i + 1]
            ra, rb = R[i], R[i + 1]
            smooth = (i == s) and nb > 1
            kl = float(np.clip(IMPLICIT_PARAMS['smooth_k'] * float(ra),
                               IMPLICIT_PARAMS['smooth_k_min'],
                               IMPLICIT_PARAMS['smooth_k_max']))
            margin = (kl + 0.6 * spacing) if smooth else 0.5 * spacing
            lo = np.floor((np.minimum(pa, pb) - max(ra, rb) - margin - origin)
                          / spacing).astype(int)
            hi = np.ceil((np.maximum(pa, pb) + max(ra, rb) + margin - origin)
                         / spacing).astype(int) + 1
            lo = np.maximum(lo, 0)
            hi = np.minimum(hi, shape)
            if np.any(hi <= lo):
                continue
            sl = (slice(lo[0], hi[0]), slice(lo[1], hi[1]), slice(lo[2], hi[2]))
            X = xs[0][sl[0]][:, None, None]
            Y = xs[1][sl[1]][None, :, None]
            Z = xs[2][sl[2]][None, None, :]
            ba = pb - pa
            bb = float(ba @ ba)
            if bb < 1e-12:
                t = 0.0
            else:
                t = ((X - pa[0]) * ba[0] + (Y - pa[1]) * ba[1]
                     + (Z - pa[2]) * ba[2]) / bb
                np.clip(t, 0.0, 1.0, out=t)
            qx = pa[0] + t * ba[0]
            qy = pa[1] + t * ba[1]
            qz = pa[2] + t * ba[2]
            dseg = np.sqrt((X - qx) ** 2 + (Y - qy) ** 2 + (Z - qz) ** 2) \
                - (ra + t * (rb - ra))
            cur = sdf[sl]
            if smooth:
                # IQ polynomial smooth-min：结果 ≤ min，只在 |a-b|<k 时内凹
                h = np.maximum(kl - np.abs(cur - dseg), 0.0) / kl
                sdf[sl] = (np.minimum(cur, dseg) - h * h * (kl * 0.25)).astype(np.float32)
                n_sm += 1
            else:
                np.minimum(cur, dseg, out=cur)
            n_seg += 1
    if log:
        log(f'      {n_seg} 段胶囊（{n_sm} 次 smooth-min）'
            f' 网格 {shape[0]}x{shape[1]}x{shape[2]}')
    return sdf, origin


# ---------------------------------------------------------------------------
# 分叉平滑优化
#
# 方案来源：《肺血管三维重建分叉平滑优化方案与修改代码》
#   A. _payload_sdf：分支内部严格 min（零累积膨胀），整条分支与全局场做一次
#      受控 smooth-min；用 crotch_weight 抑制节点共球心处的外壁鼓包。
#   B. _decimate：减面前 WindowedSinc 抹平台阶，减面后轻量再平滑去掉三角棱。
# sdf_mode='legacy' 可退回原实现，便于逐项归因。
#
# 默认参数按 2026-11-12 的双病例实测选定（bifurcation/out/measure）：
#   分叉附近的「实际半径/标称半径」由 1.000 收到 0.976（外壁鼓包被收掉，这是
#   方案真正想要的效果）；代价是整体体积 -2.5~-3.9%、面积 -0.5~-1.5%。
#   减面前平滑只取 6 次：15 次会把末梢削掉（最细 5% 分位 0.35 -> 0.27，
#   相当于细支被抹细 22%），6 次时该分位仍为 0.34；而边界边/非流形边明显
#   减少（如 137->95 条），说明确实抹掉了 marching cubes 的台阶。
#   post_smooth 默认 0：减面后再平滑对细支有害无益（实测只多缩体积）。
# 想更激进可把 pre_smooth 调到 15、post_smooth 调到 8（原方案取值），
# 代价见上；想完全退回旧行为设 sdf_mode='legacy'。
# ---------------------------------------------------------------------------
BIFURC_PARAMS = dict(
    sdf_mode='branch',     # 'branch' = 方案；'legacy' = 原逐段 smin
    pre_smooth=6,          # 减面前 WindowedSinc 迭代
    pre_passband=0.12,
    post_smooth=0,         # 减面后 WindowedSinc 迭代（0 = 不做）
    post_passband=0.12,
    crotch_lo=0.15,        # crotch_weight 下限（越小裆部以外越不膨胀）
    crotch_scale=0.65,     # crotch_weight 的过渡尺度（× r_junc）
    s_min=0.25,            # smooth-min 最大内凹系数（IQ 公式里是 0.25）
)


# ---------------------------------------------------------------------------
# 骨架连通性检测
#
# 人体的血管/气管是**连续的树**：任意一段管腔都能沿管壁走到主干。所以骨架若被
# 切成若干互不相接的分量，一定是中间环节出了问题（剪枝把中段切断、掩膜在某层
# 断裂、骨架提取在细支处丢点），不应该当作正常结果静默通过。
#
# 判定「相连」的三条依据：
#   1. 同一条分支内相邻点天然相连；
#   2. 不同分支的端点落在同一坐标（分叉点被拆到多条分支）；
#   3. 两点中心距 <= (r_i + r_j) * lumen_contact —— 两条球体已经重叠，管腔相接。
#      分叉的两条臂端点常常不严格重合，靠这条才能认出来；0.85 留了 15% 余量。
# 其余视为真断开，并量断口两侧的「表面间隙」= 中心距 - (r_i + r_j) * contact。
#
# 只检测、不改数据：桥接（凭空补一段血管）会伪造解剖结构，实测性价比也差
# （见 review/分叉平滑与碎块评估.md），所以这里只报警，由上层决定怎么处理。
# ---------------------------------------------------------------------------
CONNECT_PARAMS = dict(
    lumen_contact=0.85,   # 管腔相接判据系数
    sig_points=8,         # 显著断口的点数门槛（低于此值视为分辨率毛刺）
    sig_share=0.002,      # 显著断口的占比门槛
    max_gaps=20,          # 报告里最多列出的断口数
)


def _connect_roots(P, R, offs, lumen_contact=0.85):
    """并查集求骨架连通分量。返回 (roots, order, counts)。

    roots 是每个点的根标签（0..n_comp-1，已按分量大小降序重排），
    order[i] 是第 i 大分量对应的原始根，counts 是各分量点数。
    """
    n = len(P)
    parent = list(range(n))
    size = [1] * n

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra == rb:
            return
        if size[ra] < size[rb]:
            ra, rb = rb, ra
        parent[rb] = ra
        size[ra] += size[rb]

    # 1. 分支内相邻点
    br = np.zeros(n, dtype=np.int32)
    for b in range(len(offs) - 1):
        s, e = int(offs[b]), int(offs[b + 1])
        br[s:e] = b
        for i in range(s, e - 1):
            union(i, i + 1)

    # 2. 同坐标端点（分叉点被拆成多条分支的公共端点）
    keymap = {}
    for i in range(n):
        k = (round(float(P[i, 0]) * 1000), round(float(P[i, 1]) * 1000),
             round(float(P[i, 2]) * 1000))
        keymap.setdefault(k, []).append(i)
    for v in keymap.values():
        for i in v[1:]:
            union(v[0], i)

    # 3. 管腔相接（球体重叠）
    from scipy.spatial import cKDTree
    rmax = float(np.max(R)) if n else 0.0
    tree = cKDTree(P)
    pairs = tree.query_pairs(r=2.0 * rmax * lumen_contact + 1e-6,
                             output_type='ndarray')
    for i, j in pairs:
        # 同一条分支内的连续点已经连过，跳过；跨分支的相邻索引必须照常判
        # （两条分支首尾相接时，索引差 1 但属于不同分支）
        if br[int(i)] == br[int(j)] and abs(int(i) - int(j)) <= 2:
            continue
        if np.linalg.norm(P[i] - P[j]) <= (R[i] + R[j]) * lumen_contact:
            union(int(i), int(j))

    raw = np.array([find(i) for i in range(n)], dtype=np.int64)
    uniq, counts = np.unique(raw, return_counts=True)
    order = [int(u) for u in uniq[np.argsort(-counts)]]
    counts = [int(c) for c in counts[np.argsort(-counts)]]
    idx = {r: i for i, r in enumerate(order)}
    roots = np.array([idx[int(r)] for r in raw], dtype=np.int32)
    return roots, order, counts


def centerline_connectivity(P, R, offs, lumen_contact=None, log=None):
    """统计一条 centerline（骨架）的连通性。

    P/R/offs 语义同 read_centerlines_bin：坐标 mm、半径 mm、分支起点偏移。

    返回 dict：
      n_points / n_branches / n_components
      largest_points / largest_share     最大分量点数与占比
      components  [{points, share, gap_mm, gap_from, gap_to}]  按点数降序，
                  主分量 gap_mm 为 None；其余给出到主分量的最小表面间隙
      fragmented  是否存在「显著」的非主分量（≥ sig_points 点且 ≥ sig_share）
      warn        给日志用的一句话结论（连成一体时为 None）
    """
    p = dict(CONNECT_PARAMS)
    if lumen_contact is not None:
        p['lumen_contact'] = float(lumen_contact)
    P = np.asarray(P, float)
    R = np.asarray(R, float)
    offs = np.asarray(offs, np.int64)
    n = len(P)
    if n < 2 or len(offs) < 2:
        return dict(n_points=n, n_branches=max(0, len(offs) - 1), n_components=0,
                    largest_points=n, largest_share=1.0, components=[],
                    fragmented=False, warn=None)

    roots, order, counts = _connect_roots(P, R, offs, p['lumen_contact'])
    nc = len(counts)
    main_idx = np.where(roots == 0)[0]

    from scipy.spatial import cKDTree
    main_tree = cKDTree(P[main_idx]) if len(main_idx) else None

    comps = [dict(points=counts[0], share=counts[0] / float(n),
                  gap_mm=None, gap_from=None, gap_to=None)]
    gaps = []
    for ci in range(1, nc):
        idx = np.where(roots == ci)[0]
        gap, gfrom, gto = None, None, None
        if main_tree is not None and len(idx):
            dist, near = main_tree.query(P[idx])
            surf = dist - (R[idx] + R[main_idx[near]]) * p['lumen_contact']
            k = int(np.argmin(surf))
            gap = float(surf[k])
            gfrom = [round(float(x), 1) for x in P[idx[k]]]
            gto = [round(float(x), 1) for x in P[main_idx[near[k]]]]
        comps.append(dict(points=counts[ci], share=counts[ci] / float(n),
                          gap_mm=None if gap is None else round(gap, 2),
                          gap_from=gfrom, gap_to=gto))
        if gap is not None:
            gaps.append(gap)

    lim = max(int(p['sig_points']), int(np.ceil(p['sig_share'] * n)))
    sig = [c for c in comps[1:] if c['points'] >= lim]
    largest_share = counts[0] / float(n)
    warn = None
    if nc > 1:
        gap_txt = ('最细断口 %.1fmm' % min(gaps)) if gaps else '断口未知'
        warn = ('骨架被切成 %d 段（最大块占 %.1f%%，碎块 %d 点，%s）'
                % (nc, largest_share * 100.0,
                   int(n - counts[0]), gap_txt))
        if sig:
            warn += '；其中 %d 段是显著子树，下游网格会出现可见碎块' % len(sig)
        else:
            warn += '；其余均为分辨率级毛刺'
    if log:
        if warn:
            log('  [WARN] %s' % warn)
        else:
            log('  连通性: 单连通（%d 点 / %d 分支）' % (n, len(offs) - 1))

    return dict(n_points=n, n_branches=len(offs) - 1, n_components=nc,
                largest_points=counts[0], largest_share=round(largest_share, 4),
                components=comps[:1 + int(p['max_gaps'])],
                fragmented=bool(sig), warn=warn)


def format_connectivity(conn, tag=''):
    """把 centerline_connectivity 的结果压成一行日志。"""
    if not conn or not conn.get('n_components'):
        return '%s连通性: 数据不足' % (tag + ' ' if tag else '')
    head = '%s连通性: %d 点 / %d 分支 / %d 连通分量，最大块 %.1f%%' % (
        tag + ' ' if tag else '', conn['n_points'], conn['n_branches'],
        conn['n_components'], conn['largest_share'] * 100.0)
    gaps = [c['gap_mm'] for c in conn.get('components', [])[1:]
            if c.get('gap_mm') is not None]
    if gaps:
        head += '，断口 %.1f~%.1fmm（%d 处）' % (min(gaps), max(gaps), len(gaps))
    return head


def _payload_sdf(P, R, offs, spacing=0.7, log=None):
    """按 BIFURC_PARAMS['sdf_mode'] 选择分支融合（默认）或原逐段 smooth-min。"""
    if BIFURC_PARAMS.get('sdf_mode', 'branch') == 'legacy':
        return _payload_sdf_legacy(P, R, offs, spacing=spacing, log=log)
    return _payload_sdf_branch(P, R, offs, spacing=spacing, log=log)

def _payload_sdf_branch(P, R, offs, spacing=0.7, log=None):
    """改进版：分支内部精确 min（零累积膨胀），分支之间鞍部自适应 smooth-min。"""
    nb = len(offs) - 1
    pad = float(R.max()) + IMPLICIT_PARAMS['smooth_k_max'] + 2.0 * spacing
    origin = P.min(0) - pad
    shape = np.ceil((P.max(0) + pad - origin) / spacing).astype(int) + 1
    xs = [origin[j] + np.arange(shape[j]) * spacing for j in range(3)]
    sdf = np.full(shape, 1e3, dtype=np.float32)

    # 1. 按粗到细排序分支：主干先写场，子支后汇入主干做 smin
    branch_order = sorted(
        range(nb),
        key=lambda b: -float(np.max(R[offs[b]:offs[b + 1]])) if offs[b + 1] > offs[b] else 0.0
    )

    n_seg = 0
    for b in branch_order:
        s, e = int(offs[b]), int(offs[b + 1])
        if e - s < 2:
            continue
        pb_pts = P[s:e]
        rb_pts = R[s:e]

        r_junc = float(max(rb_pts[0], rb_pts[-1]))
        kl = float(np.clip(IMPLICIT_PARAMS['smooth_k'] * r_junc,
                           IMPLICIT_PARAMS['smooth_k_min'],
                           IMPLICIT_PARAMS['smooth_k_max']))
        margin = kl + spacing

        # 整条分支的局部包围盒
        b_lo = np.floor((pb_pts.min(0) - rb_pts.max() - margin - origin) / spacing).astype(int)
        b_hi = np.ceil((pb_pts.max(0) + rb_pts.max() + margin - origin) / spacing).astype(int) + 1
        b_lo = np.maximum(b_lo, 0)
        b_hi = np.minimum(b_hi, shape)
        if np.any(b_hi <= b_lo):
            continue

        b_shape = tuple(b_hi - b_lo)
        d_branch = np.full(b_shape, 1e3, dtype=np.float32)

        # 2. 分支内部各小段之间：严格普通 np.minimum
        for i in range(s, e - 1):
            pa, pb = P[i], P[i + 1]
            ra, rb = float(R[i]), float(R[i + 1])
            rmax_seg = max(ra, rb) + margin
            lo = np.maximum(np.floor((np.minimum(pa, pb) - rmax_seg - origin) / spacing).astype(int), b_lo)
            hi = np.minimum(np.ceil((np.maximum(pa, pb) + rmax_seg - origin) / spacing).astype(int) + 1, b_hi)
            if np.any(hi <= lo):
                continue

            X = xs[0][lo[0]:hi[0]][:, None, None]
            Y = xs[1][lo[1]:hi[1]][None, :, None]
            Z = xs[2][lo[2]:hi[2]][None, None, :]

            ba = pb - pa
            bb = float(ba @ ba)
            if bb < 1e-12:
                t = 0.0
            else:
                t = ((X - pa[0]) * ba[0] + (Y - pa[1]) * ba[1] + (Z - pa[2]) * ba[2]) / bb
                np.clip(t, 0.0, 1.0, out=t)

            qx = pa[0] + t * ba[0]
            qy = pa[1] + t * ba[1]
            qz = pa[2] + t * ba[2]
            dseg = np.sqrt((X - qx) ** 2 + (Y - qy) ** 2 + (Z - qz) ** 2) - (ra + t * (rb - ra))

            sub_sl = (slice(lo[0] - b_lo[0], hi[0] - b_lo[0]),
                      slice(lo[1] - b_lo[1], hi[1] - b_lo[1]),
                      slice(lo[2] - b_lo[2], hi[2] - b_lo[2]))
            np.minimum(d_branch[sub_sl], dseg, out=d_branch[sub_sl])
            n_seg += 1

        # 3. 整条分支与已有全局场做一次受控 smooth-min
        g_sl = (slice(b_lo[0], b_hi[0]), slice(b_lo[1], b_hi[1]), slice(b_lo[2], b_hi[2]))
        cur = sdf[g_sl]

        # 抑制共球心外壁膨胀：节点球面以内/表面压低 k，离开节点球面才释放满额 k
        XB = xs[0][b_lo[0]:b_hi[0]][:, None, None]
        YB = xs[1][b_lo[1]:b_hi[1]][None, :, None]
        ZB = xs[2][b_lo[2]:b_hi[2]][None, None, :]
        d_node0 = np.sqrt((XB - pb_pts[0, 0]) ** 2 + (YB - pb_pts[0, 1]) ** 2 + (ZB - pb_pts[0, 2]) ** 2) - rb_pts[0]
        d_node1 = np.sqrt((XB - pb_pts[-1, 0]) ** 2 + (YB - pb_pts[-1, 1]) ** 2 + (ZB - pb_pts[-1, 2]) ** 2) - rb_pts[-1]
        d_node = np.minimum(d_node0, d_node1)
        crotch_weight = np.clip((d_node + 0.15 * r_junc) / (0.65 * r_junc + 1e-6),
                                BIFURC_PARAMS['crotch_lo'], 1.0)
        k_eff = kl * crotch_weight

        h = np.maximum(k_eff - np.abs(cur - d_branch), 0.0) / (k_eff + 1e-6)
        sdf[g_sl] = (np.minimum(cur, d_branch) - h * h * (k_eff * BIFURC_PARAMS['s_min'])).astype(np.float32)

    if log:
        log(f'      {n_seg} 段胶囊（按 {nb} 条分支整体融合） 网格 {shape[0]}x{shape[1]}x{shape[2]}')
    return sdf, origin


def _decimate_legacy(verts, faces, target):
    """二次误差减面（保体积）。VTK 延迟 import，免得纯 numpy 环境起不来。"""
    import vtk
    from vtk.util import numpy_support as ns

    pd = vtk.vtkPolyData()
    pts = vtk.vtkPoints()
    pts.SetData(ns.numpy_to_vtk(np.ascontiguousarray(verts, np.float64), deep=1))
    pd.SetPoints(pts)
    ca = vtk.vtkCellArray()
    fa = np.hstack([np.full((len(faces), 1), 3, np.int64),
                    np.ascontiguousarray(faces, np.int64)])
    ca.SetCells(len(faces), ns.numpy_to_vtkIdTypeArray(fa.ravel(), deep=1))
    pd.SetPolys(ca)

    d = vtk.vtkQuadricDecimation()
    d.SetInputData(pd)
    d.SetTargetReduction(max(0.0, min(0.97, 1.0 - float(target) / len(faces))))
    d.SetVolumePreservation(True)
    d.Update()
    out = d.GetOutput()
    v = ns.vtk_to_numpy(out.GetPoints().GetData())
    f = ns.vtk_to_numpy(out.GetPolys().GetData()).reshape(-1, 4)[:, 1:]
    return np.asarray(v, np.float64), np.asarray(f, np.int64)


def _decimate(verts, faces, target):
    """Taubin 保体积平滑 + 二次误差减面（方案 B）。"""
    import vtk
    from vtk.util import numpy_support as ns

    if BIFURC_PARAMS.get('pre_smooth', 0) <= 0 and BIFURC_PARAMS.get('post_smooth', 0) <= 0:
        return _decimate_legacy(verts, faces, target)

    pd = vtk.vtkPolyData()
    pts = vtk.vtkPoints()
    pts.SetData(ns.numpy_to_vtk(np.ascontiguousarray(verts, np.float64), deep=1))
    pd.SetPoints(pts)
    ca = vtk.vtkCellArray()
    fa = np.hstack([np.full((len(faces), 1), 3, np.int64),
                    np.ascontiguousarray(faces, np.int64)])
    ca.SetCells(len(faces), ns.numpy_to_vtkIdTypeArray(fa.ravel(), deep=1))
    pd.SetPolys(ca)

    src = pd
    pre_it = int(BIFURC_PARAMS.get('pre_smooth', 0))
    if pre_it > 0:
        # 1. 减面前：抹平 Marching Cubes 的体素台阶，不收缩管径
        smoother1 = vtk.vtkWindowedSincPolyDataFilter()
        smoother1.SetInputData(pd)
        smoother1.SetNumberOfIterations(pre_it)
        smoother1.SetPassBand(float(BIFURC_PARAMS.get('pre_passband', 0.08)))
        smoother1.BoundarySmoothingOff()
        smoother1.FeatureEdgeSmoothingOff()
        smoother1.NonManifoldSmoothingOn()
        smoother1.NormalizeCoordinatesOn()
        smoother1.Update()
        src = smoother1.GetOutput()

    # 2. 保体积二次误差减面
    d = vtk.vtkQuadricDecimation()
    d.SetInputData(src)
    d.SetTargetReduction(max(0.0, min(0.97, 1.0 - float(target) / len(faces))))
    d.SetVolumePreservation(True)
    d.Update()

    out = d.GetOutput()
    post_it = int(BIFURC_PARAMS.get('post_smooth', 0))
    if post_it > 0:
        # 3. 减面后：轻量松弛，消除减面产生的狭长三角折痕
        smoother2 = vtk.vtkWindowedSincPolyDataFilter()
        smoother2.SetInputData(out)
        smoother2.SetNumberOfIterations(post_it)
        smoother2.SetPassBand(float(BIFURC_PARAMS.get('post_passband', 0.12)))
        smoother2.BoundarySmoothingOff()
        smoother2.FeatureEdgeSmoothingOff()
        smoother2.NonManifoldSmoothingOn()
        smoother2.NormalizeCoordinatesOn()
        smoother2.Update()
        out = smoother2.GetOutput()

    v = ns.vtk_to_numpy(out.GetPoints().GetData())
    f = ns.vtk_to_numpy(out.GetPolys().GetData()).reshape(-1, 4)[:, 1:]
    return np.asarray(v, np.float64), np.asarray(f, np.int64)


# ---------------------------------------------------------------------------
# 方法 2：全树路径衰减 + 主干端保护（2026-11-08，温和档）
#
# 只靠 _tip_shrink 在单支内部收尖时，因分支太短，末梢仍是等粗的平口短棒。
# 这里给每个骨架点算 D = 沿树到「最远下游末梢」的剩余路径长度，按 f(D)
# 连续缩放半径，形成主干到末梢的粗细层次；再用胶囊半径做绝对保护，避免
# 主干（含气管）被削细。只改半径数组，不动坐标、分支数、smooth-min、
# marching cubes 与打包格式，前端零改动。设为 None 可整体关闭。
#
# trunk_mm 是「管道半径」口径：5 mm 约合直径 10 mm，可覆盖气管主干
# （最粗约 8.5 mm）与肺门大血管（最粗 15~16 mm）。
# ---------------------------------------------------------------------------
METHOD2_PARAMS = dict(
    reach=35.0,         # 只影响离末梢 35 mm 以内的外周
    strength=0.90,      # 衰减强度 0~1
    gamma=0.80,         # <1 让主干更快恢复原粗
    floor=0.18,         # 最小缩放系数
    min_abs=0.16,       # 绝对半径下限 mm（兜底，勿调低于体素的 1/6）
    trunk_mm=5.0,       # 半径 >= 5 mm 完全不收缩
    trunk_feather=0.20, # 4~5 mm 线性淡入，避免阈值处出现半径台阶
)
# 端点必须精确重合（centerlines.bin 里共享端点本就是同一个坐标值，
# _clean_payload 只筛点不改坐标）。实测 0.1mm 量化会把相近分叉误合并，
# 使 D 场算错上百毫米；0.001mm 与本地补丁、前端 tube.js 口径一致。
# 若将来对骨架做重采样/平滑，需同步调整这里或改用端点索引建图。
_METHOD2_QK = 1000


def _method2_distal_length(pos, offs, rad):
    """每点到「最远下游末梢」的剩余路径 D（mm）。

    必须用最长下游路径，不能用「到最近末梢」：否则一根从主干直接分出的
    短侧枝会把主干那一点的 D 拉成 0，主干凭空被掐细成糖葫芦。
    """
    nbr = len(offs) - 1
    npts = len(rad)

    def key(i):
        q = np.round(np.asarray(pos[i]) * _METHOD2_QK).astype(np.int64)
        return (int(q[0]), int(q[1]), int(q[2]))

    nodes, lb = {}, np.zeros(nbr)
    k0, k1 = [None] * nbr, [None] * nbr
    for b in range(nbr):
        a, z = int(offs[b]), int(offs[b + 1])
        if z - a < 2:
            k0[b] = k1[b] = key(a)
            continue
        lb[b] = np.linalg.norm(np.diff(pos[a:z], axis=0), axis=1).sum()
        k0[b], k1[b] = key(a), key(z - 1)
        for kk, ie in ((k0[b], a), (k1[b], z - 1)):
            nodes.setdefault(kk, []).append((b, ie, float(rad[ie])))

    root, rr = None, -1.0
    for kk, arr in nodes.items():
        if len(arr) == 1 and arr[0][2] > rr:
            rr, root = arr[0][2], kk
    if root is None:
        root = next(iter(nodes), None)
    if root is None:
        return np.zeros(npts, dtype=np.float64)

    used = np.zeros(nbr, dtype=bool)
    parent_of, child_of = [None] * nbr, [None] * nbr
    queue, visited, seen = [root], [], {root}
    qi = 0
    while qi < len(queue):
        v = queue[qi]; qi += 1
        visited.append(v)
        for b, _ie, _r in nodes.get(v, []):
            if used[b]:
                continue
            used[b] = True
            parent_of[b] = v
            child_of[b] = k1[b] if v == k0[b] else k0[b]
            if child_of[b] is not None and child_of[b] not in seen:
                seen.add(child_of[b])
                queue.append(child_of[b])

    h = {v: 0.0 for v in visited}
    for v in reversed(visited):
        best = 0.0
        for b, _ie, _r in nodes.get(v, []):
            if parent_of[b] == v and child_of[b] is not None:
                best = max(best, lb[b] + h.get(child_of[b], 0.0))
        h[v] = best

    D = np.zeros(npts, dtype=np.float64)
    for b in range(nbr):
        a, z = int(offs[b]), int(offs[b + 1])
        if z - a < 2:
            continue
        child_is_end = (child_of[b] == k1[b])
        h_child = h.get(child_of[b], 0.0) if child_of[b] is not None else 0.0
        pref = np.concatenate(([0.0], np.cumsum(
            np.linalg.norm(np.diff(pos[a:z], axis=0), axis=1))))
        D[a:z] = h_child + ((pref[-1] - pref) if child_is_end else pref)
    return D


def _method2_radius(P, R, offs, params=None, log=None):
    """返回按方法 2 缩放后的半径数组；params 为 None/False 时原样返回。"""
    p = METHOD2_PARAMS if params is None else params
    if not p:
        return R
    R = np.asarray(R, dtype=np.float64)
    D = _method2_distal_length(P, offs, R)
    u = np.clip(D / float(p['reach']), 0.0, 1.0)
    floor = float(p['floor'])
    f = 1.0 - float(p['strength']) * (
        1.0 - (floor + (1.0 - floor) * np.power(u, float(p['gamma']))))
    t = float(p['trunk_mm'])
    if t > 0:
        # 半径 >= t 的主干端 protect=0 -> f 恒为 1，一个 bit 都不动
        band = max(1e-6, t * float(p.get('trunk_feather', 0.20)))
        protect = np.clip((t - R) / band, 0.0, 1.0)
        f = 1.0 - (1.0 - f) * protect
    out = np.maximum(float(p['min_abs']), R * f)
    if log:
        keep = int(np.sum(R >= t)) if t > 0 else 0
        log('      方法2: reach=%.0fmm 主干保护>=%.1fmm (%d 点不动) '
            '半径中位 %.2f -> %.2f mm'
            % (float(p['reach']), t, keep,
               float(np.median(R)), float(np.median(out))))
    return out


def _drop_small_mesh_parts(v, f, min_verts=40, log=None):
    """丢掉等值面里 < min_verts 个顶点的孤立小块。

    SDF 里每条断开的中心线都会变成一个独立的小曲面；细支在网格上采样不足时
    还会碎成一串几顶点的颗粒。这些块在前端就是"空中碎点"，而且它们的存在
    跟面数无关——减面越少反而越多（实测同一例动脉：4 万面 23 块 → 9.5 万面
    86 块，其中 <40 顶点的碎块 81 个）。所以按连通分量直接过滤，比调网格
    步长或面数上限更划算。
    """
    if len(f) == 0 or len(v) == 0:
        return v, f
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n = len(v)
    e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    g = coo_matrix((np.ones(len(e), np.int8), (e[:, 0], e[:, 1])), shape=(n, n))
    ncc, lab = connected_components(g, directed=False)
    if ncc <= 1:
        return v, f
    sizes = np.bincount(lab)
    keep_lab = sizes >= int(min_verts)
    keep_lab[int(np.argmax(sizes))] = True      # 主块无论多小都留
    vmask = keep_lab[lab]
    fkeep = vmask[f[:, 0]]
    if fkeep.all():
        return v, f
    f2 = f[fkeep]
    used = np.unique(f2)
    remap = np.full(n, -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    if log:
        log('      丢弃 %d 个碎块（< %d 顶点，共 %d 个顶点）'
            % (int((~keep_lab).sum()), int(min_verts), n - len(used)))
    return v[used], remap[f2]


def implicit_mesh_payload(pos, rad, offs, spacing=None, max_faces=None, log=None):
    """中心线 -> SDF 等值面 -> 减面 -> uint16 量化。

    返回 dict(lo, ext, verts(u16 [N,3]), tris(u16 [M,3]), nverts, ntris)。
    lo/ext 是包围盒原点和尺寸，顶点的真实坐标 = lo + v/65535*ext。
    """
    from skimage import measure

    spacing = float(spacing or IMPLICIT_PARAMS['spacing'])
    max_faces = int(max_faces or IMPLICIT_PARAMS['max_faces'])
    P, R, offs = _clean_payload(pos, rad, offs,
                                IMPLICIT_PARAMS['clean_seg'], log=log)
    # 尖端最小半径不低于 0.6×网格步长：0.7mm 网格上 0.25mm 的锥尖整段落在
    # 采样格之间，MC 出来就是一串孤立颗粒（前端看是"虚线/珠串"）。
    tip_floor = max(0.6 * spacing, 0.30)
    if IMPLICIT_PARAMS.get('tip_mode', 'shrink') == 'shrink':
        P, R, offs = _tip_shrink(P, R, offs,
                                 IMPLICIT_PARAMS['tip_shrink_k'],
                                 max(IMPLICIT_PARAMS['tip_end_mm'], tip_floor),
                                 IMPLICIT_PARAMS['tip_max_mm'],
                                 IMPLICIT_PARAMS['tip_gamma'],
                                 min_r=tip_floor, log=log)
    else:
        P, R, offs = _tip_taper(P, R, offs,
                                IMPLICIT_PARAMS['tip_ext'],
                                IMPLICIT_PARAMS['tip_rad'],
                                IMPLICIT_PARAMS['tip_max_mm'],
                                min_tip_r=tip_floor, log=log)
    # 方法 2：全树路径衰减 + 主干端保护（只替换半径数组，其余流程不变）
    R = _method2_radius(P, R, offs, METHOD2_PARAMS, log=log)
    # 连通性检测：用最终生效的半径判「管腔是否相接」，结果随 payload 带回上层。
    # 骨架若是断的，这里只报警不改数据——补桥等于伪造解剖结构。
    conn = centerline_connectivity(P, R, offs, log=log)
    sdf, origin = _payload_sdf(P, R, offs, spacing=spacing, log=log)
    v, f, _n, _val = measure.marching_cubes(
        sdf, level=0.0, spacing=(spacing,) * 3, allow_degenerate=False)
    v = np.asarray(v, np.float64) + np.asarray(origin, np.float64)[None, :]
    log and log(f'      marching_cubes: {len(v)} 顶点 / {len(f)} 三角')
    del sdf
    if len(f) > max_faces:
        v, f = _decimate(v, f, max_faces)
        log and log(f'      减面后: {len(v)} 顶点 / {len(f)} 三角')

    v, f = _drop_small_mesh_parts(v, f, IMPLICIT_PARAMS.get('min_part_verts', 40),
                                  log=log)

    lo = v.min(0)
    ext = v.max(0) - lo
    ext = np.where(ext > 0, ext, 1.0)
    q = np.round((v - lo) / ext * 65535).astype(np.uint16)
    tr = np.asarray(f, np.uint16) if len(v) < 65536 else np.asarray(f, np.uint32)
    return dict(lo=lo.astype(np.float64), ext=ext.astype(np.float64),
                verts=q, tris=tr, nverts=len(v), ntris=len(tr),
                idx_bytes=2 if tr.dtype == np.uint16 else 4,
                connectivity=conn)


def write_implicit_bin(payloads, path):
    """把 {key: payload} 写成前端可解析的量化网格文件（小端）。

    布局：
      8B   magic b'L3DIM01\\n'
      u32  结构数 N
      每结构：
        u8   key 长度 K; K 字节 utf8 key
        3f   lo（包围盒原点，mm，与 GLB 同一坐标系）
        3f   ext（包围盒尺寸，mm）
        u32  nverts; u32 ntris; u8 idx_bytes
        u16  量化坐标[3*nverts]（真实坐标 = lo + v/65535*ext）
        u{idx_bytes} 索引[3*ntris]
    """
    import struct

    items = []
    for key, d in (payloads or {}).items():
        if not d or d.get('nverts', 0) < 4:
            continue
        items.append((str(key).encode('utf-8'),
                      np.ascontiguousarray(d['verts'], '<u2'),
                      np.ascontiguousarray(d['tris'],
                                           '<u2' if d['idx_bytes'] == 2 else '<u4'),
                      np.asarray(d['lo'], float), np.asarray(d['ext'], float),
                      int(d['idx_bytes'])))
    if not items:
        return 0
    with open(path, 'wb') as f:
        f.write(IMPLICIT_MAGIC)
        f.write(struct.pack('<I', len(items)))
        for kb, q, tr, lo, ext, ib in items:
            f.write(struct.pack('<B', len(kb)))
            f.write(kb)
            f.write(struct.pack('<3f3fIIB', *lo, *ext, len(q), len(tr), ib))
            f.write(q.tobytes(order='C'))
            f.write(tr.tobytes(order='C'))
    return len(items)


def read_implicit_bin(path):
    """读回 write_implicit_bin 写的文件（自检用）。"""
    import struct

    buf = open(path, 'rb').read()
    if not buf.startswith(IMPLICIT_MAGIC):
        raise ValueError('不是隐式网格文件')
    o = len(IMPLICIT_MAGIC)
    (n,) = struct.unpack_from('<I', buf, o)
    o += 4
    out = {}
    for _ in range(n):
        (kl,) = struct.unpack_from('<B', buf, o)
        o += 1
        key = buf[o:o + kl].decode('utf-8')
        o += kl
        lo = np.array(struct.unpack_from('<3f', buf, o))
        ext = np.array(struct.unpack_from('<3f', buf, o + 12))
        nv, nt, ib = struct.unpack_from('<IIB', buf, o + 24)
        o += 33
        q = np.frombuffer(buf, dtype='<u2', count=nv * 3, offset=o).reshape(-1, 3).copy()
        o += nv * 6
        tr = np.frombuffer(buf, dtype='<u2' if ib == 2 else '<u4',
                           count=nt * 3, offset=o).reshape(-1, 3).copy()
        o += nt * 3 * ib
        v = lo[None, :] + q.astype(np.float64) / 65535.0 * ext[None, :]
        out[key] = dict(verts=v, tris=tr, lo=lo, ext=ext,
                        payload=dict(lo=lo, ext=ext, verts=q, tris=tr,
                                     nverts=nv, ntris=nt, idx_bytes=ib))
    return out



def _frame_proj(m):
    """把 bool 体数据压成三个轴的 any 投影（每个轴一条一维 bool）。

    细径化的「内外判据」只用肺掩膜判左右轴与左右每侧的横向范围，全卷
    82MB 的 bool 体积在两个进程之间来回搬是纯浪费，投影只要几千字节。
    """
    a = np.asarray(m, dtype=bool)
    return (a.any(axis=(1, 2)), a.any(axis=(0, 2)), a.any(axis=(0, 1)))


def _lr_axis(m):
    """判断左右轴：投影后中间存在最大空档的那条轴（两肺之间是纵隔）。

    比「看根点离散方向」稳：TS 的肺动脉/静脉未必是左右两个连通域，
    根点可能落在同一棵树的两个大分支上，方向就判错了。
    """
    return _lr_axis_proj(_frame_proj(m))


def _lr_axis_proj(projs):
    """同 ``_lr_axis``，但直接吃三个轴的 any 投影（并行时省一次全卷扫描）。"""
    best, best_gap = 0, -1
    for a in range(3):
        proj = np.asarray(projs[a], dtype=bool)
        idx = np.where(proj)[0]
        if len(idx) < 8:
            continue
        p = proj[idx[0]:idx[-1] + 1]
        n = len(p)
        a0, a1 = int(n * 0.15), int(n * 0.85)
        run = 0
        for v in p[a0:a1]:
            run = 0 if v else run + 1
            if run > best_gap:
                best_gap, best = run, a
    return best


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
def _keep_alive_runs(alive_node, paths):
    """逐节点剪枝的连通性约束：一条分支两端都存活时，中间的死亡节点一律复活。

    为什么需要：血管是延续的，中段半径读数偶尔会掉到门槛以下（距离变换在分叉
    附近失真、骨架抖动）。逐节点剪枝会在这里切一刀，把下游整棵子树变成孤岛。
    实测某例动脉最大断块 132 点、断口 12mm，两侧半径都 >=1.0mm——明显是被剪断，
    不是真的变细。两端都活着说明这条分支本来上游到下游连通，中间的低读数更像
    测量噪声，所以整段保留。

    alive_node 为 bool 数组（就地修改），paths 为分支索引列表。返回复活点数。
    """
    n_fix = 0
    for _ in range(len(paths)):
        changed = False
        for q in paths:
            if len(q) < 3:
                continue
            if alive_node[q[0]] and alive_node[q[-1]]:
                dead = np.asarray(q)[~alive_node[q]]
                if len(dead):
                    alive_node[dead] = True
                    n_fix += len(dead)
                    changed = True
        if not changed:
            break
    return n_fix


def _reconnect_alive(adj, alive_node, r_raw, log=None, max_resurrect_ratio=0.35):
    """剪枝后的子树级连通约束：与主树脱开的存活块，沿原骨架最短路接回去。

    _keep_alive_runs 只管「一条分支内部」的断点；如果一整条分支被判死，它下游
    的整棵子树仍会脱开——那才是前端看到的大块"空中血管"（实测最大断块 132 点、
    断口 12mm）。这里换一种收尾方式：

      * 不以丢碎块为主，而是**优先保证连通**：找到主树（存活节点最多的连通域），
        从主树做多源 BFS，穿过死亡节点时的代价计为步数；每个脱开的存活块取
        「离主树最近」的那个节点，沿 BFS 父指针把中间的死节点复活。
      * 代价有上限：一次复活的死节点不超过存活节点的 max_resurrect_ratio，
        超了就放弃（说明这段本来就是漏标/断口，硬接等于造假）。

    复活的是「被误判的最短一段」，不是整条细枝，所以不会把剪枝效果抹掉。
    返回 (复活点数, 接入的块数)。
    """
    n = len(alive_node)
    if n == 0 or not alive_node.any():
        return 0, 0

    # 1) 存活节点连通域
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    idx = np.where(alive_node)[0]
    for i in idx:
        for j in adj[i]:
            if alive_node[j]:
                ra, rb = find(int(i)), find(int(j))
                if ra != rb:
                    parent[rb] = ra
    comp = {}
    for i in idx:
        comp.setdefault(find(int(i)), []).append(int(i))
    if len(comp) <= 1:
        return 0, 0

    # 2) 主树 = 节点最多（同规模取最粗）
    main_root = max(comp.items(),
                    key=lambda kv: (len(kv[1]), float(np.max(r_raw[kv[1]]))))[0]
    main_nodes = set(comp[main_root])

    # 3) 从主树做 BFS，穿过死亡节点的步数作为代价
    from collections import deque
    INF = 1 << 30
    dist = np.full(n, INF, dtype=np.int64)
    prev = np.full(n, -1, dtype=np.int64)
    dq = deque()
    for i in main_nodes:
        dist[i] = 0
        dq.append(i)
    while dq:
        u = dq.popleft()
        for v in adj[u]:
            dv = dist[u] + (0 if alive_node[v] else 1)   # 代价 = 路径上穿过的死节点数
            if dist[v] > dv:
                dist[v] = dv
                prev[v] = u
                dq.append(v)

    # 4) 每个脱开块接一次
    budget = int(max_resurrect_ratio * len(idx))
    used = 0
    n_fix = 0
    n_join = 0
    for root, nodes in comp.items():
        if root == main_root:
            continue
        cand = min(nodes, key=lambda i: (dist[i], -r_raw[i]))
        if dist[cand] >= INF:
            continue
        chain = []
        u = int(cand)
        while u >= 0 and dist[u] > 0:
            if not alive_node[u]:
                chain.append(u)
            u = int(prev[u])
        if used + len(chain) > budget:
            continue
        if chain:
            alive_node[chain] = True
            used += len(chain)
            n_fix += len(chain)
        n_join += 1
    if log and n_join:
        log('    子树连通：%d 块与主树脱开，沿最短路径复活 %d 个节点接回'
            % (n_join, n_fix))
    return n_fix, n_join


def refine_vessel_mask(mask, spacing, delta=None, frac=None, rmax=None,
                       rmin=None, step=None, origin=None, cut=None,
                       rtaper=None, frame=None, affine=None, log=print,
                       repair=True, frame_proj=None):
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
    if origin is not None:
        p['origin'] = str(origin).strip().lower()
    if cut is not None:
        p['cut'] = str(cut).strip().lower()
    if rtaper is not None:
        p['rtaper'] = float(rtaper)

    sp = np.asarray(spacing, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    # frame 只在「内外判据」里用来判左右轴，压成投影即可；这样并行时
    # 不必把全卷肺掩膜搬进子进程，串行路径的结果完全不变。
    if frame_proj is None and frame is not None and \
            tuple(np.asarray(frame).shape) == tuple(mask.shape):
        frame_proj = _frame_proj(frame)
    out = np.zeros(mask.shape, dtype=bool)
    if not mask.any():
        # 键必须跟正常返回一致：调用方会读 branches_total / voxels_in 打日志，
        # 只给两个键会让"血管掩膜为空"变成 KeyError，把整段细径化打断
        # （2026-11-17：批处理里空掩膜病例就栽在这）
        return out, {'voxels_in': 0, 'voxels_out': 0, 'mask_repair': None,
                     'branches_total': 0, 'branches_kept': 0,
                     'dropped_thin': 0, 'dropped_peripheral': 0, 'reconnected': 0,
                     'main_tree': None, 'connectivity': None,
                     'radius_median_mm': 0.0, 'radius_floor_mm': 0.0,
                     'radius_profile': None}

    # 掩膜修补（分割漏标造成的小断口）：必须发生在骨架化之前。
    # 骨架一旦断在断口处，后面所有环节（分支剪枝、半径估计、胶囊并集、
    # centerlines、implicit 网格）都会继承这个断口，只能靠桥接去补，
    # 而那时已经丢掉了「管子本来应该多粗」的信息。掩膜阶段补，断口两侧的
    # 局部半径还在，桥的粗细能跟着两端走。
    # 只补 <= bridge_gap_mm（默认 1.8mm，约 1 个体素）的缝，大断口只记不动。
    voxels_in_raw = int(mask.sum())
    repair_info = None
    if repair:
        try:
            from lung3d_mask_repair import repair_mask as _repair_mask
            mask, repair_info = _repair_mask(mask, sp, log=log)
        except Exception as e:      # 修补是增强项，失败不能挡住重建
            log('    掩膜修补跳过（%s），按原掩膜继续' % e)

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

    pw = (Psm + lo[None, :]) * sp[None, :]

    # 每个连通域的主干根点（最粗处），用于 hilum 判据、以及定位左右两侧
    roots = []
    for c in range(ncomp):
        sel = np.where(comp_id == c)[0]
        if len(sel) == 0:
            continue
        i_root = int(sel[np.argmax(r0[sel])])
        roots.append((c, i_root, float(r0[i_root])))

    mode = str(p.get('origin') or 'midline').strip().lower()

    if mode == 'hilum':
        # 旧判据：t = 距本连通域主干根点的三维距离 / 该域最远距离（保留备查）
        d_all = np.zeros(len(pts))
        d_ref = {}
        for c, i_root, _r in roots:
            sel = np.where(comp_id == c)[0]
            dc = np.linalg.norm(pw[sel] - pw[i_root][None, :], axis=1)
            d_all[sel] = dc
            d_ref[c] = max(1e-6, float(np.percentile(dc, 98)))
        t_node = np.zeros(len(pts))
        for i in range(len(pts)):
            t_node[i] = d_all[i] / d_ref[comp_id[i]]
        origin_desc = '肺门主干'
    else:
        # 新判据：以人体垂直中心线为原点，取**横向**距离（与上下位置无关）。
        # 中心线位置用左右两侧主干根点的中点估计：肺动脉/肺静脉左右各一丛，
        # 根点都贴着纵隔、左右对称，中点几乎就是体中线。
        # 横向轴取根点离散程度最大的那条轴，避免依赖扫描体位/affine 约定。
        if frame_proj is not None and tuple(len(p) for p in frame_proj) == tuple(mask.shape):
            # 有肺掩膜就用它定中线与每侧范围——最稳：两肺之间的纵隔是无掩膜空档，
            # 左右轴据此判断，比「看根点离散方向」可靠（TS 的血管未必是左右两个
            # 连通域，根点可能落在同一棵树的两个大分支上）。
            ax = _lr_axis_proj(frame_proj)
            keep_all = np.asarray(frame_proj[ax], dtype=bool)
            fi = np.where(keep_all)[0]
            c_mid = 0.5 * (int(fi.min()) + int(fi.max())) * float(sp[ax])
            side = pw[:, ax] >= c_mid
            lat_all = np.abs(np.arange(mask.shape[ax]) * float(sp[ax]) - c_mid)
            side_all = np.arange(mask.shape[ax]) * float(sp[ax]) >= c_mid
        elif len(roots) >= 2:
            two = sorted(roots, key=lambda z: -z[2])[:2]
            rr = np.array([pw[two[0][1]], pw[two[1][1]]])
            ax = int(np.argmax(rr.max(0) - rr.min(0)))
            c_mid = 0.5 * (rr[0][ax] + rr[1][ax])
            side = pw[:, ax] >= c_mid
            lat_all, side_all, keep_all = None, None, None
        else:
            ax = 0
            c_mid = 0.5 * float(mask.shape[ax]) * float(sp[ax])
            side = pw[:, ax] >= c_mid
            lat_all, side_all, keep_all = None, None, None

        t_node = np.zeros(len(pts))
        if lat_all is not None:
            for s in (True, False):
                sel = np.where(side_all == s)[0]
                sel = sel[keep_all[sel]]
                if len(sel) < 8:
                    continue
                lo_q = float(np.percentile(lat_all[sel], 2))
                hi_q = float(np.percentile(lat_all[sel], 98))
                rng = max(1e-6, hi_q - lo_q)
                sub_sel = np.where(side == s)[0]
                if len(sub_sel) == 0:
                    continue
                t_node[sub_sel] = np.clip(
                    (np.abs(pw[sub_sel, ax] - c_mid) - lo_q) / rng, 0.0, 1.0)
        else:
            lat = np.abs(pw[:, ax] - c_mid)
            for s in (True, False):
                sel = np.where(side == s)[0]
                if len(sel) < 8:
                    continue
                lo_q = float(np.percentile(lat[sel], 2))
                hi_q = float(np.percentile(lat[sel], 98))
                rng = max(1e-6, hi_q - lo_q)
                t_node[sel] = np.clip((lat[sel] - lo_q) / rng, 0.0, 1.0)
        origin_desc = '体中线（横向，轴%d）' % ax

    # 每条分支的「实测半径」：用**未削薄**的半径做判据，这样 rmin/rmax 就是
    # 医生说的真实管径（2mm/3mm），不会被 delta 削薄量带偏。中位数代表整段。
    r_raw_sm = _graph_smooth(np.maximum(r_raw, 0.0), M, 120, keep=0.5)
    r_meas = np.array([float(np.median(r_raw_sm[q])) for q in paths])

    # 判据：内 1/frac 只要求 rmin，外 2/frac 要求 rmax（台阶，不渐变）。
    # 用台阶而不是线性抬升：实测线性抬升在肺内几乎永远到不了满值，剪枝形同失效。
    # 外周门槛不得低于内侧：GUI 只传 vessel_rmin（默认最小直径 3mm → rmin=1.5）
    # 而不传 vessel_rmax（默认 1.0）时，判据会倒挂成「内侧要 1.5、外周只要 1.0」：
    # 靠近肺门、半径 1.0~1.5mm 的过渡段被整段删掉，外周 ≥1.0 的分支反而全留，
    # 于是大片「断在中段、远端悬空」的碎块。这里强制 rmax >= rmin。
    eff_rmin = float(p['rmin'])
    eff_rmax = max(float(p['rmax']), eff_rmin)
    if abs(eff_rmax - float(p['rmax'])) > 1e-9:
        log('    [WARN] rmax=%.2f < rmin=%.2f（阈值倒挂），按外周 %.2f 处理'
            % (float(p['rmax']), eff_rmin, eff_rmax))
    req_node = np.where(t_node > p['frac'], eff_rmax, eff_rmin)
    req = np.array([eff_rmax if float(np.median(t_node[q])) > p['frac'] else eff_rmin
                    for q in paths])
    log('    内外判据原点：%s，内 1/%.2g 门槛，t 中位 %.2f'
        % (origin_desc, 1.0 / max(1e-6, p['frac']), float(np.median(t_node))))

    cut_mode = str(p.get('cut') or 'node').strip().lower()
    n_fix = 0
    if cut_mode == 'branch':
        # 旧行为：按整条分支的中位半径判生死。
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
        if not any(flags):
            log('    所有分支都被判为过细，保留原掩膜')
            return mask.copy(), {'voxels_in': int(mask.sum()),
                                 'voxels_out': int(mask.sum())}
        paths2 = _rechain(paths, flags, len(pts))
    else:
        # 新行为（默认）：逐节点判生死。
        # 血管沿程是**渐细**的，按整条分支的中位数判生死会让一整条分支在中途
        # 突然消失，看上去像血管被凭空咬掉一段（用户 2026-10-25 反馈「删减的
        # 位置不太对」）。逐节点比较后，切断点落在管径真正降到门槛的位置，
        # 符合解剖上的渐细，且远端会自然收成锥形而不是断口。
        alive_node = r_raw_sm >= req_node
        n_fix = _keep_alive_runs(alive_node, paths)
        if n_fix and log:
            log('    连通性约束：%d 个中间节点读数低于门槛但两端存活，已整段保留'
                '（避免把主干剪断）' % n_fix)
        # 分支级：与主树脱开的整棵子树沿最短路接回（先保连通，再谈剪枝）
        n_fix2, n_join = _reconnect_alive(adj, alive_node, r_raw_sm, log=log)
        n_fix += n_fix2
        adj2 = [[] for _ in range(len(pts))]
        for q in paths:
            for a, b in zip(q[:-1], q[1:]):
                if alive_node[a] and alive_node[b]:
                    adj2[a].append(b)
                    adj2[b].append(a)
        deg2 = np.array([len(x) for x in adj2])
        paths2 = _extract_paths(adj2, deg2)
        alive = [bool(np.mean(alive_node[q]) > 0.5) for q in paths]
        if not paths2:
            log('    所有节点都被判为过细，保留原掩膜')
            return mask.copy(), {'voxels_in': int(mask.sum()),
                                 'voxels_out': int(mask.sum())}

    # 剪枝完只留与主干连通的子树：脱开的悬空块留在中心线里会变成空中的碎块
    paths2, tree_info = _keep_main_tree_paths(paths2, r_raw_sm, len(pts), log=log)
    if not paths2:
        log('    主干过滤后无保留分支，保留原掩膜')
        return mask.copy(), {'voxels_in': int(voxels_in_raw),
                             'voxels_out': int(mask.sum())}

    n_thin = int(sum(1 for i in range(len(paths)) if not alive[i] and req[i] <= p['rmin']))
    n_far = int(sum(1 for i in range(len(paths)) if not alive[i] and req[i] > p['rmin']))

    # 半径沿程单调渐细：血管只会越分越细，任何「下游比上游粗」都是分叉处距离
    # 变换的读数偏大。单调化之后再抹平，节点处就不会出现粗细台阶。
    pts_mm_all = (Psm + lo[None, :]) * sp[None, :]
    r_mask, r_disp, r_meta = _radius_profile(
        r, paths2, pts_mm_all, sp,
        taper=float(p.get('rtaper') if p.get('rtaper') is not None else 0.12),
        floor=r_floor, log=log)

    P, Rb = _collect_balls(paths2, Psm, r_mask, sp, p['step'])
    sdf = _balls_sdf(P, Rb, sp, sub.shape)

    cap = sdf < 0
    # 兜底：把重采样后的骨架点本身也标为实心，保证体素层面不会断成一颗颗珠子
    if len(P):
        pc = np.clip(np.round(P).astype(int), 1, np.array(sub.shape) - 2)
        cap[pc[:, 0], pc[:, 1], pc[:, 2]] = True
    lbl, ncc = ndi.label(cap)

    comp_report = dict(voxel_components=int(ncc), kept=1, removed=0,
                       largest_share=1.0, removed_voxels=0)
    if ncc > 1:
        sizes = ndi.sum(cap, lbl, range(1, ncc + 1))
        keep = [i + 1 for i, s in enumerate(sizes) if s >= sizes.max() * 0.02]
        for i in range(1, ncc + 1):
            if i not in keep:
                sdf[lbl == i] = 1e3
        removed_vox = int(sum(s for i, s in enumerate(sizes, 1) if i not in keep))
        comp_report = dict(voxel_components=int(ncc), kept=len(keep),
                           removed=int(ncc - len(keep)),
                           largest_share=round(float(sizes.max()) / max(1.0, float(cap.sum())), 4),
                           removed_voxels=removed_vox)
        if log:
            log('    [WARN] 掩膜体素连通块 %d 个：最大块占 %.1f%%，剔除 %d 个'
                '<2%% 的碎块（%d 体素）'
                % (ncc, 100.0 * sizes.max() / max(1.0, float(cap.sum())),
                   int(ncc - len(keep)), removed_vox))

    out[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = sdf < 0

    # 顺带把扫掠用的中心线打包出去：前端据此直接生成圆柱/圆台（方案 A）。
    # 传输量约 100~200 KB，替代 3~6 MB 的三角网格。
    cl = None
    if p.get('emit_centerlines', True):
        try:
            pts_mm = pts_mm_all
            if affine is not None:
                pts_mm = to_world(pts_mm, affine)
            cl = centerline_payload(paths2, pts_mm, r_disp)
        except Exception:
            cl = None
    info = {
        'voxels_in': voxels_in_raw,
        'voxels_out': int(out.sum()),
        'mask_repair': repair_info,
        'branches_total': len(paths),
        'branches_kept': int(sum(alive)),
        'dropped_thin': int(n_thin),
        'dropped_peripheral': int(n_far),
        'reconnected': int(n_fix),
        'main_tree': tree_info,
        'connectivity': comp_report,
        'radius_median_mm': round(float(np.median(r)), 3),
        'radius_floor_mm': round(float(r_floor), 3),
        'radius_profile': r_meta,
        'params': {**{k: p[k] for k in ('delta', 'frac', 'rmax', 'rmin', 'step', 'origin', 'cut')},
                   'r_floor': round(float(r_floor), 3),
                   'rtaper': float(p.get('rtaper') if p.get('rtaper') is not None else 0.12)},
    }
    if cl is not None:
        info['centerlines'] = cl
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
                    case='', label_ids=None, include_absent=True, roles=None,
                    extra_defs=None):
    """生成标签元数据 dict（含结构名称、颜色、体积、处理角色）

    输出同时满足两套读取方：
      * structures[]  —— 新版后端 lung3d_api.py 的标注配置格式
        （schema = lung3d.labels/1，按 label / key / name / color / role 解析，
          key 要与后端拆标签时生成的键一致，否则名字会退化成「结构 N」）
      * labels[]      —— 桌面旧版脚本、labels.csv 等仍在用的同内容副本

    roles: {标签id: 'vessel'|'wall'|''}，role=vessel 时后端会按管径再剪一次细支，
    已经做过骨架细径化的掩膜不要再标 vessel，否则细端会被二次剪断。

    extra_defs: 固定表之外的结构定义，用于逐病灶结节这类名字随病例变化的条目。
    每项 {id, key, name, color:[r,g,b](0~1 浮点), role}；同一 id 已在
    LABEL_DEF_FULL 里时以固定表为准。
    """
    ids = label_ids or tuple(range(1, 12))
    roles = roles or {}
    sp = np.linalg.norm(np.asarray(affine)[:3, :3], axis=0)
    vv = float(np.prod(sp) / 1000.0)
    labels = []
    fixed_ids = set()
    for lid, key, cn, en, col, al, role in LABEL_DEF_FULL:
        fixed_ids.add(lid)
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
    # 动态结构（逐病灶结节）：名称带直径，只能运行时生成
    for d in (extra_defs or []):
        try:
            lid = int(d["id"])
        except (KeyError, TypeError, ValueError):
            continue
        if lid in fixed_ids:
            continue
        included = lid in ids
        if not included and not include_absent:
            continue
        col = [float(c) for c in (d.get("color") or [1.0, 0.82, 0.16])][:3]
        col255 = [int(round(min(1.0, max(0.0, c)) * 255)) for c in col]
        nm = d.get("name") or d.get("key") or ("结构 %d" % lid)
        n = int((combined == lid).sum())
        labels.append({
            'id': lid, 'label': lid, 'key': d.get("key") or ("label_%d" % lid),
            'name': nm, 'name_cn': nm, 'name_en': d.get("name_en", ""),
            'color': [round(c, 4) for c in col],
            'color255': col255, 'alpha': float(d.get("alpha", 1.0)),
            'role': d.get("role", ""),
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

