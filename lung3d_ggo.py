"""磨玻璃结节（GGO）检测通道。

为什么需要独立通道
------------------
主检测器 `monai_nodule` 是 LUNA16 系 3D RetinaNet，训练集以实性结节为主。
纯磨玻璃结节（HU 约 -750~-300）与正常肺实质密度大面积重叠、边界模糊，
在它的特征图上响应极弱：实测一例，肺内最高分只有 0.135，
而判定阈值是 0.3，于是报告里表现为"无结节"。

本模块不依赖训练数据，直接在 CT 上做尺度空间形态学检测：

1. 多尺度 DoG（归一化 LoG 近似）：在 5~22 mm 六个尺度上找
   "比周围肺实质亮"的团块，各向异性体素按物理间距换算 sigma
2. Hessian 球形度：三个主曲率同号且量级相近才算球状，
   排除管状结构（血管断面、支气管壁）与平面结构（叶间裂、胸膜）
3. 肺野 / 血管 / 气管掩膜约束，去掉体壁、纵隔、床板
4. 环带对比度 + HU 区间 + 实性核心检查，区分纯磨玻璃与部分实性

输出坐标是世界坐标 (mm, RAS)，与主检测器一致，可直接投影到任意网格。

环境变量（均可选）
------------------
GGO_ENABLE=0            关闭该通道
GGO_MIN_MM / GGO_MAX_MM 检测直径范围，默认 5 / 22
GGO_MIN_CONTRAST_HU     中心相对环带的最小对比度，默认 60
GGO_MIN_SPHERICITY      Hessian 球形度下限，默认 0.40
GGO_MAX_ITEMS           最多输出候选数，默认 8
GGO_MIN_P75_HU          磨玻璃成分 p75 下限，低于此值判"不像病灶"并丢弃；
                        默认 -1000（即不启用，只写报告）
GGO_FAINT=1             打开"淡磨玻璃"补充通道：大尺度代表被拒时回退到同组
                        其他尺度，并对 ≥8mm、圆度 ≥0.55 的低球形度病灶放行。
                        默认关（打开后候选数翻 2~3 倍，需先人工复核）
GGO_MAX_ITEMS_FAINT     敏感模式下的候选上限，默认 20（常规模式是 8）。
                        两个通道共用 max_items 会把原有小结节挤掉，故单独一档。
"""

from __future__ import annotations

import os
import time

import numpy as np

ISO_SPACING = 1.0          # 尺度空间在 1mm 各向同性网格上进行
_SCALES = 6                # DoG 尺度数
_RING_IN, _RING_OUT = 1.5, 2.2   # 环带半径（相对病灶半径）


def _env_float(name, default):
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return float(default)
    try:
        return float(raw)
    except (TypeError, ValueError):
        return float(default)


def _load_hu(path):
    """读 NIfTI 并统一成 HU float32（未应用 RescaleIntercept 的原始值自动 -1024）。"""
    import nibabel as nib

    img = nib.load(str(path))
    data = np.asanyarray(img.dataobj)
    if data.ndim == 4:
        data = data[..., 0]
    if (data.dtype.kind in ("u", "i") and data.size
            and int(data.min()) >= 0 and int(data.max()) <= 4095):
        data = data.astype(np.int16) - 1024
    return img, np.ascontiguousarray(data, dtype=np.float32)


def _load_mask(path, shape):
    """读一个掩膜；形状不符（网格不同）时丢弃，避免错位。"""
    import nibabel as nib

    try:
        m = np.asanyarray(nib.load(str(path)).dataobj)
    except Exception:
        return None
    if m.ndim == 4:
        m = m[..., 0]
    if m.shape != shape:
        return None
    return m > 0.5


def _bbox(mask, pad):
    """掩膜的包围盒（各轴外扩 pad 体素），空掩膜返回 None。"""
    slices = []
    for ax in range(3):
        others = tuple(a for a in range(3) if a != ax)
        pos = np.flatnonzero(mask.any(axis=others))
        if pos.size == 0:
            return None
        slices.append(slice(max(0, int(pos[0]) - pad),
                            min(mask.shape[ax], int(pos[-1]) + pad + 1)))
    return tuple(slices)


def _resample_factors(shape, spacing, target=ISO_SPACING):
    """各轴重采样比（输出体素数 / 输入体素数），保持总覆盖范围不变。"""
    factors = np.asarray(spacing, float) / target
    real = [max(1, int(round(n * f))) / n for n, f in zip(shape, factors)]
    return np.asarray(real, float)


def _hessian_sphericity(vol, center, radius_mm, spacing_iso):
    """在候选中心求 Hessian，返回 (球形度, 最大特征值符号)。

    球形度 = |λ_min| / |λ_max|（升序特征值），球状≈1，管状≈0。
    亮斑要求三个特征值同为负（最大特征值 λ_max < 0）。
    """
    from scipy.ndimage import gaussian_filter

    s = float(np.mean(spacing_iso))
    reach = max(radius_mm, 2.5) * 1.8 / s
    pad = int(np.ceil(reach)) + 2
    lo = [max(0, int(round(center[i])) - pad) for i in range(3)]
    hi = [min(vol.shape[i], int(round(center[i])) + pad + 1) for i in range(3)]
    patch = vol[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    if min(patch.shape) < 5:
        return 0.0, 1.0
    pc = tuple(int(round(center[i])) - lo[i] for i in range(3))

    sig = max(radius_mm / np.sqrt(3.0), 0.9) / s
    hess = np.zeros((3, 3), float)
    for a in range(3):
        for b in range(a, 3):
            order = [0, 0, 0]
            order[a] += 1
            order[b] += 1
            d = gaussian_filter(patch.astype(np.float32), sig, order=order, mode="nearest")
            hess[a, b] = hess[b, a] = float(d[pc])
    ev = np.linalg.eigvalsh(hess)          # 升序 λ0 <= λ1 <= λ2
    if abs(ev[0]) < 1e-9:
        return 0.0, float(ev[2])
    return float(abs(ev[2]) / abs(ev[0])), float(ev[2])


def _ball_stats(vol, center, r_inner, r_outer, spacing_iso, lung=None):
    """中心球与环带的统计量：返回 (均值, 环带均值, 中心 p85, 体素数, 环带肺内占比)。

    `lung` 给了就只在肺野体素上统计。这一步是必需的：`vol` 里肺野外被压成了
    -1000，贴膈面/贴胸壁的候选其环带有一半以上落在填充区，对比度会凭空多出
    几十上百 HU —— 2026-11-17 的 20 mm 假结节就是这么过的闸（报告 117.5，
    只用肺内体素是 65）。统计值只代表"病灶 vs 周围肺"，就该只用肺内体素算。
    """
    s = float(np.mean(spacing_iso))
    pad = int(np.ceil(r_outer / s)) + 2
    lo = [max(0, int(round(center[i])) - pad) for i in range(3)]
    hi = [min(vol.shape[i], int(round(center[i])) + pad + 1) for i in range(3)]
    sub = vol[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    if sub.size == 0:
        return 0.0, 0.0, 0.0, 0, 0.0
    cc = np.array([int(round(center[i])) - lo[i] for i in range(3)], float)
    grid = np.indices(sub.shape, dtype=np.float32)
    dist = np.sqrt(((grid - cc[:, None, None, None]) ** 2).sum(axis=0)) * s
    inner = dist <= (r_inner / 2.0)
    ring_all = (dist >= r_inner) & (dist <= r_outer)
    if lung is not None:
        lsub = lung[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        inner = inner & lsub
        ring = ring_all & lsub
    else:
        ring = ring_all
    n_ring_all = int(ring_all.sum())
    ring_in_frac = float(ring.sum()) / n_ring_all if n_ring_all else 0.0
    n_in = int(inner.sum())
    if n_in < 4:
        return 0.0, 0.0, 0.0, n_in, ring_in_frac
    vals = sub[inner]
    mean_in = float(vals.mean())
    mean_ring = float(sub[ring].mean()) if ring.any() else -1000.0
    return mean_in, mean_ring, float(np.percentile(vals, 85)), n_in, ring_in_frac



def _vessel_crossing(vol, center, d_mm, spacing, blood_hu=-50.0):
    """判定候选中心是不是一根血管断面（血密度成细线，而不是一团）。

    2026-11-16 加。此前只有 `core_p85 - mean_in`（内部均匀度）一道判据，而一条
    1mm 血管断面落进 3~5mm 的球里时核心亮度被稀释，这个差值被压到 150 HU 左右，
    刚好从 170 HU 门槛下面钻过去——线上出现过「左下肺 3.2mm 纯磨玻璃」其实是
    肺静脉小分支。

    血管断面与真磨玻璃的差别不在"亮不亮"，在**形状**：
    血密度体素只占极小一块，且在层间连成一根细线（横断面 1~2 体素、纵向连续
    2mm 以上），球里其余部分仍是正常肺；而纯磨玻璃是一整片雾（-800~-350 HU），
    实性结节是一团（每层几十个体素，横向厚度和纵向跨度相当）。

    只对小病灶判（<= 5mm）：大块磨玻璃里必然有血管穿行，拿这个判据会误杀。

    返回 (是否血管断面, 指标 dict)，指标写进日志与报告，便于复核。
    """
    sp = np.asarray(spacing, float)
    info = {"blood_voxels": 0, "thick_mm": 0.0, "span_mm": 0.0,
            "ratio": 0.0, "fog_frac": 0.0, "slice_counts": []}
    if d_mm > 5.0 + 1e-6:
        return False, info
    r_mm = max(d_mm / 2.0, 2.0)
    pad = [int(np.ceil(r_mm / sp[i])) + 1 for i in range(3)]
    lo = [max(0, int(round(center[i])) - pad[i]) for i in range(3)]
    hi = [min(vol.shape[i], int(round(center[i])) + pad[i] + 1) for i in range(3)]
    patch = vol[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    if patch.size == 0:
        return False, info
    cc = np.array([float(center[i]) - lo[i] for i in range(3)])
    grid = np.indices(patch.shape, dtype=np.float32)
    dist = np.sqrt((((grid - cc[:, None, None, None]) *
                     np.asarray(sp, np.float32)[:, None, None, None]) ** 2).sum(axis=0))
    inner = dist <= r_mm
    vals = patch[inner]
    if vals.size < 4:
        return False, info
    info["fog_frac"] = round(float(((vals >= -800.0) & (vals <= -350.0)).mean()), 3)
    blood = (patch >= float(blood_hu)) & inner
    n = int(blood.sum())
    info["blood_voxels"] = n
    if n < 2:
        return False, info
    per_slice = blood.sum(axis=(0, 1))          # 轴位（第 3 轴）逐层计数
    info["slice_counts"] = per_slice.tolist()
    s = float(np.mean(sp))
    area_max = float(per_slice.max())
    thick = 2.0 * float(np.sqrt(max(area_max, 1.0) * s * s / np.pi))
    zs = np.nonzero(per_slice)[0]
    span = float((zs.max() - zs.min() + 1) * sp[2]) if zs.size else 0.0
    ratio = span / thick if thick > 0 else 0.0
    info.update({"thick_mm": round(thick, 2), "span_mm": round(span, 2),
                 "ratio": round(ratio, 2)})
    suspect = (info["fog_frac"] <= 0.50 and thick <= 1.5 and span >= 2.0 and ratio >= 2.5)
    return bool(suspect), info


def _refine_diameter(vol, center, d_mm, contrast, ring_hu, spacing_iso):
    """用 50% 对比等值面重测直径。

    DoG 的尺度是几何级数采样出来的名义值（5/6.9/9.6/13.2/18.3/22），
    落在两档之间的病灶会被向上取整（12mm 报成 16.4mm）。这里以中心为种子，
    取"相对环带密度升高达一半"的连通体，按体积换算等效直径，更贴近病灶边界。
    失败时退回名义直径。
    """
    from scipy import ndimage

    s = float(np.mean(spacing_iso))
    r = max(d_mm / 2.0, 3.0)
    pad = int(np.ceil(r * 1.4 / s)) + 2
    lo = [max(0, int(round(center[i])) - pad) for i in range(3)]
    hi = [min(vol.shape[i], int(round(center[i])) + pad + 1) for i in range(3)]
    patch = vol[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    if patch.size == 0:
        return d_mm
    cc = np.array([int(round(center[i])) - lo[i] for i in range(3)], float)
    grid = np.indices(patch.shape, dtype=np.float32)
    dist = np.sqrt(((grid - cc[:, None, None, None]) ** 2).sum(axis=0)) * s
    half = (patch - ring_hu) >= 0.5 * contrast
    half &= dist <= max(r * 1.25, 4.0)
    if not half.any():
        return d_mm
    lab, n = ndimage.label(half)
    seed = int(lab[int(round(cc[0])), int(round(cc[1])), int(round(cc[2]))])
    if seed == 0:
        # 中心点落在等值面外：取与中心最近的那个连通体
        best, bestd = 0, 1e9
        for c in range(1, n + 1):
            d = float(dist[lab == c].min())
            if d < bestd:
                best, bestd = c, d
        seed = best
    if seed == 0:
        return d_mm
    nv = int((lab == seed).sum())
    dm = 2 * (nv * s ** 3 / (4 / 3 * np.pi)) ** (1 / 3)
    if dm < 2.0 or dm > d_mm * 2.0:
        return d_mm
    return dm


def _core_shape(vol, center, radius_mm, spacing, lung=None, thr_hu=-450.0, min_vox=10):
    """量病灶内部「高密度成分」的三维形状：圆团 还是 条索/片状。

    2026-12-03 加。临床读片给出的判据比密度均值可靠：同样是 14~17mm 的磨玻璃，
    球内那团更密的成分如果**大致呈圆形**，倾向高危；如果**呈条索状/片状**，
    多是纤维条索（良性）。XX 那例就是这么分的——右下叶 14.2mm 核心
    近圆（已证实癌变），右上叶 16.6mm 核心是条索（判良性）。两个都要标记，
    绝不能因为"球内比球外暗"删掉：空泡型磨玻璃的中心本来就是气。

    阈值取 -450 HU（真正的高密度端），在 -500~-400 之间结论稳定；取在雾体水平
    （如球内 p95）反而会把整个磨玻璃包络当成"核心"，ID1/ID2 的圆度会反过来。
    必须在**原始分辨率**上算：1mm 网格上这团核心只剩十几个体素，圆度不可信。

    圆度 = sqrt(λ3/λ1)（三主轴按物理 mm 做 PCA）：
        ≥0.25 圆团   ≤0.15 条索/片状   中间为不规则
    实测 ID1（条索）0.07~0.08、ID2（圆）0.38~0.39，余量很大。

    只做描述、不参与过滤：字段进报告供复核，检出与否仍由原有判据决定。
    """
    from scipy import ndimage

    sp = np.asarray(spacing, float)
    pad = [int(np.ceil(radius_mm / sp[a])) + 2 for a in range(3)]
    lo = [max(0, int(round(center[i])) - pad[i]) for i in range(3)]
    hi = [min(vol.shape[i], int(round(center[i])) + pad[i] + 1) for i in range(3)]
    patch = vol[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    if patch.size == 0:
        return None
    cc = np.array([int(round(center[i])) - lo[i] for i in range(3)], float)
    grid = np.indices(patch.shape, dtype=np.float32)
    dist = np.sqrt((((grid - cc[:, None, None, None]) * sp[:, None, None, None]) ** 2).sum(axis=0))
    ball = dist <= radius_mm
    if lung is not None:
        ball &= lung[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    n_ball = int(ball.sum())
    if n_ball < 40:
        return None

    core = ball & (patch >= thr_hu)
    lab, n = ndimage.label(core, structure=np.ones((3, 3, 3)))
    if n == 0:
        return None
    sz = np.bincount(lab.ravel())[1:]
    k = int(np.argmax(sz)) + 1
    if sz[k - 1] < min_vox:
        return None
    idx = np.argwhere(lab == k).astype(float)
    vol_mm3 = float(len(idx) * np.prod(sp))
    if vol_mm3 > 0.5 * n_ball * float(np.prod(sp)):
        # 阈值没把"核心"和"整团雾"分开，形状没有意义
        return None

    pts = (idx - cc) * sp[None, :]
    cen = pts.mean(axis=0)
    pts = pts - cen
    cov = pts.T @ pts / max(1, len(pts) - 1)
    w, _ = np.linalg.eigh(cov)
    w = np.clip(w, 1e-6, None)[::-1]
    axes = 2.0 * np.sqrt(w) * 1.73
    roundness = float(np.sqrt(w[2] / w[0]))
    if roundness >= 0.25:
        tag = "round"
    elif roundness <= 0.15:
        tag = "linear"
    else:
        tag = "mixed"
    return {
        "thr_hu": round(float(thr_hu), 1),
        "n_vox": int(len(idx)),
        "vol_mm3": round(vol_mm3, 1),
        "axes_mm": [round(float(a), 1) for a in axes],
        "elongation": round(float(np.sqrt(w[0] / w[2])), 2),
        "roundness": round(roundness, 2),
        "shape": tag,
        "n_blocks": int(n),
        "offset_mm": round(float(np.linalg.norm(cen)), 1),
    }


def _ggo_density(vol, center, radius_mm, spacing, lung=None,
                 delta_hu=150.0, min_vox=8):
    """磨玻璃成分的 CT 值——判"这团淡影到底有没有肉样密度"。

    2026-12-03 临床给的第二条判据：真病灶的磨玻璃成分 CT 值 > -600 HU，
    一般要到 -500 HU 以上；整团都压在 -600 以下的"淡影"多是纯空气腔、
    部分容积或肺边界台阶。

    为什么不能直接取球内中位数：报告球是 DoG 尺度球，往往比实际雾大得多
    （XX 的 16.6mm 球里 80% 是 -900 的正常肺，球内中位数被拖到
    -730，两条真病灶都过不了 -600，其中一条还是已证实的癌）。所以先按
    "比局部肺基线高 `delta_hu`"取出**病灶本体**（离球心最近的连通块），
    再报它的分位数。

    取 p75 作判定值：空泡型磨玻璃的中心是气，中位数天生被洞拉低；p75 落在
    壁上，均匀磨玻璃的 p75 又约等于中位数，两头都不吃亏。
    实测 ID1（条索，良性）-521、ID2（空泡，癌）-372、ID3（空气假病灶）-670。

    只做描述、不参与过滤（和 `_core_shape` 一样）：字段进报告，删不删由人定。
    """
    from scipy import ndimage

    sp = np.asarray(spacing, float)
    pad = [int(np.ceil(radius_mm / sp[a])) + 3 for a in range(3)]
    lo = [max(0, int(round(center[i])) - pad[i]) for i in range(3)]
    hi = [min(vol.shape[i], int(round(center[i])) + pad[i] + 1) for i in range(3)]
    patch = vol[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    if patch.size == 0:
        return None
    cc = np.array([int(round(center[i])) - lo[i] for i in range(3)], float)
    grid = np.indices(patch.shape, dtype=np.float32)
    dist = np.sqrt((((grid - cc[:, None, None, None]) * sp[:, None, None, None]) ** 2).sum(axis=0))

    ring = (dist >= radius_mm) & (dist <= radius_mm * 1.8)
    if lung is not None:
        ring &= lung[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    if int(ring.sum()) < 20:
        return None
    base = float(np.median(patch[ring]))

    ball = dist <= radius_mm
    if lung is not None:
        lsub = lung[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        # 肺野掩膜在实性病灶处会留洞（`build_lung_field` 只认空气），
        # 球心附近的高密度体素要补回来，否则核心被挖掉、整团偏暗
        ball &= lsub | ((dist <= 0.7 * radius_mm) & (patch >= -300.0))
    mask = ball & (patch > base + float(delta_hu))
    lab, n = ndimage.label(mask, structure=np.ones((3, 3, 3)))
    if n == 0:
        return {"base_hu": round(base, 1), "n_vox": 0, "tag": "air"}
    best, bd = None, 1e9
    for k in range(1, n + 1):
        idx = np.argwhere(lab == k)
        if len(idx) < min_vox:
            continue
        d = float(np.linalg.norm(idx.mean(axis=0) - cc))
        if d < bd:
            best, bd = k, d
    if best is None:
        return {"base_hu": round(base, 1), "n_vox": 0, "tag": "air"}

    v = patch[lab == best]
    p25, p50, p75, p90 = (float(x) for x in np.percentile(v, [25, 50, 75, 90]))
    if p75 >= -500.0:
        tag = "dense"          # 典型磨玻璃密度
    elif p75 >= -600.0:
        tag = "faint"          # 淡磨玻璃，但达到 -600
    else:
        tag = "air"            # 整团都淡于 -600，不像真病灶
    return {
        "base_hu": round(base, 1),
        "n_vox": int(v.size),
        "vol_mm3": round(float(v.size * np.prod(sp)), 1),
        "p25_hu": round(p25, 0),
        "p50_hu": round(p50, 0),
        "p75_hu": round(p75, 0),
        "p90_hu": round(p90, 0),
        "frac_gt600": round(float((v > -600).mean()), 2),
        "frac_gt500": round(float((v > -500).mean()), 2),
        "solid_frac": round(float((v >= -300).mean()), 2),
        "tag": tag,
    }


def _mask_shape(vol, center, radius_mm, spacing, lung=None,
                delta_hu=100.0, min_vox=30):
    """按「局部肺基线 + delta」取出的那团实体，量它的等效直径与三维圆度。

    为什么需要它：`_hessian_sphericity` 是单点二阶导，对**淡**磨玻璃不稳——
    噪声把 λ3/λ1 压到 0.3 左右，明明是个 12×12×10mm 的圆团也会被 0.40 的门槛
    挡掉（2026-12-03 XX 左肺下叶背段 11mm 淡磨玻璃）。而这团实体本身
    的 PCA 圆度是 0.70，与管状（血管断面）、片状（叶间裂）分得很开。

    delta 取 100 HU 而不是密度判据用的 150：淡磨玻璃的雾体只比肺高 100~200，
    取 150 会把边界削掉一大圈，等效直径偏小一半。
    """
    from scipy import ndimage

    sp = np.asarray(spacing, float)
    pad = [int(np.ceil(radius_mm / sp[a])) + 2 for a in range(3)]
    lo = [max(0, int(round(center[i])) - pad[i]) for i in range(3)]
    hi = [min(vol.shape[i], int(round(center[i])) + pad[i] + 1) for i in range(3)]
    patch = vol[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    if patch.size == 0:
        return None
    cc = np.array([int(round(center[i])) - lo[i] for i in range(3)], float)
    grid = np.indices(patch.shape, dtype=np.float32)
    dist = np.sqrt((((grid - cc[:, None, None, None]) * sp[:, None, None, None]) ** 2).sum(axis=0))
    ring = (dist >= radius_mm) & (dist <= radius_mm * 1.8)
    if lung is not None:
        ring &= lung[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    if int(ring.sum()) < 20:
        return None
    base = float(np.median(patch[ring]))
    mask = (dist <= radius_mm) & (patch > base + float(delta_hu))
    lab, n = ndimage.label(mask, structure=np.ones((3, 3, 3)))
    if n == 0:
        return None
    best, bd = None, 1e9
    for k in range(1, n + 1):
        idx = np.argwhere(lab == k)
        if len(idx) < min_vox:
            continue
        d = float(np.linalg.norm(idx.mean(axis=0) - cc))
        if d < bd:
            best, bd = k, d
    if best is None:
        return None
    idx = np.argwhere(lab == best).astype(float)
    vol_mm3 = float(len(idx) * np.prod(sp))
    pts = (idx - cc) * sp[None, :]
    pts = pts - pts.mean(axis=0)
    w, _ = np.linalg.eigh(pts.T @ pts / max(1, len(pts) - 1))
    w = np.clip(w, 1e-6, None)[::-1]
    return {
        "base_hu": round(base, 1),
        "n_vox": int(len(idx)),
        "vol_mm3": round(vol_mm3, 1),
        "equiv_d_mm": round(float((6.0 * vol_mm3 / np.pi) ** (1 / 3)), 1),
        "axes_mm": [round(float(2.0 * np.sqrt(x) * 1.73), 1) for x in w],
        "roundness": round(float(np.sqrt(w[2] / w[0])), 2),
        "elongation": round(float(np.sqrt(w[0] / w[2])), 2),
    }


def _margin_clarity(vol, lung, center, radius_mm, spacing):
    """磨玻璃边界清晰度：给出「界限清晰 → 病灶 / 界限模糊 → 炎症」的自动归类。

    做法（全部在候选周围的小块里，1mm 量级体素）：
      1. 局部肺基线 base = [R+3, R+6]mm 环带内肺野体素的中位 HU；
         球心对比度 contrast = 核心均值 − base。
      2. 以 base + 50%·contrast、base + 25%·contrast 各取连通掩膜（含球心那团）：
         - 50% 掩膜 ≈ 病灶主体边缘；
         - 25% 掩膜多出来的部分 = 边界外的淡晕/过渡带。
      3. halo_mm = 过渡带体素到 50% 边界（外）的平均距离；
         edge_step = （50% 边界内一薄层均值 − 边界外 1.5mm 内均值）/ contrast。
    判据（可调）：
      GGO_MARGIN_HALO_MM（默认 1.5mm）：halo 不超过它 ≈ 边界在一个体素内收干净；
      GGO_MARGIN_STEP_MIN（默认 1.0）：边缘内外落差至少一倍对比度。
      两条都满足 → clear=True → nature="lesion"；否则 nature="inflammation"。

    实测校准：左肺上叶 17.6mm 贴纵隔磨玻璃（今日漏检例）halo≈1.23mm、
    step≈1.7~1.9 → 病灶；人工标注备注为「炎症」的 8.3mm 磨玻璃
    halo≈1.67mm、step≈0.87 → 炎症。
    对比度不足（<20 HU）或连通体太小时返回 None（不硬判）。
    """
    from scipy import ndimage

    sp = np.asarray(spacing, float)
    c = np.asarray(center, float)
    R = max(1.0, float(radius_mm))
    rmax = R + 9.0
    lo = np.maximum(0, np.floor(c - rmax / sp).astype(int))
    hi = np.minimum(vol.shape, np.ceil(c + rmax / sp).astype(int) + 1)
    if (hi <= lo).any():
        return None
    sub = np.asarray(vol[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]], dtype=np.float32)
    lsub = lung[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    cp = c - lo
    gx, gy, gz = np.mgrid[0:sub.shape[0], 0:sub.shape[1], 0:sub.shape[2]]
    dist = np.sqrt(((gx - cp[0]) * sp[0]) ** 2 + ((gy - cp[1]) * sp[1]) ** 2
                   + ((gz - cp[2]) * sp[2]) ** 2)
    ring = lsub & (dist >= R + 3.0) & (dist <= R + 6.0)
    if int(ring.sum()) < 10:
        return None
    base = float(np.median(sub[ring]))
    core = lsub & (dist <= max(1.5, R * 0.5))
    if int(core.sum()) < 3:
        return None
    con = float(sub[core].mean()) - base
    if con < 20.0:
        return None
    region = dist <= R + 5.0

    def _component(level):
        m = (sub - base > level * con) & region
        lab, n = ndimage.label(m)
        if n == 0:
            return None
        sizes = np.bincount(lab.ravel(), minlength=n + 1)
        # 取与球心区重叠最多（无则离球心最近）且体积 >= 4 体素的连通体
        lab_core = lab[core]
        best, best_cnt = 0, 0
        for k in np.unique(lab_core):
            k = int(k)
            if k == 0 or sizes[k] < 4:
                continue
            cnt = int((lab_core == k).sum())
            if cnt > best_cnt:
                best, best_cnt = k, cnt
        if not best:
            objs = ndimage.find_objects(lab)
            bd = 1e9
            for k in range(1, n + 1):
                if sizes[k] < 4 or objs[k - 1] is None:
                    continue
                sl = objs[k - 1]
                ii = np.argwhere(lab[sl] == k)
                off = np.array([sl[a].start for a in range(3)], float)
                d = float(np.sqrt((((ii + off - cp) * sp) ** 2).sum(1)).min())
                if d < bd:
                    bd, best = d, k
            if not best or bd > max(2.0, R * 0.8):
                return None
        return lab == best

    m50 = _component(0.5)
    m25 = _component(0.25)
    if m50 is None or m25 is None or int(m50.sum()) < 4:
        return None
    edt_out = ndimage.distance_transform_edt(~m50, sampling=sp)
    halo = m25 & ~m50
    if halo.any():
        dv = edt_out[halo]
        dv = dv[dv <= 6.5]
        halo_mm = float(dv.mean()) if dv.size else 0.0
        halo_p90 = float(np.percentile(dv, 90)) if dv.size else 0.0
    else:
        halo_mm = 0.0
        halo_p90 = 0.0
    er1 = m50 & ~ndimage.binary_erosion(m50, iterations=1)
    out_rim = (edt_out > 0) & (edt_out <= 1.5) & lsub
    if er1.any() and out_rim.any():
        step = float(sub[er1].mean() - sub[out_rim].mean()) / con
    else:
        step = None
    halo_max = _env_float("GGO_MARGIN_HALO_MM", 1.5)
    step_min = _env_float("GGO_MARGIN_STEP_MIN", 1.0)
    clear = (halo_mm <= halo_max) and (step is None or step >= step_min)
    return {
        "halo_mm": round(halo_mm, 2),
        "halo_p90_mm": round(halo_p90, 2),
        "edge_step": (round(step, 2) if step is not None else None),
        "halo_thresh_mm": halo_max,
        "step_thresh": step_min,
        "clear": bool(clear),
        "nature": "lesion" if clear else "inflammation",
    }



def _merge_contiguous_ggo(hits, iso, iso_lung, iso_sp, origin, real, log=None):
    """把同一片连续磨玻璃影上的多个 DoG 峰值合成一个病灶。

    大范围、密度不均的磨玻璃（例如左上肺 4 cm 的片状磨玻璃）在 DoG 尺度
    空间里会冒出多个峰值：每处都够 8~18mm、都过闸门，但相邻峰值之间
    其实是连续的磨玻璃带，不是一个病灶一个。 ``_merge_entries`` 只按
    中心距 <= 0.8×直径去重，片状病灶跨度超过这个阈值就会显示成 2~4 个。

    这里在 1mm 网格上做一次保守的连通判定：以两候选各自局部正常肺
    （ring_hu）为基线，只把「高于基线 + delta HU 且仍属磨玻璃/软组织」
    且位于肺内（胸膜内缩 2mm）的体素视为可通行区；两候选中心周围
    3mm 内若有同一连通域，就认为它们之间没有正常肺组织隔开，属同一
    连续磨玻璃影。阈值 delta 默认 90 HU，远高于正常肺噪声，且上限
    -150 HU 排除血管/胸壁/实性成分，避免经血管假连接。

    合成后的候选保留最重成员的密度/核心形状，直径取成员球并集的
    最大跨度 ``max(dist(i,j) + (d_i + d_j)/2)``，中心取直径^3 加权平均，
    ``merged`` 里记录成员明细供复核。3D 出图时用各成员球 + 连线胶囊
    合成一个连通结构（见 lung3d_lesions._parts_local）。

    GGO_MERGE_CONTIG=0 可关；GGO_MERGE_DELTA_HU 默认 90；
    GGO_MERGE_DIST_FACTOR 默认 3.0（中心距超过 3(r_i+r_j) 不做连通判定）。
    """
    if len(hits) < 2 or _env_float("GGO_MERGE_CONTIG", 1.0) <= 0:
        return hits
    from scipy import ndimage as ndi

    delta = _env_float("GGO_MERGE_DELTA_HU", 90.0)
    dist_factor = _env_float("GGO_MERGE_DIST_FACTOR", 3.0)
    iso_sp = np.asarray(iso_sp, float)
    origin = np.asarray(origin, float)
    real = np.asarray(real, float)

    def _iso_center(h):
        v = np.asarray(h.get("center_voxel") or [], float)
        if v.size != 3:
            return None
        return (v - origin) * real

    centers = [_iso_center(h) for h in hits]
    parent = list(range(len(hits)))

    def _find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def _union(a, b):
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    n_pairs = 0
    for i in range(len(hits)):
        hi, ci = hits[i], centers[i]
        if hi.get("vessel_suspect") or hi.get("ring_shape") or ci is None:
            continue
        ri = max(1.0, float(hi.get("diameter_mm") or 0.0) / 2.0)
        base_i = hi.get("ring_hu")
        for j in range(i + 1, len(hits)):
            hj, cj = hits[j], centers[j]
            if hj.get("vessel_suspect") or hj.get("ring_shape") or cj is None:
                continue
            rj = max(1.0, float(hj.get("diameter_mm") or 0.0) / 2.0)
            dist = float(np.linalg.norm((ci - cj) * iso_sp))
            if dist > max(dist_factor * (ri + rj), 20.0):
                continue
            base_j = hj.get("ring_hu")
            if base_i is None or base_j is None:
                base = -900.0
            else:
                base = 0.5 * (float(base_i) + float(base_j))
            thr = base + delta
            pad_mm = 15.0
            lo = np.floor(np.minimum(ci, cj) - pad_mm / iso_sp).astype(int) - 3
            hi_ = np.ceil(np.maximum(ci, cj) + pad_mm / iso_sp).astype(int) + 4
            lo = np.maximum(0, lo)
            hi_ = np.minimum(np.asarray(iso.shape), hi_)
            if np.any(hi_ <= lo):
                continue
            sl = tuple(slice(int(lo[a]), int(hi_[a])) for a in range(3))
            sub = np.asarray(iso[sl], dtype=np.float32)
            lung_sub = np.asarray(iso_lung[sl], dtype=bool)
            if not lung_sub.any():
                continue
            # 胸膜内缩 2mm：避免把胸壁/胸膜界面当成磨玻璃桥
            lung_in = ndi.binary_erosion(lung_sub, iterations=2)
            sm = ndi.gaussian_filter(sub, sigma=1.0)
            # 连续磨玻璃带：高于局部正常肺基线 delta HU，且低于 -150 HU（排除血管/实性）
            m = (sm > thr) & (sm < -150.0) & lung_in
            if not m.any():
                continue
            lab, _n = ndi.label(m, structure=np.ones((3, 3, 3), dtype=int))

            def _seed_ids(c):
                c0 = c - lo
                zz, yy, xx = np.ogrid[:m.shape[0], :m.shape[1], :m.shape[2]]
                d2 = (((zz - c0[0]) * iso_sp[0]) ** 2
                      + ((yy - c0[1]) * iso_sp[1]) ** 2
                      + ((xx - c0[2]) * iso_sp[2]) ** 2)
                seed = (d2 <= 9.0) & m
                return set(int(v) for v in np.unique(lab[seed]) if v)

            sa, sb = _seed_ids(ci), _seed_ids(cj)
            if sa and sb and (sa & sb):
                _union(i, j)
                n_pairs += 1

    groups = {}
    for idx in range(len(hits)):
        groups.setdefault(_find(idx), []).append(idx)
    multi = [g for g in groups.values() if len(g) > 1]
    if not multi:
        return hits
    merged_ids = set()
    for g in multi:
        merged_ids.update(g)
    out = [hits[i] for i in range(len(hits)) if i not in merged_ids]
    for g in multi:
        mem = [hits[i] for i in g]
        mem.sort(key=lambda h: -float(h.get("diameter_mm") or 0.0))
        dmax = max(float(m.get("diameter_mm") or 0.0) for m in mem)
        w = np.array([max(1.0, float(m.get("diameter_mm") or 0.0)) ** 3 for m in mem])
        w = w / w.sum()
        c_mm = np.sum([w[k] * np.asarray(m["center_mm_ras"], float)
                       for k, m in enumerate(mem)], axis=0)
        c_vox = np.sum([w[k] * np.asarray(m["center_voxel"], float)
                        for k, m in enumerate(mem)], axis=0)
        # 跨度：两成员球心距 + 两半径
        span = 0.0
        for a in range(len(mem)):
            for b in range(a + 1, len(mem)):
                ca = np.asarray(mem[a]["center_mm_ras"], float)
                cb = np.asarray(mem[b]["center_mm_ras"], float)
                dd = float(np.linalg.norm(ca - cb))
                span = max(span, dd + 0.5 * (float(mem[a]["diameter_mm"])
                                             + float(mem[b]["diameter_mm"])))
        span = max(span, dmax)
        lead = mem[0]

        def _wavg(key):
            vals = [m.get(key) for m in mem]
            if any(v is None for v in vals):
                return None
            return float(sum(w[k] * float(v) for k, v in enumerate(vals)))

        # 边界判定：任一成员界限清晰即按病灶（与 _merge_entries 同口径）
        mg = None
        for m in mem:
            if (m.get("margin") or {}).get("nature") == "lesion":
                mg = m.get("margin")
                break
        if mg is None:
            mg = lead.get("margin")
        members = [{
            "diameter_mm": round(float(m.get("diameter_mm") or 0.0), 1),
            "center_mm_ras": [round(float(t), 2) for t in m["center_mm_ras"]],
            "center_voxel": [int(round(t)) for t in m["center_voxel"]],
            "mean_hu": m.get("mean_hu"),
            "contrast_hu": m.get("contrast_hu"),
            "sphericity": m.get("sphericity"),
            "faint_only": bool(m.get("faint_only")),
            "nature": (m.get("margin") or {}).get("nature"),
            "type": m.get("type"),
        } for m in mem]
        merged = {
            "count": len(mem),
            "span_mm": round(float(span), 1),
            "max_member_mm": round(dmax, 1),
            "members": members,
        }
        nh = dict(lead)
        nh.update({
            "center_mm_ras": [round(float(t), 2) for t in c_mm],
            "center_voxel": [int(round(t)) for t in c_vox],
            "diameter_mm": round(float(span), 1),
            "scale_mm": max(float(m.get("scale_mm") or 0.0) for m in mem),
            "mean_hu": (round(_wavg("mean_hu"), 1) if _wavg("mean_hu") is not None else None),
            "ring_hu": (round(_wavg("ring_hu"), 1) if _wavg("ring_hu") is not None else None),
            "contrast_hu": (round(_wavg("contrast_hu"), 1) if _wavg("contrast_hu") is not None else None),
            "core_p85_hu": (round(_wavg("core_p85_hu"), 1) if _wavg("core_p85_hu") is not None else None),
            "sphericity": (round(_wavg("sphericity"), 2) if _wavg("sphericity") is not None else None),
            "ring_in_lung": round(_wavg("ring_in_lung") or 0.0, 2),
            "faint_only": all(bool(m.get("faint_only")) for m in mem),
            "type": ("part_solid" if any(m.get("type") == "part_solid" for m in mem)
                     else "pure_ggo"),
            "vessel_suspect": False,
            "ring_shape": False,
            "ring_multi": False,
            "margin": mg,
            "merged": merged,
            "_rank": (float(np.sum([w[k] * float(mem[k].get("_rank") or 0.0)
                                    for k in range(len(mem))]))
                      if any(m.get("_rank") is not None for m in mem) else lead.get("_rank")),
        })
        out.append(nh)
        if log is not None:
            log("  GGO 通道: 连续磨玻璃融合 — %s 合为 1 处（跨度 %.1fmm，"
                "中心 %.1f,%.1f,%.1f）" % (
                    " + ".join("%.1fmm" % float(m.get("diameter_mm") or 0.0) for m in mem),
                    span, c_mm[0], c_mm[1], c_mm[2]))
    return out


def _torch_device():
    """尺度空间是否走 GPU。GGO_DEVICE=cpu 或没有 CUDA 时回退 scipy。"""
    if os.environ.get("GGO_DEVICE", "").lower() == "cpu":
        return None
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        return torch.device("cuda")
    except Exception:
        return None


def _gauss3(t, sigma_vox):
    """三维高斯（可分离 + reflect 边界），等价 scipy.ndimage.gaussian_filter(truncate=4)。"""
    import torch
    import torch.nn.functional as F

    r = max(1, min(int(4.0 * sigma_vox + 0.5), min(t.shape) - 1))
    x = torch.arange(-r, r + 1, device=t.device, dtype=t.dtype)
    g = torch.exp(-(x * x) / (2.0 * sigma_vox * sigma_vox))
    g = g / g.sum()
    out = t
    pads = ((0, 0, 0, 0, r, r), (0, 0, r, r, 0, 0), (r, r, 0, 0, 0, 0))
    for dim in range(3):
        w = g.view([1, 1] + [(-1 if i == dim else 1) for i in range(3)])
        x5 = F.pad(out.view(1, 1, *out.shape), pads[dim], mode="reflect")
        out = F.conv3d(x5, w).view(out.shape)
    return out


def _max3(t):
    """3×3×3 最大值滤波，等价 scipy maximum_filter(size=3, mode='nearest')。"""
    import torch.nn.functional as F

    x5 = F.pad(t.view(1, 1, *t.shape), (1, 1, 1, 1, 1, 1), mode="replicate")
    return F.max_pool3d(x5, 3, stride=1).view(t.shape)


def _ring_hits(hu_raw, lung_c, spacing, origin, img_affine,
               ring_min_mm, ring_max_mm, core_max, band, max_items,
               ves_c=None, log=None):
    """环形磨玻璃（中心含气）专用通道 —— 腔种子 + 周向连续性。

    2026-12-04 第二次重写。同日第一版（拓扑法）要求「壁比 12mm 局部背景亮
    45 HU」，实测漏掉 12-04 那例：环壁 −820~−870，只比周围肺高 6 HU，直接被
    判据滤掉。但逐层看 >−800 的体素，它是 12/12 扇区覆盖、跨 10 层；阈值放到
    −860 时最大连通组覆盖 300°。也就是说这枚环的壁是「淡但连续」，不是「亮」。

    所以判据改成「绝对阈值找腔 + 相对背景建壁 + 周向连续性」：
      ① 腔种子：壁 = HU ∈ (seed_lo, −250)，逐层闭运算 2.2mm 桥接缺口 →
         fill_holes 得到被壁包住的腔；腔等效径 3~11mm、腔均值 ≤ −880（含气）
      ② 环校验：取 r = 腔半径+0.8 ~ +3.4mm 的环带，壁 = HU > 环外 2.5~5.5mm
         背景均值 + 15（相对判据，跨机器可比）；取 8 连通最大组，统计它覆盖
         的 5° 角扇区数
      ③ 合格：角覆盖 ≥ 270°、径向离散 ≤ 0.85mm、跨层 ≥ 2

    为什么用「最大连通组角覆盖」而不是「扇区里有壁就算」：后者在 2.4mm 宽
    环带里，12 个扇区各落进一根小血管就能凑满 12/12，实测假阳性 14~41 枚/例。
    真环壁沿周向连续，实测 300~320°；血管/叶间裂围出的假环 ≤ 260°。

    实测（8 例）：目标那枚腔 4.5mm / 外径 8.2mm / 弧 320°，中心误差 1.5mm；
    8 例里只有目标那例出候选，其余 0 枚（门槛 200° 时 S40 例会出 6 枚 205~260° 的假环，
    提到 270° 后清零）。通道本身约 4s（逐层闭运算为主），2026-12-04 下午起常开。

    返回与 detect_ggo 命中条目同构的 dict 列表（ring_shape=True、faint_only=True）。
    """
    from scipy.ndimage import (binary_closing, binary_fill_holes, find_objects,
                               label, mean as _nd_mean, sum as _nd_sum)

    sp = np.asarray(spacing, float)
    vox_vol = float(np.prod(sp))
    seed_lo = _env_float("GGO_RING_SEED_LO", -800.0)
    wall_hi = float(band[1]) if band else -300.0
    close_mm = _env_float("GGO_RING_CLOSE_MM", 2.2)
    cav_min = _env_float("GGO_RING_CAV_MIN_MM", 3.0)
    cav_max = _env_float("GGO_RING_CAV_MAX_MM", 11.0)
    cav_hu_max = _env_float("GGO_RING_CAV_HU", -880.0)
    rel_hu = _env_float("GGO_RING_REL_HU", 15.0)
    min_arc = _env_float("GGO_RING_MIN_ARC", 270.0)
    max_rstd = _env_float("GGO_RING_MAX_RSTD", 0.85)
    min_zs = int(_env_float("GGO_RING_MIN_ZS", 2))
    nbin = 36
    step = 360 // nbin

    if ves_c is None or not ves_c.any():
        ok = lung_c
    else:
        # 血管外扩 1 体素：管壁的部分容积边（−300~−500 HU）会沿管周连成弧，
        # 不挖掉时 16 结节例的假阳性从 0 涨到 1、S40 例从 1 涨到 6
        from scipy.ndimage import binary_dilation as _bd
        ok = lung_c & ~_bd(ves_c, iterations=1)

    r_close = max(1, int(round(close_mm / float(sp[0]))))
    yy, xx = np.ogrid[-r_close:r_close + 1, -r_close:r_close + 1]
    st = (yy * sp[0]) ** 2 + (xx * sp[1]) ** 2 <= close_mm ** 2

    ny, nx, nz = hu_raw.shape
    cav_lo = np.pi * (cav_min / 2.0) ** 2 / (sp[0] * sp[1])
    cav_hi = np.pi * (cav_max / 2.0) ** 2 / (sp[0] * sp[1])

    # ① 腔种子。逐层裁到肺包围盒：hu_raw[:, :, z] 在 C 序体数据上是跨步视图，
    # 直接在上面做比较/闭运算全是 cache miss（实测全幅 6.0s vs 裁切 2.4s）
    seeds = []
    for z in range(nz):
        o2f = ok[:, :, z]
        if not o2f.any():
            continue
        ys, xs = np.nonzero(o2f)
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        h2 = np.ascontiguousarray(hu_raw[y0:y1, x0:x1, z])
        o2 = np.ascontiguousarray(o2f[y0:y1, x0:x1])
        w0 = o2 & (h2 > seed_lo) & (h2 < -250.0)
        if int(w0.sum()) < 20:
            continue
        wc = binary_closing(w0, structure=st)
        cav = binary_fill_holes(wc) & ~wc
        if not cav.any():
            continue
        lab, n = label(cav)
        if n == 0:
            continue
        sizes = _nd_sum(cav, lab, np.arange(1, n + 1))
        ids = np.nonzero((sizes >= cav_lo) & (sizes <= cav_hi))[0] + 1
        if len(ids) == 0:
            continue
        means = _nd_mean(h2, lab, ids)
        objs = find_objects(lab)
        for j, idx in enumerate(ids):
            if means[j] > cav_hu_max:
                continue
            sl = objs[idx - 1]
            if sl is None:
                continue
            area = float(sizes[idx - 1])
            seeds.append((z,
                          (sl[0].start + sl[0].stop - 1) / 2.0 + y0,
                          (sl[1].start + sl[1].stop - 1) / 2.0 + x0,
                          2.0 * np.sqrt(area * sp[0] * sp[1] / np.pi),
                          float(means[j])))
    if not seeds:
        return []

    # ② 环校验：环带内 8 连通最大组的角覆盖
    def _arc(h2, o2, cy, cx, r_mm):
        r = int(np.ceil((r_mm + 6.0) / sp[0])) + 2
        y0, y1 = max(0, int(cy) - r), min(h2.shape[0], int(cy) + r + 1)
        x0, x1 = max(0, int(cx) - r), min(h2.shape[1], int(cx) + r + 1)
        gy = np.arange(y0, y1) - cy
        gx = np.arange(x0, x1) - cx
        dd = np.sqrt(gy[:, None] ** 2 + gx[None, :] ** 2) * sp[0]
        oo = o2[y0:y1, x0:x1]
        hh = h2[y0:y1, x0:x1]
        band_m = (dd >= r_mm - 1.1) & (dd <= r_mm + 1.1) & oo
        outer = (dd >= r_mm + 2.5) & (dd <= r_mm + 5.5) & oo
        if int(band_m.sum()) < 40 or int(outer.sum()) < 60:
            return None
        bg = float(hh[outer].mean())
        wall = band_m & (hh > bg + rel_hu) & (hh < wall_hi)
        if int(wall.sum()) < 12:
            return None
        lb, nn = label(wall, structure=np.ones((3, 3), int))
        if nn == 0:
            return None
        sz = _nd_sum(wall, lb, np.arange(1, nn + 1))
        big = lb == (int(np.argmax(sz)) + 1)
        ang = np.degrees(np.arctan2(gy[:, None], gx[None, :])) % 360.0
        bins = np.zeros(nbin, bool)
        for a in ang[big]:
            bins[int(a // step) % nbin] = True
        rad = dd[big]
        # med / fill 是给「薄壁含气腔 vs 环形磨玻璃」做区分用的：
        #   · fill = 环带里达到壁阈值的体素占比 ≈ 壁厚 / 2.2mm
        #   · med  = 环带内全体体素的中位数，反映「这一圈整体是不是实心的」
        # 只看最大连通组的均值会被少数最亮体素拉高——肺大泡的薄壁在部分容积
        # 效应下也能凑出一串亮体素，均值照样到 −740（2026-12-04 S40 例 5 枚假环）。
        return dict(arc=int(bins.sum()) * step, ncomp=int(nn),
                    rstd=float(rad.std()), bg=bg,
                    wall_hu=float(hh[big].mean()), nband=int(band_m.sum()),
                    med=float(np.median(hh[band_m])),
                    fill=float(int(wall.sum()) / max(1, int(band_m.sum()))))

    picked = []
    cur_z, h2c, o2c = -1, None, None
    for (z, cy, cx, d_cav, ch) in seeds:
        if z != cur_z:
            h2c = np.ascontiguousarray(hu_raw[:, :, z])
            o2c = np.ascontiguousarray(ok[:, :, z])
            cur_z = z
        best = None
        for r_mm in np.arange(d_cav / 2.0 + 0.8, d_cav / 2.0 + 3.4, 0.4):
            rc = _arc(h2c, o2c, cy, cx, float(r_mm))
            if rc is None:
                continue
            if best is None or rc["arc"] > best[0]["arc"]:
                best = (rc, float(r_mm))
        if best is None:
            continue
        rc, r_mm = best
        if rc["arc"] < min_arc or rc["rstd"] > max_rstd:
            continue
        picked.append(dict(z=z, y=cy, x=cx, r=r_mm, d_cav=d_cav,
                           cav_hu=ch, **rc))

    if not picked:
        return []

    # ③ 跨层聚类：同一枚环在不同层会得到略微不同的中心
    picked.sort(key=lambda p: p["z"])
    groups = []
    for p in picked:
        for g in groups:
            if (p["z"] - g[-1]["z"] <= 2
                    and abs(g[-1]["y"] - p["y"]) <= 7
                    and abs(g[-1]["x"] - p["x"]) <= 7):
                g.append(p)
                break
        else:
            groups.append([p])
    groups = [g for g in groups if len(g) >= min_zs]
    if not groups:
        return []

    cand = []
    for g in groups:
        zs = [p["z"] for p in g]
        mid = g[len(g) // 2]
        d_mm = float(np.clip(2.0 * mid["r"], ring_min_mm, ring_max_mm))
        cand.append(dict(
            cen=(int(round(mid["y"])), int(round(mid["x"])),
                 int(round(np.mean(zs)))),
            d=d_mm, cav_d=float(np.median([p["d_cav"] for p in g])),
            arc=int(np.median([p["arc"] for p in g])),
            rstd=float(np.median([p["rstd"] for p in g])),
            med=float(np.median([p["med"] for p in g])),
            fill=float(np.median([p["fill"] for p in g])),
            zs=len(set(zs)), cav_hu=float(np.median([p["cav_hu"] for p in g])),
            wall_hu=float(np.median([p["wall_hu"] for p in g])),
            bg=float(np.median([p["bg"] for p in g]))))

    if log is not None and _env_float("GGO_DEBUG", 0) > 0:
        for c in cand:
            log("    [ring] cen=%s d=%.1f 腔%.1f 弧%d° zs=%d 壁%.0f 腔%.0f bg%.0f"
                " 中位%.0f 填充%.2f"
                % (c["cen"], c["d"], c["cav_d"], c["arc"], c["zs"],
                   c["wall_hu"], c["cav_hu"], c["bg"], c["med"], c["fill"]))
    origin = np.asarray(origin, float)

    # 排序：壁的「实心程度」× 「比背景亮多少」。这是区分孤立囊腔型病灶与
    # 肺大泡唯一稳定的维度——2026-12-04 实测 S40（肺气肿）5 枚与 Zhang 例
    # 那枚真病灶在壁厚、腔径比、对比度、弧覆盖上全部重叠，只有 fill（环带里
    # 达到壁阈值的体素占比）与 med（环带中位 HU）的组合能把真病灶排到前面。
    def _score(c):
        return (c["med"] - c["bg"]) * c["fill"]

    cand.sort(key=lambda c: -_score(c))
    # 多发薄壁囊腔按肺气肿/肺大泡处理：一例里 ≥3 枚几乎不可能是多发囊腔型
    # 肿瘤，而肺气肿背景下的肺大泡总是成片出现。只留最实心的一枚当提示，
    # 既不把侧栏塞满，也不至于把「真有 3 枚」的情况全丢掉。
    multi = len(cand) >= 3
    if multi:
        cand = cand[:1]

    hits, taken = [], []
    for c in cand:
        cmm = np.array(c["cen"], float) * sp
        if any(np.linalg.norm(cmm - t) < 5.0 for t in taken):
            continue
        taken.append(cmm)
        idx_orig = np.array(c["cen"], float) + origin
        world = img_affine @ np.append(idx_orig, 1.0)
        radius = c["d"] / 2.0
        # 环形结构的 Hessian 球度无意义：中心是气腔，二阶导符号在壁上翻转，
        # 实测给出 1.71 这种 >1 的值（球度不可能 >1）。改用径向离散折算——
        # 壁沿周向的半径标准差越小，环越规整，值域天然落在 [0,1]。
        sph = float(np.clip(1.0 - c["rstd"] / max(radius, 0.5), 0.0, 1.0))
        dens = _ggo_density(hu_raw, idx_orig - origin, radius, sp, lung=lung_c)
        contrast = c["wall_hu"] - c["cav_hu"]
        try:
            margin = _margin_clarity(hu_raw, lung_c, idx_orig - origin, radius, sp)
        except Exception:
            margin = None
        hits.append({
            "center_mm_ras": [round(float(t), 2) for t in world[:3]],
            "center_voxel": [int(round(t)) for t in idx_orig],
            "diameter_mm": round(float(c["d"]), 1),
            "scale_mm": round(float(c["d"]), 1),
            "mean_hu": round(float(c["wall_hu"]), 1),
            "ring_hu": round(float(c["bg"]), 1),
            "contrast_hu": round(float(contrast), 1),
            "core_p85_hu": round(float(c["cav_hu"]), 1),
            "sphericity": round(float(sph), 2),
            "ring_in_lung": 1.0,
            # 补充通道（环形/软通道）产出，不是 DoG 主通道的常规命中。
            # 下游据此打「淡」标记，并在侧栏单独一档显示。
            "faint_only": True,
            "type": "pure_ggo",
            "vessel_suspect": False,
            "core": None,
            "density": dens,
            "ring_shape": True,
            "ring_multi": bool(multi),
            "margin": margin,
            "_rank": _score(c) * (float(c["d"]) ** 1.5) * 0.6,
        })
        if len(hits) >= max_items:
            break
    if log is not None and hits:
        log("  GGO 通道: 环形通道 %d 枚（腔种子 %d，环带校验通过 %d）"
            % (len(hits), len(seeds), len(picked)))
    return hits


def detect_ggo(nii_path, vessel_paths=(), lung_field=None, log=None, faint=None):
    """检测磨玻璃结节样病灶。

    参数
    ----
    nii_path       : CT（NIfTI），与 vessel_paths 同网格
    vessel_paths   : 血管/气管掩膜路径列表（TotalSegmentator 输出），用于排除管状结构
    lung_field     : 与 CT 同形状的肺野 bool 掩膜；None 则内部构建
    log            : 可调用对象，接收一行日志字符串
    faint          : 「大而淡」软通道开关（放宽 Hessian 球形度 + 实体圆度）。
                     None 时读环境变量 GGO_SOFT（默认开，2026-12-28 起；
                     GGO_SOFT=0 可关，兼容旧键 GGO_FAINT）。
                     环形磨玻璃通道已独立常开（GGO_RING=0 可关），不受此参数影响。

    返回
    ----
    dict: {"candidates": [...], "elapsed_s": float, "params": {...}}
    """
    log = log or (lambda s: None)
    t0 = time.time()

    if os.environ.get("GGO_ENABLE", "1") == "0":
        return {"candidates": [], "elapsed_s": 0.0, "skipped": "GGO_ENABLE=0"}

    min_mm = _env_float("GGO_MIN_MM", 5.0)
    max_mm = _env_float("GGO_MAX_MM", 22.0)
    # 纯磨玻璃与周围肺实质只差 50~150 HU，阈值不能按实性结节的经验设
    min_contrast = _env_float("GGO_MIN_CONTRAST_HU", 42.0)
    min_sphericity = _env_float("GGO_MIN_SPHERICITY", 0.40)
    # 环带里落在肺野内的比例下限。贴膈面/贴胸壁的候选，环带一半以上是 -1000 填充，
    # 对比度会虚高到过闸（2026-11-17 的 20 mm 假结节：环带肺内 46%，报告对比度
    # 117.5、真实 65）。9 例回扫：伪影 26~46%，真病灶 74~99%，中间是空的。
    min_ring_in = _env_float("GGO_MIN_RING_IN_FRAC", 0.60)
    max_items = int(_env_float("GGO_MAX_ITEMS", 8))
    # 磨玻璃成分 p75 下限：默认 -1000 = 不启用，只把分位数写进报告。
    # 打开（如 -600）就会丢掉"整团都淡于该值"的候选。
    min_p75 = _env_float("GGO_MIN_P75_HU", -1000.0)
    # 大而淡的磨玻璃补一道形状判据：Hessian 球形度 >= soft_sph，且实体
    # 等效直径 >= soft_min_mm、圆度 >= soft_round 就收下（见 _judge 里的注释）。
    # 2026-12-04 曾默认关（190827 例回扫：候选翻倍、对已标注纯磨玻璃召回无贡献）。
    # 2026-12-28 起改回默认开：李钦锁例左肺上叶 17.6mm 贴纵隔磨玻璃因球形度 0.288
    # < 0.40 被拒，只有这条软通道能捞回（软通道下限 spherical>=0.28）。
    # 代价是候选数翻 2~3 倍，需人工复核；GGO_SOFT=0 或 --no-ggo-faint 可关。
    # 显式传参优先（旧调用方/诊断脚本），未传时看环境变量。
    faint_mode = (bool(faint) if faint is not None
                  else _env_float("GGO_SOFT", _env_float("GGO_FAINT", 1)) > 0)
    # 敏感模式的候选上限单独一档：常规 8 个是按「只有实性/明显磨玻璃」定的，
    # 打开淡磨玻璃后候选会到十几个，沿用 8 会把原来的小结节挤掉（按直径取前 8）。
    if faint_mode:
        max_items = int(_env_float("GGO_MAX_ITEMS_FAINT", 20))
    soft_sph = _env_float("GGO_SOFT_SPH", 0.28)
    soft_min_mm = _env_float("GGO_SOFT_MIN_MM", 8.0)
    soft_round = _env_float("GGO_SOFT_ROUND", 0.55)
    # 环形磨玻璃通道（2026-12-04）：中心含气、四周一圈磨玻璃（空洞型结节、
    # 空泡型/含气支气管征的磨玻璃）。DoG 对这类形态天生不敏感——中心是气，
    # 高斯平滑后中心的暗值把对比抹平（实测 7.2mm 环形病灶在 6.7mm 尺度的
    # 响应只有局部峰值的 17%，根本成不了极值点），只能单独用「环均值 − 心均值」
    # 找。2026-12-04 下午起常开：8 例回扫只在这一例出 1 枚真病灶、其余 0 枚，
    # 通道耗时约 4s，代价可以接受（GGO_RING=0 可关）。
    ring_on = _env_float("GGO_RING", 1) > 0
    ring_min_mm = _env_float("GGO_RING_MIN_MM", 6.0)
    ring_max_mm = _env_float("GGO_RING_MAX_MM", 16.0)
    ring_core_max = _env_float("GGO_RING_CORE_MAX", -680.0)
    ring_lo = _env_float("GGO_RING_LO", -860.0)
    ring_hi = _env_float("GGO_RING_HI", -300.0)
    ring_gap = _env_float("GGO_RING_GAP", 140.0)
    ring_out_gap = _env_float("GGO_RING_OUT_GAP", 90.0)
    ring_max_items = int(_env_float("GGO_RING_MAX_ITEMS", 2))
    params = {
        "diameter_range_mm": [min_mm, max_mm],
        "min_contrast_hu": min_contrast,
        "min_sphericity": min_sphericity,
        "min_ring_in_frac": round(min_ring_in, 2),
        "max_items": max_items,
        "min_p75_hu": min_p75,
        "faint_mode": bool(faint_mode),
        "soft_sph": soft_sph,
        "soft_min_mm": soft_min_mm,
        "soft_round": soft_round,
        "ring_channel": bool(ring_on),
        "ring_max_items": ring_max_items,
        "ring_diameter_range_mm": [ring_min_mm, ring_max_mm],
        "ring_core_max_hu": ring_core_max,
        "ring_band_hu": [ring_lo, ring_hi],
        "ring_gap_hu": [ring_gap, ring_out_gap],
        "ring_seed_lo": _env_float("GGO_RING_SEED_LO", -800.0),
        "ring_close_mm": _env_float("GGO_RING_CLOSE_MM", 2.2),
        "ring_rel_hu": _env_float("GGO_RING_REL_HU", 15.0),
        "ring_min_arc": _env_float("GGO_RING_MIN_ARC", 270.0),
        "ring_max_rstd": _env_float("GGO_RING_MAX_RSTD", 0.85),
        "ring_min_zs": int(_env_float("GGO_RING_MIN_ZS", 2)),
    }

    img, hu = _load_hu(nii_path)
    spacing = np.linalg.norm(img.affine[:3, :3], axis=0)
    spacing = np.where(spacing < 1e-6, 1.0, spacing)

    if lung_field is None:
        from lung3d_reconstruct import build_lung_field

        lung_field = build_lung_field(img)
    if lung_field is None:
        return {"candidates": [], "elapsed_s": round(time.time() - t0, 1),
                "params": params, "skipped": "无法构建肺野"}

    vessel = np.zeros(hu.shape, dtype=bool)
    for p in vessel_paths:
        m = _load_mask(p, hu.shape)
        if m is not None:
            vessel |= m

    # 只在肺野包围盒内算，省一半以上时间；肺野外压成空气，避免体壁/床板产生斑点
    pad = int(round(6.0 / float(spacing.min()))) + 2
    sl = _bbox(lung_field, pad)
    if sl is None:
        return {"candidates": [], "elapsed_s": round(time.time() - t0, 1),
                "params": params, "skipped": "肺野为空"}
    lung_c = lung_field[sl]
    # 未掩膜的原始 HU：高密度核心的形状只能在这份上量。`build_lung_field` 在病灶
    # 处会留一个洞（实性部分不是"空气"，填孔也没兜住），hu_c 里那块被写成 -1000，
    # 核心会被整块挖掉、碎成十几个小点（2026-12-03 实测：ID2 从 213 体素掉到 6 体素）。
    hu_raw = np.ascontiguousarray(hu[sl], dtype=np.float32)
    hu_c = np.where(lung_c, hu_raw, -1000.0).astype(np.float32)
    ves_c = vessel[sl]
    # hu_c 保留：血管断面抑制要在原始分辨率上判（1mm 网格会把细管插值抹平）
    del hu, lung_field, vessel

    # 重采样到 1mm 各向同性：DoG 的 sigma 才能按物理尺度统一换算
    from scipy.ndimage import zoom

    real = _resample_factors(hu_c.shape, spacing)
    iso = zoom(hu_c, tuple(real), order=1).astype(np.float32)
    iso_lung = zoom(lung_c.astype(np.float32), tuple(real), order=0) > 0.5
    iso_ves = zoom(ves_c.astype(np.float32), tuple(real), order=0) > 0.5 if ves_c.any() \
        else np.zeros(iso.shape, dtype=bool)
    iso_sp = np.asarray(spacing, float) / real
    # hu_c 不能删：血管断面抑制要用原分辨率的它（见下方 _vessel_crossing）
    # lung_c 也不能删：高密度核心的形状要在原分辨率上量（1mm 网格只有十几个体素，
    # 圆度会被量化噪声带跑）
    # ves_c 保留：环形通道要在原分辨率上排除血管断面（1mm 网格会把细管抹平）
    log(f"  GGO 通道: 计算域 {iso.shape}，体素 {float(np.prod(iso_sp)):.2f} mm³")

    from scipy.ndimage import binary_dilation, binary_erosion, gaussian_filter, maximum_filter

    # 肺野内缩 1.5mm（只去掉体素化的边界伪影；磨玻璃常贴胸膜生长，
    # 缩 3mm 会把胸膜下 2~3mm 的病灶整块排除），血管外扩 2mm
    v = float(np.mean(iso_sp))
    lung_in = binary_erosion(iso_lung, iterations=max(1, int(round(1.5 / v))))
    ves_pad = binary_dilation(iso_ves, iterations=max(1, int(round(2.0 / v)))) if iso_ves.any() \
        else iso_ves
    allowed = lung_in & ~ves_pad
    del iso_ves, ves_pad

    # 多尺度 DoG（尺度归一化的 LoG 近似）：亮斑中心响应为正
    # 关键：每个尺度各自保留前 N 个极值点。若按全局响应排序取前 N，
    # 5mm 的血管断面（响应可达 90 HU）会把 10~20mm 磨玻璃（响应仅 40~60 HU）
    # 全部挤出候选池——这正是首版漏掉 12mm 纯磨玻璃的原因。
    diameters = np.geomspace(min_mm, max_mm, _SCALES)
    # 每尺度保留的极值点数量必须是固定值：若跟着 max_items 走，
    # 输出条数设小（默认 8）时候选池也会缩小，淡而大的磨玻璃就会在粗筛阶段被丢掉。
    per_scale = int(_env_float("GGO_PER_SCALE", 240))
    raw = []
    coarse = max(8.0, 0.15 * min_contrast)

    # 尺度空间搬到 GPU（2026-11-17）：6 个尺度各两次 CPU 3D 高斯加一次最大值滤波。
    # 算法与边界处理保持与 scipy 一致（separable + reflect），只换后端；
    # GGO_DEVICE=cpu 可回退。实测卷积本身只占几秒，真正省时靠下面的精判筛序。
    dev = _torch_device()
    iso_t = allowed_t = None
    if dev is not None:
        import torch
        iso_t = torch.from_numpy(
            iso if iso.flags.c_contiguous else np.ascontiguousarray(iso)).to(dev)
        allowed_t = torch.from_numpy(
            allowed if allowed.flags.c_contiguous else np.ascontiguousarray(allowed)).to(dev)
        log(f"  GGO 通道: 尺度空间在 GPU 上计算（{torch.cuda.get_device_name(dev)}）")

    for d_mm in diameters:
        radius = d_mm / 2.0
        sig_vox = max(radius / np.sqrt(3.0), 0.9) / v
        if dev is not None:
            import torch
            resp_t = _gauss3(iso_t, sig_vox) - _gauss3(iso_t, sig_vox * 1.6)
            resp_t = resp_t.masked_fill(~allowed_t, 0.0)
            hit = (resp_t >= _max3(resp_t)) & (resp_t > coarse)
            idx = hit.nonzero(as_tuple=False)
            vals = resp_t[idx[:, 0], idx[:, 1], idx[:, 2]]
            if vals.numel() > per_scale:
                top = torch.topk(vals, per_scale).indices
                idx, vals = idx[top], vals[top]
            for (z, y, x), vv in zip(idx.tolist(), vals.tolist()):
                raw.append((float(vv), int(z), int(y), int(x), d_mm))
            del resp_t, hit, idx, vals
        else:
            small = gaussian_filter(iso, sig_vox)
            large = gaussian_filter(iso, sig_vox * 1.6)
            resp = small - large
            del small, large
            resp[~allowed] = 0.0
            peak = maximum_filter(resp, size=3, mode="nearest")
            zz, yy, xx = np.nonzero((resp >= peak) & (resp > coarse))
            vals = resp[zz, yy, xx]
            if vals.size > per_scale:
                top = np.argpartition(-vals, per_scale)[:per_scale]
                zz, yy, xx, vals = zz[top], yy[top], xx[top], vals[top]
            for z, y, x, vv in zip(zz.tolist(), yy.tolist(), xx.tolist(), vals.tolist()):
                raw.append((float(vv), z, y, x, d_mm))
            del resp, peak
    del iso_t, allowed_t
    del lung_in, allowed

    # 跨尺度合并：先大尺度后小尺度。若按响应值排序，5mm 的血管断面
    # （响应 90 HU）会先占住位置，把它外围 12mm 的磨玻璃（响应 50 HU）抑制掉。
    # 同一处的大尺度响应存在，就说明那里确实有大团块，小尺度不重复计。
    raw.sort(key=lambda c: (-c[4], -c[0]))
    # 跨尺度合并成"组"：大尺度代表 + 被它吸收的小尺度极值。
    # 只留代表会丢病灶——一个淡磨玻璃旁边若冒出低响应的大尺度极值，后者会把
    # 正确的 9~10mm 峰吸收掉，自己又过不了闸门（2026-12-03 XX 左肺下叶
    # 背段 11mm 淡磨玻璃就是这么漏的：代表是 d=22mm、球形度 0.33 被拒）。
    # 所以代表失败时依次回退到组内的小尺度候选。
    groups = []
    for cand in raw:
        _, z, y, x, d_mm = cand
        placed = False
        for g in groups:
            m = g[0]
            dist = float(np.linalg.norm(
                (np.array([z, y, x], float) - np.array([m[1], m[2], m[3]], float)) * iso_sp))
            if dist < max(d_mm, m[4]) * 0.6:
                g[1].append(cand)
                placed = True
                break
        if not placed:
            groups.append((cand, []))
        if len(groups) >= max(400, max_items * 50):
            break
    n_scale = sum(1 + len(g[1]) for g in groups)
    log(f"  GGO 通道: 粗筛 {len(raw)} 个极值点，跨尺度合并后 {len(groups)} 处"
        f"（共 {n_scale} 个尺度候选）")

    # 逐个精判：先做便宜的空间/密度统计，最后才算 Hessian。
    # 顺序很关键：301 个候选里绝大多数在对比度/HU 区间就被淘汰，而球形度
    # 每个候选要算 6 次高斯二阶导（profile 里占 15.7s / 38s）。先筛后算，
    # 通过的候选通常只剩几十个，结果完全不变。
    hits = []
    vessel_dropped = 0
    ring_dropped = 0
    air_dropped = 0
    origin = np.array([s.start for s in sl], float)
    max_core_gap = _env_float("GGO_MAX_CORE_GAP_HU", 170.0)

    def _judge(cand):
        """对一个尺度候选过全部闸门；返回 (hit, 原因)，原因决定要不要换尺度重试。"""
        nonlocal vessel_dropped, ring_dropped, air_dropped
        resp_val, z, y, x, d_mm = cand
        radius = d_mm / 2.0
        # 球内与环带都只在肺野体素上统计：肺外是 -1000 填充，算进去等于拿
        # 人工台阶当对比度
        mean_in, mean_ring, core_p85, n_in, ring_in_frac = _ball_stats(
            iso, (z, y, x), radius, radius * _RING_OUT, iso_sp, lung=iso_lung)
        if n_in < 4:
            return None, "count"
        if ring_in_frac < min_ring_in:
            # 环带大部分落在肺外：这里的"对比度"主要是肺边界台阶，不是病灶
            ring_dropped += 1
            return None, "ring"
        contrast = mean_in - mean_ring
        if contrast < min_contrast:
            return None, "contrast"
        if not (-850.0 <= mean_in <= -180.0):
            return None, "hu"
        # 内部均匀度：纯磨玻璃核心与整体相差不大（<170 HU）；
        # 血管断面是"中心一根亮血管 + 周围肺"，核心会比整体亮 200 HU 以上
        if core_p85 - mean_in > max_core_gap:
            return None, "coregap"

        # 体素坐标回到原图 -> 世界坐标(mm, RAS)
        idx_orig = np.asarray([z, y, x], float) / real + origin
        # 磨玻璃成分的 CT 值（> -600 才算有肉样密度）。先算：下面的软通道要用
        dens = _ggo_density(hu_raw, idx_orig - origin, radius, spacing, lung=lung_c)

        sph, lam_max = _hessian_sphericity(iso, (z, y, x), radius, iso_sp)
        if _env_float("GGO_DEBUG", 0) > 0:
            log(f"    [dbg] {d_mm:5.1f}mm @iso({z},{y},{x}) 对比{contrast:6.1f} "
                f"球内{mean_in:7.1f} 核差{core_p85 - mean_in:5.1f} "
                f"环内{ring_in_frac:.2f} 球形{sph:.3f}")
        shape_ok = (sph >= min_sphericity and lam_max < 0)
        soft_used = False
        if (not shape_ok and faint_mode and lam_max < 0
                and d_mm >= soft_min_mm and sph >= soft_sph):
            # 大而淡的磨玻璃：Hessian 球形度被噪声压低（实测 11~15mm 病灶只有
            # 0.30~0.38），但整团实体本身是圆的。改用实体形状补一道，前提是
            # 直径够大（≥8mm 不可能是血管断面）、圆度够高、且确实是磨玻璃密度。
            ms = _mask_shape(hu_raw, idx_orig - origin, radius, spacing, lung=lung_c)
            if (ms is not None and ms["equiv_d_mm"] >= soft_min_mm
                    and ms["roundness"] >= soft_round
                    and ms["elongation"] <= 1.8
                    and (dens is None or dens.get("p75_hu") is None
                         or dens["p75_hu"] >= -600.0)
                    and (dens is None or dens.get("solid_frac", 0.0) <= 0.20)):
                shape_ok = True
                soft_used = True
                log(f"  GGO 通道: {d_mm:.1f}mm 候选球形度 {sph:.2f} 偏低，"
                    f"但实体 {ms['equiv_d_mm']}mm 圆度 {ms['roundness']} → 按淡磨玻璃收下")
        if not shape_ok:
            return None, "shape"

        # 血管断面抑制（2026-11-16）：血密度成细线而不是一团就丢掉。
        # 用原始分辨率的 hu_c 判，1mm 各向同性网格上细管会被插值抹平。
        center_c = np.asarray([z, y, x], float) / real
        vessel_suspect, vinfo = _vessel_crossing(
            hu_c, center_c, d_mm, spacing,
            blood_hu=_env_float("GGO_VESSEL_BLOOD_HU", -50.0))
        if vessel_suspect:
            vessel_dropped += 1
            log(f"  GGO 通道: 标记血管断面候选——不建结构"
                f"（血密度 {vinfo['blood_voxels']} 体素，厚 {vinfo['thick_mm']}mm，"
                f"长 {vinfo['span_mm']}mm，长厚比 {vinfo['ratio']}，"
                f"雾体占比 {vinfo['fog_frac']}）")

        world = img.affine @ np.append(idx_orig, 1.0)
        diam = _refine_diameter(iso, (z, y, x), d_mm, contrast, mean_ring, iso_sp)
        # 边界清晰度：清晰→病灶，模糊→考虑炎症（见 _margin_clarity）
        margin = None
        try:
            margin = _margin_clarity(hu_raw, lung_c, idx_orig - origin,
                                     max(1.0, float(diam) / 2.0), spacing)
        except Exception:
            margin = None
        if dens and dens.get("p75_hu") is not None and dens["p75_hu"] < min_p75:
            air_dropped += 1
            log(f"  GGO 通道: 丢弃 {diam:.1f}mm 候选——磨玻璃成分 p75 "
                f"{dens['p75_hu']:.0f} HU 低于 {min_p75:.0f} HU，整团淡如空气")
            return None, "air"
        # 球内高密度成分的形状（圆团 / 条索）。只写报告，不参与过滤：
        # 空泡型磨玻璃的中心是气，均值天生比球外暗，拿密度均值判伪影会误杀。
        # hu_raw 是 bbox 裁剪后的体数据，中心要减掉 origin
        core = _core_shape(hu_raw, idx_orig - origin, radius, spacing)
        return {
            "center_mm_ras": [round(float(t), 2) for t in world[:3]],
            "center_voxel": [int(round(t)) for t in idx_orig],
            "diameter_mm": round(float(diam), 1),
            "scale_mm": round(float(d_mm), 1),
            "mean_hu": round(float(mean_in), 1),
            "ring_hu": round(float(mean_ring), 1),
            "contrast_hu": round(float(contrast), 1),
            "core_p85_hu": round(float(core_p85), 1),
            "sphericity": round(float(sph), 2),
            # 环带落在肺野内的比例：低值意味着"对比度"里有肺边界台阶的贡献
            "ring_in_lung": round(float(ring_in_frac), 2),
            # 靠软通道放行的候选，或来自组回退（换了同组另一个尺度才检出来）。
            # 下游据此单独卡直径——这类候选的检测框虚高、误判率高，
            # 4~6mm 档实测几乎全是伪影
            "faint_only": bool(soft_used),
            "type": "part_solid" if core_p85 >= -200.0 else "pure_ggo",
            # 血管断面（血密度细线）——保留候选供复核，但不建三维结构
            "vessel_suspect": bool(vessel_suspect),
            # 球内高密度成分的形状（圆团/条索/不规则），供读片区分高危与纤维条索
            "core": core,
            # 磨玻璃成分的 CT 值分位数与判定（dense / faint / air），同上只做描述
            "density": dens,
            # 是否由「环形磨玻璃」通道补出（中心含气），读片时提示一句
            "ring_shape": False,
            "ring_multi": False,
            # 边界清晰度判定（halo_mm / edge_step / clear / nature）
            "margin": margin,
            # 排序：球形度 × 直径^1.5 × 对比度。直径权重高，因为临床关注
            # 的是 ≥8mm 的病灶；对比度封顶 150，避免亮的小斑点压过淡的大片磨玻璃
            "_rank": float(sph) * (float(diam) ** 1.5) * min(float(contrast), 150.0),
        }, "ok"

    for rep, dups in groups:
        # 回退只用于大而淡的候选：小尺度候选互相吸收属于正常去重，全量回退会把
        # 候选数放大 3~5 倍（实测 XX 3→16）；而 8mm 以上的淡磨玻璃
        # 才是会被大尺度代表吃掉的那一类（2026-12-03 XX）。
        # 组内 ≥8mm 的尺度候选全部补试：代表是坏极值（落在大团低对比度
        # 边界上）时，真正的病灶可能排在同组的第三个尺度上。
        retry = ([c for c in dups if c[4] >= 8.0]
                 if faint_mode else [])
        for cand in [rep] + retry:
            h, why = _judge(cand)
            if h is not None:
                # 组回退换尺度才捡到的候选同样算「敏感模式独有」：关掉敏感模式
                # 时这一组只会试代表，它本来就检不出来
                if faint_mode and cand is not rep:
                    h["faint_only"] = True
                hits.append(h)
                break
            # 不能因为代表失败就放弃整组：代表常常落在大团低对比度的边界上
            # （XX 那例是 22mm 极值、对比度不够），真正的病灶在同组的
            # 另一个尺度上。所以把组内 ≥8mm 的候选依次试完。
            if _env_float("GGO_DEBUG", 0) > 0:
                log(f"    [grp] {cand[4]:.1f}mm @iso({cand[1]},{cand[2]},{cand[3]}) "
                    f"被拒（{why}），组内还有 {len(retry)} 个大尺度候选待试")

    # 环形磨玻璃单独走一条通道：DoG 对中心含气的环不敏感（见 _ring_hits）
    if ring_on:
        try:
            ring_hits = _ring_hits(
                hu_raw, lung_c, spacing, origin,
                img.affine, ring_min_mm, ring_max_mm, ring_core_max,
                (ring_lo, ring_hi), ring_max_items, ves_c=ves_c, log=log)
        except Exception as e:                      # 通道失败不能拖垮整例
            ring_hits = []
            log("  GGO 通道: 环形磨玻璃通道失败（%s），跳过" % e)
        for h in ring_hits:
            if any(np.linalg.norm(np.array(h["center_mm_ras"], float)
                                  - np.array(x["center_mm_ras"], float)) < 5.0
                   for x in hits):
                continue
            hits.append(h)

    # 连续磨玻璃融合：同一片磨玻璃影上的多个 DoG 峰值合为一个病灶（2026-12-28）
    hits = _merge_contiguous_ggo(hits, iso, iso_lung, iso_sp, origin, real, log=log)
    hits.sort(key=lambda h: -h["_rank"])
    # 两个通道各自占名额，互不挤占：
    #   · 环形病灶 DoG 天生检不出（中心含气），只能靠环形通道。若与 DoG 共用
    #     max_items，它会被一堆小结节按 _rank 挤出，等于白做这条通道。
    #   · 反过来也不能让环形去顶掉 DoG 的名额——那会让「没环形病灶」的病例
    #     输出数量变化（190827 例实测 8 枚已标注纯磨玻璃全靠 DoG）。
    # 所以 DoG 仍取前 max_items 枚，环形命中额外追加（上限 ring_max_items）。
    ring_keep = [h for h in hits if h.get("ring_shape")][:ring_max_items]
    dog_keep = [h for h in hits if not h.get("ring_shape")][:max_items]
    keep = ring_keep + dog_keep
    keep.sort(key=lambda h: -h["_rank"])
    out = []
    for i, h in enumerate(keep):
        h.pop("_rank", None)
        h["index"] = i + 1
        item = {k: h[k] for k in (
            "index", "type", "center_mm_ras", "center_voxel", "diameter_mm", "scale_mm",
            "mean_hu", "ring_hu", "contrast_hu", "core_p85_hu", "sphericity",
            "ring_in_lung", "vessel_suspect", "faint_only", "core", "density",
            "ring_shape", "ring_multi", "margin")}
        if h.get("merged"):
            item["merged"] = h["merged"]
        out.append(item)

    elapsed = round(time.time() - t0, 1)
    log(f"  GGO 通道: {len(out)} 个疑似磨玻璃病灶（纯磨玻璃 "
        f"{sum(1 for h in out if h['type'] == 'pure_ggo')} / 部分实性 "
        f"{sum(1 for h in out if h['type'] == 'part_solid')}），"
        f"血管断面剔除 {vessel_dropped} 个，环带越界剔除 {ring_dropped} 个，"
        f"密度不足剔除 {air_dropped} 个，耗时 {elapsed}s")
    n_les = sum(1 for h in out if (h.get("margin") or {}).get("nature") == "lesion")
    n_inf = sum(1 for h in out if (h.get("margin") or {}).get("nature") == "inflammation")
    if n_les or n_inf:
        log(f"  GGO 通道: 边界判定 — 界限清晰（病灶）{n_les} 个 / 界限模糊（考虑炎症）{n_inf} 个")
        for h in out:
            mg = h.get("margin")
            if mg:
                log(f"    #{h['index']} {h['diameter_mm']}mm  过渡带 {mg['halo_mm']}mm  "
                    f"边缘落差 {mg['edge_step']}  → "
                    f"{'界限清晰·病灶' if mg['nature'] == 'lesion' else '界限模糊·考虑炎症'}")
    shape_cn = {"round": "圆团", "linear": "条索/片状", "mixed": "不规则"}
    dens_cn = {"dense": "典型磨玻璃密度", "faint": "淡磨玻璃（达-600）",
               "air": "整团淡于-600，不像病灶"}
    for h in out:
        c = h.get("core") or {}
        if c:
            log(f"    核 {h['index']}: {h['diameter_mm']}mm 高密度成分 "
                f"{'×'.join(str(x) for x in c['axes_mm'])}mm 圆度{c['roundness']} "
                f"→ {shape_cn.get(c['shape'], c['shape'])}")
    for h in out:
        g = h.get("density") or {}
        if g.get("p75_hu") is not None:
            log(f"    密度 {h['index']}: {h['diameter_mm']}mm 磨玻璃成分 "
                f"p25/p50/p75/p90 = {g['p25_hu']:.0f}/{g['p50_hu']:.0f}/"
                f"{g['p75_hu']:.0f}/{g['p90_hu']:.0f} HU（>−600 {g['frac_gt600']:.0%}，"
                f">−500 {g['frac_gt500']:.0%}）→ {dens_cn.get(g['tag'], g['tag'])}")
    return {"candidates": out, "elapsed_s": elapsed, "params": params}
