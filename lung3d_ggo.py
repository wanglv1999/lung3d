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


def detect_ggo(nii_path, vessel_paths=(), lung_field=None, log=None):
    """检测磨玻璃结节样病灶。

    参数
    ----
    nii_path       : CT（NIfTI），与 vessel_paths 同网格
    vessel_paths   : 血管/气管掩膜路径列表（TotalSegmentator 输出），用于排除管状结构
    lung_field     : 与 CT 同形状的肺野 bool 掩膜；None 则内部构建
    log            : 可调用对象，接收一行日志字符串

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
    params = {
        "diameter_range_mm": [min_mm, max_mm],
        "min_contrast_hu": min_contrast,
        "min_sphericity": min_sphericity,
        "min_ring_in_frac": round(min_ring_in, 2),
        "max_items": max_items,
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
    hu_c = np.where(lung_c, hu[sl], -1000.0).astype(np.float32)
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
    del lung_c, ves_c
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
    merged = []
    for cand in raw:
        _, z, y, x, d_mm = cand
        dup = False
        for m in merged:
            dist = float(np.linalg.norm(
                (np.array([z, y, x], float) - np.array([m[1], m[2], m[3]], float)) * iso_sp))
            if dist < max(d_mm, m[4]) * 0.6:
                dup = True
                break
        if not dup:
            merged.append(cand)
        if len(merged) >= max(400, max_items * 50):
            break
    log(f"  GGO 通道: 粗筛 {len(raw)} 个极值点，跨尺度合并后 {len(merged)} 个候选")

    # 逐个精判：先做便宜的空间/密度统计，最后才算 Hessian。
    # 顺序很关键：301 个候选里绝大多数在对比度/HU 区间就被淘汰，而球形度
    # 每个候选要算 6 次高斯二阶导（profile 里占 15.7s / 38s）。先筛后算，
    # 通过的候选通常只剩几十个，结果完全不变。
    hits = []
    vessel_dropped = 0
    ring_dropped = 0
    origin = np.array([s.start for s in sl], float)
    max_core_gap = _env_float("GGO_MAX_CORE_GAP_HU", 170.0)
    for resp_val, z, y, x, d_mm in merged:
        radius = d_mm / 2.0
        # 球内与环带都只在肺野体素上统计：肺外是 -1000 填充，算进去等于拿
        # 人工台阶当对比度
        mean_in, mean_ring, core_p85, n_in, ring_in_frac = _ball_stats(
            iso, (z, y, x), radius, radius * _RING_OUT, iso_sp, lung=iso_lung)
        if n_in < 4:
            continue
        if ring_in_frac < min_ring_in:
            # 环带大部分落在肺外：这里的"对比度"主要是肺边界台阶，不是病灶
            ring_dropped += 1
            continue
        contrast = mean_in - mean_ring
        if contrast < min_contrast:
            continue
        if not (-850.0 <= mean_in <= -180.0):
            continue
        # 内部均匀度：纯磨玻璃核心与整体相差不大（<170 HU）；
        # 血管断面是"中心一根亮血管 + 周围肺"，核心会比整体亮 200 HU 以上
        if core_p85 - mean_in > max_core_gap:
            continue

        sph, lam_max = _hessian_sphericity(iso, (z, y, x), radius, iso_sp)
        if sph < min_sphericity or lam_max >= 0:
            continue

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

        # 体素坐标回到原图 -> 世界坐标(mm, RAS)
        idx_orig = np.asarray([z, y, x], float) / real + origin
        world = img.affine @ np.append(idx_orig, 1.0)
        diam = _refine_diameter(iso, (z, y, x), d_mm, contrast, mean_ring, iso_sp)
        hits.append({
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
            "type": "part_solid" if core_p85 >= -200.0 else "pure_ggo",
            # 血管断面（血密度细线）——保留候选供复核，但不建三维结构
            "vessel_suspect": bool(vessel_suspect),
            # 排序：球形度 × 直径^1.5 × 对比度。直径权重高，因为临床关注
            # 的是 ≥8mm 的病灶；对比度封顶 150，避免亮的小斑点压过淡的大片磨玻璃
            "_rank": float(sph) * (float(diam) ** 1.5) * min(float(contrast), 150.0),
        })

    hits.sort(key=lambda h: -h["_rank"])
    out = []
    for i, h in enumerate(hits[:max_items]):
        h.pop("_rank", None)
        h["index"] = i + 1
        out.append({k: h[k] for k in (
            "index", "type", "center_mm_ras", "center_voxel", "diameter_mm", "scale_mm",
            "mean_hu", "ring_hu", "contrast_hu", "core_p85_hu", "sphericity",
            "ring_in_lung", "vessel_suspect")})

    elapsed = round(time.time() - t0, 1)
    log(f"  GGO 通道: {len(out)} 个疑似磨玻璃病灶（纯磨玻璃 "
        f"{sum(1 for h in out if h['type'] == 'pure_ggo')} / 部分实性 "
        f"{sum(1 for h in out if h['type'] == 'part_solid')}），"
        f"血管断面剔除 {vessel_dropped} 个，环带越界剔除 {ring_dropped} 个，耗时 {elapsed}s")
    return {"candidates": out, "elapsed_s": elapsed, "params": params}
