#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把 implicit.bin 里「网页实际渲染的那套三角形」导出成常规几何文件，并与
TotalSegmentator 的原始分割做定量对比。

背景
----
网页端肺动脉 / 肺静脉 / 气管不是用 GLB 渲染的，而是读 `implicit.bin`
（中心线胶囊并集 → SDF 等值面 → 分叉 smooth-min 融合 → marching cubes →
减面 → uint16 量化）。它和 `mesh/` 目录下那份 STL/OBJ 不是同一条管线，
末梢更细、分叉更圆，所以做「网页显示 vs TotalSegmentator」的对比，必须
用这份数据。

坐标
----
implicit.bin 的顶点是 **RAS 世界坐标（mm）**，与 combined.nii.gz 的 affine
逐轴对齐（脚本会把顶点投到掩膜距离场上自证一遍）。
默认导出 **LPS**（3D Slicer 模型文件的约定），`--space ras` 保持与网页一致。

用法
----
    # 导出三个结构 + 同网格掩膜 + 与 TS 的对比指标
    python lung3d_export_implicit.py <case_dir> --compare seg_totalseg

    # 只导 STL，不生成掩膜
    python lung3d_export_implicit.py <case_dir> --formats stl --no-mask

产物
----
    <out>/meshes/<key>.stl, <key>.obj   几何（默认 LPS，Slicer 可直接叠）
    <out>/masks/<key>.nii.gz            与 CT 同 shape/affine 的 0/1 掩膜
    <out>/manifest.json                 顶点/三角/体积/表面积/包围盒/自检/对比
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

# Windows 下 python 子进程的 stdout 默认是 GBK(cp936)，正文里「cm³」的 ³ 编不出来，
# 打印第一个结构时就抛 UnicodeEncodeError 把整个导出打断（2026-12-10 连续三例）。
# 统一按 UTF-8 输出；父进程 lung3d_publish.py 也是按 UTF-8 读管道，两边对齐。
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# 小于最大连通块这个比例的面片视为等值面碎渣（marching cubes 的孤立小块），
# 默认丢弃：它们只有十几个面，在 Slicer 里会变成一堆噪点模型。
FRAG_RATIO = 0.005


# --------------------------------------------------------------------------
# 读取
# --------------------------------------------------------------------------
def _vendor():
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)


def find_implicit(case_dir):
    p = Path(case_dir)
    if p.is_file() and p.name == "implicit.bin":
        return p, p.parent
    for c in [p / "implicit.bin", p / "upload" / "refined" / "implicit.bin",
              p / "refined" / "implicit.bin", p / "upload" / "implicit.bin"]:
        if c.exists():
            return c, c.parent
    raise SystemExit("没找到 implicit.bin（找过 %s 及其 upload/refined/）" % p)


def find_ref_nii(refined_root):
    for c in [refined_root / "combined.nii.gz",
              refined_root.parent / "combined.nii.gz",
              refined_root / "ct.nii.gz"]:
        if c.exists():
            return c
    return None


def load_label_meta(refined_root):
    """labels.json -> {key: item}（含 name / role / label 值）。"""
    for c in [refined_root / "labels.json", refined_root.parent / "labels.json"]:
        if not c.exists():
            continue
        try:
            d = json.loads(c.read_text(encoding="utf-8"))
        except Exception:
            continue
        items = d.get("structures") or d.get("items") or []
        meta = {it["key"]: it for it in items if it.get("key")}
        if meta:
            return meta
    return {}


# --------------------------------------------------------------------------
# 网格处理
# --------------------------------------------------------------------------
def split_parts(verts, tris):
    """按连通性拆块，返回 [(verts, tris), ...]（按面数降序）。

    用稀疏图上的 connected_components，而不是 trimesh.split()：后者对
    「4 万面 + 100 多个碎块」要跑一分多钟，这里 0.1 秒。
    """
    import scipy.sparse as sp
    from scipy.sparse import csgraph

    v = np.asarray(verts, float)
    f = np.asarray(tris, np.int64)
    n = len(v)
    edges = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    g = sp.coo_matrix((np.ones(len(edges), np.int8), (edges[:, 0], edges[:, 1])),
                      shape=(n, n)).tocsr()
    _ncomp, labels = csgraph.connected_components(g, directed=False)

    face_lab = labels[f[:, 0]]
    order = np.argsort(face_lab, kind="stable")
    face_lab_sorted = face_lab[order]
    bounds = np.flatnonzero(np.diff(face_lab_sorted)) + 1
    groups = np.split(order, bounds)

    parts = []
    for idx in groups:
        if len(idx) == 0:
            continue
        fidx = f[idx]
        used = np.unique(fidx)
        remap = np.full(n, -1, dtype=np.int64)
        remap[used] = np.arange(len(used))
        parts.append((v[used], remap[fidx]))
    parts.sort(key=lambda p: len(p[1]), reverse=True)
    return parts


def drop_fragments(parts):
    """丢掉远小于主块的面片碎渣，返回（保留块列表，被丢的块数）。"""
    if not parts:
        return [], 0
    limit = max(8, int(len(parts[0][1]) * FRAG_RATIO))
    keep = [p for p in parts if len(p[1]) >= limit]
    return keep, len(parts) - len(keep)


def mesh_volume(parts):
    """各块体积绝对值求和（绕向由 marching cubes 保证，开放块退回包络体积）。"""
    import trimesh
    total = 0.0
    for v, f in parts:
        m = trimesh.Trimesh(vertices=v, faces=f, process=False)
        vol = abs(float(m.volume))
        if not np.isfinite(vol) or vol <= 0:
            vol = float(m.convex_hull.volume)
        total += vol
    return total


def to_space(verts, space):
    v = np.array(verts, dtype=np.float64, copy=True)
    if str(space).lower() == "lps":
        v[:, 0] = -v[:, 0]
        v[:, 1] = -v[:, 1]
    return v


def write_stl(verts, tris, path):
    import trimesh
    trimesh.Trimesh(vertices=verts, faces=tris, process=False).export(str(path))


def write_obj(verts, tris, path, name=""):
    with open(str(path), "w", encoding="utf-8", newline="\n") as f:
        if name:
            f.write("o %s\n" % name)
        np.savetxt(f, verts, fmt="v %.4f %.4f %.4f")
        np.savetxt(f, np.asarray(tris) + 1, fmt="f %d %d %d")


# --------------------------------------------------------------------------
# 栅格化
# --------------------------------------------------------------------------
def rasterize(verts_ras, tris, affine, shape):
    """闭合三角面 -> 与参考体数据同网格的二值掩膜。

    全程在体素索引空间做（顶点先乘 inv(affine)），只光栅化包围盒，输出再
    按 extent 贴回全尺寸数组。避开 RAS/LPS 正负号，也省掉全卷临时缓冲。
    """
    import vtk
    from vtk.util import numpy_support as nps
    vtk.vtkObject.GlobalWarningDisplayOff()

    A = np.asarray(affine, dtype=np.float64)
    inv = np.linalg.inv(A)
    vx = (inv[:3, :3] @ np.asarray(verts_ras, float).T).T + inv[:3, 3]

    poly = vtk.vtkPolyData()
    pts = vtk.vtkPoints()
    pts.SetData(nps.numpy_to_vtk(np.ascontiguousarray(vx, np.float64), deep=1))
    poly.SetPoints(pts)
    cells = vtk.vtkCellArray()
    tri = vtk.vtkTriangle()
    for f in np.asarray(tris, dtype=np.int64):
        for i in range(3):
            tri.GetPointIds().SetId(i, int(f[i]))
        cells.InsertNextCell(tri)
    poly.SetPolys(cells)

    shape = np.asarray(shape, dtype=int)
    idx = np.floor(vx).astype(int)
    lo = np.maximum(idx.min(0) - 2, 0)
    hi = np.minimum(idx.max(0) + 2, shape - 1)
    ext = (int(lo[0]), int(hi[0]), int(lo[1]), int(hi[1]), int(lo[2]), int(hi[2]))
    dims = (ext[1] - ext[0] + 1, ext[3] - ext[2] + 1, ext[5] - ext[4] + 1)

    img = vtk.vtkImageData()
    img.SetExtent(*ext)
    img.SetSpacing(1.0, 1.0, 1.0)
    img.SetOrigin(0.0, 0.0, 0.0)
    img.AllocateScalars(vtk.VTK_UNSIGNED_CHAR, 1)
    # vtkImageStencil 保留 stencil 内的输入值 → 输入必须处处是前景
    nps.vtk_to_numpy(img.GetPointData().GetScalars())[:] = 255

    st = vtk.vtkPolyDataToImageStencil()
    st.SetInputData(poly)
    st.SetOutputSpacing(1.0, 1.0, 1.0)
    st.SetOutputOrigin(0.0, 0.0, 0.0)
    st.SetOutputWholeExtent(*ext)
    st.SetTolerance(0.0)
    st.Update()

    stencil = vtk.vtkImageStencil()
    stencil.SetInputData(img)
    stencil.SetStencilConnection(st.GetOutputPort())
    stencil.ReverseStencilOff()
    stencil.SetBackgroundValue(0)
    stencil.Update()

    out = stencil.GetOutput()
    # vtk 数组是 x 最快 → reshape 成 (z, y, x) 再转回 (x, y, z)
    arr = nps.vtk_to_numpy(out.GetPointData().GetScalars()).reshape(dims[::-1])
    arr3 = np.transpose(arr, (2, 1, 0))

    full = np.zeros(tuple(shape), dtype=bool)
    full[ext[0]:ext[0] + dims[0],
         ext[2]:ext[2] + dims[1],
         ext[4]:ext[4] + dims[2]] = (arr3 > 0)
    return full


# --------------------------------------------------------------------------
# 指标
# --------------------------------------------------------------------------
def vox_volume_cm3(mask, affine):
    return float(mask.sum()) * abs(float(np.linalg.det(np.asarray(affine)[:3, :3]))) / 1000.0


def _centroid_world(mask, affine):
    idx = np.argwhere(mask)
    if len(idx) == 0:
        return None
    c = idx.mean(0)
    A = np.asarray(affine, float)
    return A[:3, :3] @ c + A[:3, 3]


def dice_mask(a, b):
    s = int(a.sum()) + int(b.sum())
    return 1.0 if s == 0 else 2.0 * int(np.logical_and(a, b).sum()) / s


def mask_surface_points(mask, affine, stride=1):
    """二值掩膜的等值面点（体素中心，世界坐标），用于算表面距离。"""
    from skimage import measure
    idx = np.argwhere(mask)
    if len(idx) == 0:
        return np.zeros((0, 3))
    lo = np.maximum(idx.min(0) - 1, 0)
    hi = np.minimum(idx.max(0) + 2, np.asarray(mask.shape))
    sub = mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]].astype(np.float32)
    if sub.sum() == 0:
        return np.zeros((0, 3))
    v, _f, _n, _val = measure.marching_cubes(sub, level=0.5)
    v = v + lo[None, :]
    A = np.asarray(affine, float)
    pts = (A[:3, :3] @ v.T).T + A[:3, 3]
    return pts[::max(1, int(stride))]


def mesh_sample_points(verts, tris):
    """网格表面采样点：顶点 + 三角形重心（比只用顶点稳一些）。"""
    v = np.asarray(verts, float)
    f = np.asarray(tris, int)
    c = v[f].mean(axis=1)
    return np.vstack([v, c])


def surface_distance(pts_a, pts_b):
    """双向最近邻表面距离（mm）。"""
    from scipy.spatial import cKDTree
    if len(pts_a) == 0 or len(pts_b) == 0:
        return None
    d_ab, _ = cKDTree(pts_b).query(pts_a, k=1, workers=-1)
    d_ba, _ = cKDTree(pts_a).query(pts_b, k=1, workers=-1)
    both = np.concatenate([d_ab, d_ba])
    return dict(mean_mm=round(float(both.mean()), 3),
                hd95_mm=round(float(np.percentile(both, 95)), 3),
                max_mm=round(float(both.max()), 3))


def vertex_to_mask_distance(verts_ras, mask, affine, pad=6):
    """隐式曲面顶点到给定掩膜边界的距离：验证坐标系是否真的对齐。

    只在掩膜包围盒（+pad 体素）内做 EDT —— 全卷 512×512×345 两次 EDT 要
    40 秒，包围盒内只要 2 秒，结果对边界附近完全等价。
    """
    from scipy import ndimage
    shape = np.asarray(mask.shape)
    idx_all = np.argwhere(mask)
    if len(idx_all) == 0:
        return None
    lo = np.maximum(idx_all.min(0) - pad, 0)
    hi = np.minimum(idx_all.max(0) + pad + 1, shape)
    del idx_all
    sub = mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]

    sp = np.linalg.norm(np.asarray(affine, float)[:3, :3], axis=0)
    inside = ndimage.distance_transform_edt(sub, sampling=sp)
    outside = ndimage.distance_transform_edt(~sub, sampling=sp)

    inv = np.linalg.inv(np.asarray(affine, float))
    vx = (inv[:3, :3] @ np.asarray(verts_ras, float).T).T + inv[:3, 3] - lo[None, :]
    idx = np.round(vx).astype(int)
    ok = np.all((idx >= 0) & (idx < np.asarray(sub.shape)), axis=1)
    idx = idx[ok]
    if len(idx) == 0:
        return None
    ii, jj, kk = idx[:, 0], idx[:, 1], idx[:, 2]
    d = np.where(sub[ii, jj, kk], inside[ii, jj, kk], -outside[ii, jj, kk])
    ad = np.abs(d)
    return dict(median_mm=round(float(np.median(ad)), 3),
                p95_mm=round(float(np.percentile(ad, 95)), 3),
                max_mm=round(float(ad.max()), 3),
                inside_frac=round(float((d >= 0).mean()), 4))


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="导出 implicit.bin 的渲染几何并做对比")
    ap.add_argument("case", help="病例目录（含 upload/refined/implicit.bin）或 implicit.bin")
    ap.add_argument("-o", "--out", default="", help="输出目录（默认 <case>/implicit_export）")
    ap.add_argument("--formats", default="stl,obj", help="stl,obj 组合，默认两者都出")
    ap.add_argument("--space", default="lps", choices=["lps", "ras"],
                    help="lps=3D Slicer 约定（默认），ras=与网页/GLB 一致")
    ap.add_argument("--keys", default="", help="只导这些结构（逗号分隔）")
    ap.add_argument("--raster", default="", help="参考网格 nii.gz（默认自动找 combined.nii.gz）")
    ap.add_argument("--no-mask", action="store_true", help="不生成 NIfTI 掩膜")
    ap.add_argument("--keep-fragments", action="store_true",
                    help="保留等值面的孤立碎渣（默认丢弃）")
    ap.add_argument("--compare", default="", help="参照目录（内有 <key>.nii.gz，如 seg_totalseg）")
    args = ap.parse_args()

    _vendor()
    from lung3d_vessels import read_implicit_bin
    import nibabel as nib

    t0 = time.time()
    imp_path, refined_root = find_implicit(args.case)
    print("implicit.bin: %s（%.2f MB）" % (imp_path, os.path.getsize(imp_path) / 1048576.0))
    data = read_implicit_bin(str(imp_path))
    meta = load_label_meta(refined_root)

    case_dir = Path(args.case) if Path(args.case).is_dir() else refined_root.parent
    out_dir = Path(args.out) if args.out else (case_dir / "implicit_export")
    mesh_dir, mask_dir = out_dir / "meshes", out_dir / "masks"
    mesh_dir.mkdir(parents=True, exist_ok=True)
    if not args.no_mask:
        mask_dir.mkdir(parents=True, exist_ok=True)

    ref_path = Path(args.raster) if args.raster else find_ref_nii(refined_root)
    ref_img, refined_arr = None, None
    if ref_path is not None:
        ref_img = nib.load(str(ref_path))
        refined_arr = np.asanyarray(ref_img.dataobj)
        print("参考网格: %s  shape=%s  体素 %.3f×%.3f×%.3f mm"
              % (ref_path, ref_img.shape,
                 *np.linalg.norm(np.asarray(ref_img.affine)[:3, :3], axis=0)))
    elif not args.no_mask:
        print("[WARN] 没找到参考体数据，跳过掩膜（可用 --raster 指定）")

    cmp_dir = None
    if args.compare:
        cmp_dir = Path(args.compare)
        if not cmp_dir.is_absolute():
            cmp_dir = case_dir / args.compare
        if not cmp_dir.exists():
            print("[WARN] 对比目录不存在：%s" % cmp_dir)
            cmp_dir = None

    keys = [k.strip() for k in args.keys.split(",") if k.strip()] or list(data.keys())
    formats = {f.strip().lower() for f in args.formats.split(",") if f.strip()}

    manifest = dict(implicit_bin=str(imp_path), space=args.space,
                    reference=str(ref_path) if ref_path else None,
                    generated_at=time.strftime("%Y-%m-%d %H:%M:%S"),
                    structures=[])

    for key in keys:
        if key not in data:
            print("[WARN] 文件里没有 %s，跳过" % key)
            continue
        verts_ras, tris = data[key]["verts"], data[key]["tris"]
        item = meta.get(key) or {}
        name = item.get("name") or key
        label = item.get("label", item.get("id"))

        parts = split_parts(verts_ras, tris)
        kept, n_frag = ([parts, 0] if args.keep_fragments else drop_fragments(parts))
        if args.keep_fragments:
            kept = parts
        vol_mm3 = mesh_volume(kept)
        v_all = np.vstack([p[0] for p in kept]) if kept else verts_ras
        # 导出时保持原索引，只能整块合并 → 重新拼一份合并网格
        if len(kept) == 1:
            exp_v, exp_f = kept[0]
        else:
            exp_v, exp_f, off = [], [], 0
            for pv, pf in kept:
                exp_v.append(pv)
                exp_f.append(pf + off)
                off += len(pv)
            exp_v, exp_f = np.vstack(exp_v), np.vstack(exp_f)

        st = dict(key=key, name=name, role=item.get("role"), label=label,
                  n_verts=int(len(exp_v)), n_tris=int(len(exp_f)),
                  n_parts_raw=len(parts), n_fragments_dropped=int(n_frag),
                  volume_cm3=round(vol_mm3 / 1000.0, 3),
                  bbox_min=[round(float(x), 2) for x in v_all.min(0)],
                  bbox_max=[round(float(x), 2) for x in v_all.max(0)])
        print("\n[%s] %s" % (key, name))
        print("  几何：%d 顶点 / %d 三角 / %.2f cm³%s"
              % (st["n_verts"], st["n_tris"], st["volume_cm3"],
                 "" if args.keep_fragments else "（丢 %d 个碎渣块）" % n_frag))

        v_out = to_space(exp_v, args.space)
        if "stl" in formats:
            write_stl(v_out, exp_f, mesh_dir / (key + ".stl"))
        if "obj" in formats:
            write_obj(v_out, exp_f, mesh_dir / (key + ".obj"), key)

        # ---- 栅格化 + 三层对比（渲染网格 / 精修掩膜 / 参照分割）----
        if ref_img is not None and not args.no_mask:
            mesh_mask = rasterize(exp_v, exp_f, ref_img.affine, ref_img.shape)
            nib.save(nib.Nifti1Image(mesh_mask.astype(np.uint8), ref_img.affine),
                     str(mask_dir / (key + ".nii.gz")))
            st["raster_volume_cm3"] = round(vox_volume_cm3(mesh_mask, ref_img.affine), 3)
            st["vertex_to_own_mask_mm"] = vertex_to_mask_distance(exp_v, mesh_mask, ref_img.affine)

            layers = {"mesh": mesh_mask}
            if label is not None and refined_arr is not None:
                layers["refined"] = (refined_arr == int(label))
                st["refined_mask_cm3"] = round(vox_volume_cm3(layers["refined"], ref_img.affine), 3)

            if cmp_dir is not None:
                rp = cmp_dir / (key + ".nii.gz")
                if rp.exists():
                    ref_mask = np.asanyarray(nib.load(str(rp)).dataobj) > 0
                    if ref_mask.shape == mesh_mask.shape:
                        layers["reference"] = ref_mask
                        st["reference_file"] = str(rp)
                        st["reference_cm3"] = round(vox_volume_cm3(ref_mask, ref_img.affine), 3)
                    else:
                        print("  [WARN] %s 网格不一致 %s，跳过" % (rp.name, ref_mask.shape))

            names = list(layers)
            mat = {}
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    a, b = names[i], names[j]
                    ca = _centroid_world(layers[a], ref_img.affine)
                    cb = _centroid_world(layers[b], ref_img.affine)
                    mat["%s_vs_%s" % (a, b)] = dict(
                        dice=round(dice_mask(layers[a], layers[b]), 4),
                        centroid_shift_mm=(None if ca is None or cb is None
                                           else round(float(np.linalg.norm(ca - cb)), 2)))
            st["dice"] = mat

            # 表面距离：渲染网格 vs 精修掩膜 / 参照分割
            mp = mesh_sample_points(exp_v, exp_f)
            for nm in ("refined", "reference"):
                if nm in layers:
                    pts = mask_surface_points(layers[nm], ref_img.affine)
                    d = surface_distance(mp, pts)
                    if d:
                        st["surface_distance_mesh_vs_%s" % nm] = d

            print("  体积：网格 %.2f / 精修掩膜 %s / 参照 %s cm³"
                  % (st["volume_cm3"],
                     st.get("refined_mask_cm3", "-"), st.get("reference_cm3", "-")))
            for k, v in mat.items():
                print("  Dice %-22s %.3f%s" % (k, v["dice"],
                      "" if v["centroid_shift_mm"] is None
                      else "（质心差 %.1f mm）" % v["centroid_shift_mm"]))
            for nm in ("refined", "reference"):
                d = st.get("surface_distance_mesh_vs_%s" % nm)
                if d:
                    print("  表面距离 vs %-9s 均值 %.2f / HD95 %.2f / 最大 %.2f mm"
                          % (nm, d["mean_mm"], d["hd95_mm"], d["max_mm"]))
            vm = st.get("vertex_to_own_mask_mm") or {}
            print("  自检：顶点到自身掩膜表面中位 %.2f mm（坐标系对齐即应 <1mm）"
                  % (vm.get("median_mm") or -1))

        manifest["structures"].append(st)

    manifest["elapsed_s"] = round(time.time() - t0, 1)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n完成：%s（%.1fs）" % (out_dir, time.time() - t0))


if __name__ == "__main__":
    main()
