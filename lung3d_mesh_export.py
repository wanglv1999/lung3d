#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""单个结构掩膜 -> STL/OBJ 导出（skimage marching cubes + VTK 窗函数 sinc 平滑）。

为什么单独成一个模块
--------------------
原先这个函数在 ``lung3d_reconstruct`` 里，而那个模块顶层 ``import torch``
（为了让 c10.dll 早于 ITK 系 DLL 加载）。网格导出要放到子进程里并行跑，
子进程 import 它就白等 torch 启动；这个模块只依赖 numpy/scipy/skimage/vtk，
spawn 出来的 worker 直接用它最省事。

几何行为与原实现逐字一致，唯一新增是 ``dry_run``：只算三角数、按三角数
估算二进制 STL 大小，不走 VTK 管线也不写盘。血管网格经常要重试剪除阈值，
原来每轮都完整跑「marching cubes + 平滑 + 写 11MB 文件」再比大小，白扔掉
的和真做的一样多。
"""
import os

import numpy as np

STL_HEADER_BYTES = 84          # 80 字节头 + 4 字节三角数
STL_TRI_BYTES = 50             # 法向 3f + 三顶点 9f + 2 字节属性


def stl_size_mb(ntri):
    """二进制 STL 的精确大小（MB）。平滑只移动顶点、不改拓扑，所以三角数
    在平滑前后一致，用它可以准确预估最终文件大小。"""
    return (STL_HEADER_BYTES + STL_TRI_BYTES * int(ntri)) / 1048576.0


def _mask_bbox(arr):
    """掩膜非零体的外接框 [(lo,hi) x3]，空掩膜返回 None。

    用逐轴 any 归并取包围盒（三次 O(N) 布尔归并），不产生索引数组——
    np.argwhere 在这里会返回上百万个坐标，比归并慢一个量级。
    """
    axes = []
    for a in range(3):
        keep = tuple(b for b in range(3) if b != a)
        proj = arr.any(axis=keep)
        nz = np.flatnonzero(proj)
        if nz.size == 0:
            return None
        axes.append((int(nz[0]), int(nz[-1]) + 1))
    return axes


def _prune_fine_branches(arr, spacing, prune_mm, pad=1, dist_cache=None):
    """按到边界的物理距离剪掉细枝，距离变换只在左右各 pad 体素的包围盒内算。

    为什么必须局部化（2026-11-19）：``ndimage.distance_transform_edt`` 原本
    在整卷上跑，104M 体素（512×512×400）要 60 s，而血管只占 0.3%，绝大部分
    体积是匀速传播的空白。网格导出又要按 1 MB 上限重试 3~4 轮，等于同一份
    距离场算 4 遍 —— 实测动脉网格 345 s 里有 332 s 花在这上面。

    等价性：包围盒是所有前景体的外接框，bbox 外一个前景都没有；外扩 pad>=1
    体素后，bbox 表层全是背景，EDT 从这层背景出发传播，与全卷结果逐体素相同。
    本机三结构（动/静/气管）实测 pad=1 时距离场差异 0 个体素，约 26 倍加速。
    """
    from scipy import ndimage

    n_all = int(arr.sum())
    bb = _mask_bbox(arr)
    if bb is None:
        return arr
    lo, hi = [], []
    for a in range(3):
        lo.append(max(0, bb[a][0] - pad))
        hi.append(min(arr.shape[a], bb[a][1] + pad))
    sl = (slice(lo[0], hi[0]), slice(lo[1], hi[1]), slice(lo[2], hi[2]))
    sub = arr[sl]

    # 距离场只和 (arr 形状, spacing, bbox) 有关，与 prune_mm 无关。血管导出的
    # 「超限 -> 加大剪除再试算」最多循环 4 轮，同一份距离场原来要重算 4~5 遍。
    # dist_cache 由调用方在整轮重试外面创建，量级相同就直接复用。
    key = None
    if dist_cache is not None:
        key = (tuple(int(v) for v in arr.shape),
               tuple(round(float(v), 4) for v in np.asarray(spacing, float)),
               tuple(lo), tuple(hi))
    dist = dist_cache.get(key) if key is not None else None
    if dist is None:
        try:
            dist = ndimage.distance_transform_edt(sub, sampling=spacing)
        except MemoryError:
            return arr
        if key is not None:
            # 只留最近一份：ds 变化后旧距离场不会再被用到，留着纯占内存
            dist_cache.clear()
            dist_cache[key] = dist
    keep = dist >= prune_mm
    n_keep = int(keep.sum())
    if key is None:
        del dist
    # 剪除后若几乎全空(阈值过大)，保留原图避免丢失主干
    if n_keep <= 0.01 * n_all:
        return arr
    out = np.zeros(arr.shape, dtype=np.uint8)
    out[sl] = keep
    return out


def export_mesh(mask2d, affine, stl_path, obj_path=None, label_name="", smooth=8,
                ds_factor=2, prune_mm=0.0, dry_run=False, dist_cache=None):
    """用 skimage MarchingCubes + VTK 平滑把二值掩膜转成网格并导出 STL/OBJ。

    - vtkMarchingCubes 对细长管状掩膜会输出碎片网格, 改用 skimage.marching_cubes
      (保证连通性), 再用 vtkWindowedSinc 轻度平滑。
    - 坐标: 体素索引 -> RAS(仿射) -> LPS(翻转 X/Y), 使 Slicer 按 STL 的 LPS 约定正确摆放。
    - prune_mm > 0: 在降采样后按管径阈值(mm)剪除远端细血管，大幅减少三角面数。
    - dry_run: 只做掩膜预处理与等值面，返回三角数与预估 STL 大小，不建 VTK
      管线、不写盘。用于「尺寸超限就加大剪除再来一轮」的试算。

    返回
    ----
    (ok, ntri, size_mb) ：ok=False 表示掩膜为空；size_mb 为实际 STL 大小
    （dry_run 时为预估）。
    """
    from scipy import ndimage
    from skimage import measure

    arr0 = (mask2d > 0).astype(np.uint8)
    if arr0.sum() == 0:
        return False, 0, 0.0

    # 按物理体素尺寸做整数隔层抽取到 target_spacing(mm) 左右：
    # 0.379mm 薄层每 3 层取中间一层(等效 1.14mm 层厚)，纯切片操作，
    # 无插值、省显存，直接把运算量降一个量级。
    base_spacing = np.linalg.norm(affine[:3, :3], axis=0)
    target_spacing = float(os.environ.get("MESH_TARGET_SPACING_MM", "1.14"))
    stride = np.ones(3, dtype=int)
    if target_spacing > 0:
        for ax in range(3):
            if base_spacing[ax] > 1e-6 and base_spacing[ax] < target_spacing * 0.999:
                s = int(round(target_spacing / base_spacing[ax]))
                if s > 1:
                    stride[ax] = s
    if np.any(stride > 1):
        sl = tuple(slice(s // 2, None, int(s)) for s in stride)
        arr = arr0[sl]
        if arr.sum() == 0:
            arr = arr0
            spacing = base_spacing.copy()
        else:
            spacing = base_spacing * stride
    else:
        arr = arr0
        spacing = base_spacing.copy()
    del arr0

    # ds_factor 大于 1 时(调用方要求的额外降采样倍数)，再整体缩小
    extra = float(max(ds_factor, 1))
    if extra > 1.0:
        # 保留 zoom 前的 arr 作回退（arr0 此时可能已释放；且 base spacing 未必正确）
        arr_pre = arr
        arr = (ndimage.zoom(arr.astype(np.float32), 1.0 / extra, order=1) > 0.5).astype(np.uint8)
        if arr.sum() == 0:
            arr = arr_pre
        else:
            spacing = spacing * extra

    # 细血管剪除：在降采样后的体数据上，按到边界的物理距离(mm)剔除远端细枝，
    # 这是控制血管网格面数最有效的手段。距离变换只在掩膜包围盒内做。
    if prune_mm > 0 and arr.any():
        arr = _prune_fine_branches(arr, spacing, prune_mm, dist_cache=dist_cache)

    origin = (affine @ np.array([0, 0, 0, 1]))[:3]

    verts, faces, _, _ = measure.marching_cubes(arr, level=0.5)
    # skimage 返回顶点列顺序 = 数组轴顺序 (axis0,axis1,axis2) = (i,j,k)，无需交换
    ntri = int(len(faces))
    if dry_run:
        return True, ntri, stl_size_mb(ntri)

    import vtk
    import vtk.util.numpy_support as nps

    # 体素索引 -> 世界坐标(LPS)
    R = affine[:3, :3] / np.linalg.norm(affine[:3, :3], axis=0)[np.newaxis, :]
    flipxy = np.diag([-1.0, -1.0, 1.0])
    A = np.eye(3) * np.nan
    A = flipxy @ R @ np.diag(spacing)
    trans = flipxy @ origin
    world = verts @ A.T + trans

    pts = vtk.vtkPoints()
    pts.SetData(nps.numpy_to_vtk(world.astype(np.float64), deep=True))
    pd0 = vtk.vtkPolyData()
    pd0.SetPoints(pts)
    farr = np.hstack([np.full((len(faces), 1), 3), faces]).astype(np.int64).ravel()
    cells = vtk.vtkCellArray()
    cells.SetCells(len(faces), nps.numpy_to_vtk(farr, deep=True, array_type=vtk.VTK_ID_TYPE))
    pd0.SetPolys(cells)

    smoother = vtk.vtkWindowedSincPolyDataFilter()
    smoother.SetInputData(pd0)
    smoother.SetNumberOfIterations(int(smooth))
    smoother.SetPassBand(0.001)
    smoother.SetFeatureAngle(120)
    smoother.BoundarySmoothingOff()
    smoother.NonManifoldSmoothingOn()
    smoother.NormalizeCoordinatesOn()
    smoother.Update()
    poly = smoother.GetOutput()

    size_mb = stl_size_mb(ntri)
    if stl_path or obj_path:
        import shutil
        import tempfile

        # VTK 写文件同样使用 C 库 fopen，无法写含中文等非 ASCII 的路径，
        # 先写到 ASCII 临时目录再复制到目标。
        tmp_dir = tempfile.mkdtemp(prefix="lung3d_mesh_")
        try:
            if stl_path:
                tmp_stl = os.path.join(tmp_dir, "out.stl")
                writer = vtk.vtkSTLWriter()
                writer.SetFileName(tmp_stl)
                writer.SetFileTypeToBinary()
                writer.SetInputData(poly)
                writer.Write()
                shutil.copyfile(tmp_stl, stl_path)

            if obj_path:
                tmp_obj = os.path.join(tmp_dir, "out.obj")
                ow = vtk.vtkOBJWriter()
                ow.SetFileName(tmp_obj)
                ow.SetInputData(poly)
                ow.Write()
                shutil.copyfile(tmp_obj, obj_path)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
    return True, ntri, size_mb
