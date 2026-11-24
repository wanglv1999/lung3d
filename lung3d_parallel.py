#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""重建流水线的多进程执行器。

为什么单独一个模块
------------------
Windows 上 multiprocessing 只有 spawn，子进程会重新 import 入口模块。worker
放在这里（只依赖 numpy/scipy/skimage，不碰 torch / vtk 的模块级导入），子进程
起得快，也不会把父进程的 CUDA 上下文带过去（spawn 天然隔离；显式指定 spawn
是为了让 Linux 上用 fork 时也不踩「forked subprocess 里重建 CUDA」的坑）。

三处并行
--------
1. ``refine_mask_job``      动脉 / 静脉细径化，各自独立
2. ``centerline_job``       气管中心线（气管不做剪枝细径化，走 mask_centerlines）
3. ``implicit_job``         中心线 -> SDF 等值面，三个结构各自独立
4. ``mesh_job``             单结构 STL/OBJ 导出（含尺寸超限时的剪除试算）

大数组怎么传
------------
子进程自己按路径读掩膜、自己把结果 ``np.save`` 到临时文件，父进程再读回来：
512x512x315 的 bool 体积一次 pickle 要 82MB，三路来回搬纯属浪费 IO 时间。
中心线 payload 只有几十 KB，直接走返回值。
"""
import os
import pickle
import sys
import time

_CODE_DIR = os.path.dirname(os.path.abspath(__file__))
_POOL = None


# ------------------------------------------------------------------ 进程池
def _pool_size():
    try:
        n = int(os.environ.get("LUNG3D_JOBS", "3"))
    except ValueError:
        n = 3
    return max(1, min(n, 8))


def get_pool():
    """惰性创建一个常驻进程池：三个阶段（细径化 / 隐式曲面 / 网格）复用同一批
    进程，spawn 的启动开销（numpy+scipy import 约 2s）只付一次。"""
    global _POOL
    if _POOL is None:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor

        _POOL = ProcessPoolExecutor(
            max_workers=_pool_size(),
            mp_context=mp.get_context("spawn"))
    return _POOL


def shutdown_pool():
    global _POOL
    if _POOL is not None:
        try:
            _POOL.shutdown(wait=True)
        except Exception:
            pass
        _POOL = None


def run_jobs(fn, jobs, log=None):
    """按 jobs 顺序返回结果；单个任务失败不打断其它任务（结果里带 error）。"""
    if not jobs:
        return []
    return submit_all([(fn, j) for j in jobs], log=log)


def submit_all(pairs, log=None):
    """一次提交多个（可能是不同函数的）任务，全部同时跑，按给定顺序收结果。"""
    if not pairs:
        return []
    pool = get_pool()
    futs = [(j, pool.submit(fn, j)) for fn, j in pairs]
    out = []
    for j, f in futs:
        try:
            out.append(f.result())
        except Exception as e:          # 崩溃信息带回父进程，便于定位
            msg = "%s: %s" % (type(e).__name__, e)
            if log:
                log("    !! 并行任务失败（%s）: %s" % (j.get("tag") or j.get("name"), msg))
            out.append({"ok": False, "error": msg,
                        "tag": j.get("tag"), "name": j.get("name")})
    return out


# ------------------------------------------------------------------ 工具
def _ensure_path(code_dir):
    if code_dir and code_dir not in sys.path:
        sys.path.insert(0, code_dir)
    # GUI 用 pythonw.exe 启动，spawn 出来的子进程 stdout/stderr 是 None，
    # 任何库往 stderr 打一句 warning 都会 AttributeError 直接杀死 worker。
    if sys.stdout is None or sys.stderr is None:
        try:
            devnull = open(os.devnull, "w")
            sys.stdout = sys.stdout or devnull
            sys.stderr = sys.stderr or devnull
        except Exception:
            pass


def _load_mask(path):
    import numpy as np
    import nibabel as nib

    return np.asarray(nib.load(path).dataobj) > 0.5


# ------------------------------------------------------------------ 1. 细径化
def refine_mask_job(job):
    """单根血管（动脉或静脉）细径化。

    job 字段
    --------
    mask_path : 二值掩膜 nii.gz
    spacing / affine : ndarray
    frame_proj : 肺掩膜的三轴 any 投影（可选，替代整卷 frame）
    delta/frac/rmax/rmin/origin : 细径化参数（None 用默认）
    out_npy / out_pkl : 结果落盘位置
    """
    import numpy as np

    _ensure_path(job.get("code_dir") or _CODE_DIR)
    import lung3d_vessels as lv

    t0 = time.time()
    m = _load_mask(job["mask_path"])
    logs = []
    out, info = lv.refine_vessel_mask(
        m, job["spacing"],
        delta=job.get("delta"), frac=job.get("frac"),
        rmax=job.get("rmax"), rmin=job.get("rmin"),
        origin=job.get("origin"),
        affine=job.get("affine"),
        frame_proj=job.get("frame_proj"),
        log=logs.append,
    )
    del m
    np.save(job["out_npy"], out)
    del out
    with open(job["out_pkl"], "wb") as f:
        pickle.dump({"info": info, "log": logs, "seconds": time.time() - t0}, f)
    return {"ok": True, "tag": job.get("tag"), "out_npy": job["out_npy"],
            "out_pkl": job["out_pkl"], "seconds": time.time() - t0}


# ------------------------------------------------------------ 1.5 肺段网格化
def segment_mesh_job(job):
    """单个肺段的网格化（18 段彼此独立，是肺段阶段里最长的串行段）。

    标签体用 ``np.load(mmap_mode="r")`` 读：18 个任务共享同一份页缓存，
    不必把 100MB 体数据 pickle 到每个 worker。

    返回顶点/面片数组而不是 trimesh 对象：一段约 1200 面、几十 KB，
    走返回值比让 worker 存盘再读回省事；沿法线外移 offset 也在这里做掉，
    主进程只负责重建 trimesh（与串行实现的构造方式完全相同）。
    """
    import numpy as np

    _ensure_path(job.get("code_dir") or _CODE_DIR)

    t0 = time.time()
    seg = int(job["seg"])
    try:
        vol = np.load(job["vol_path"], mmap_mode="r")
        m = np.asarray(vol) == seg
        del vol
    except Exception as e:
        return {"ok": False, "seg": seg,
                "error": "%s: %s" % (type(e).__name__, e)}
    n = int(m.sum())
    if n < int(job.get("min_vox") or 1):
        return {"ok": False, "seg": seg, "n_vox": n, "empty": True,
                "seconds": time.time() - t0}

    try:
        import lung3d_mesh_vtk as mv

        old = os.environ.get(mv.ENV_FACE_BUDGET)
        os.environ[mv.ENV_FACE_BUDGET] = job["budget_env"]
        try:
            mesh = mv.mask_to_trimesh(
                m, np.asarray(job["affine"], dtype=float),
                ds_factor=float(job["ds_factor"]),
                smooth=int(job["smooth"]),
                key="segment", role="segment",
                post_smooth=job.get("post_smooth"),
                post_passband=job.get("post_passband"))
        finally:
            # 每个 worker 是独立进程，改 env 不会串到别人，但仍按原值还原
            if old is None:
                os.environ.pop(mv.ENV_FACE_BUDGET, None)
            else:
                os.environ[mv.ENV_FACE_BUDGET] = old
    except Exception as e:
        return {"ok": False, "seg": seg, "n_vox": n,
                "error": "%s: %s" % (type(e).__name__, e)}
    del m

    if mesh is None or len(mesh.faces) == 0:
        return {"ok": False, "seg": seg, "n_vox": n, "empty": True,
                "seconds": time.time() - t0}
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    off = float(job.get("offset") or 0.0)
    if off:
        verts = verts + np.asarray(mesh.vertex_normals) * off
    return {"ok": True, "seg": seg, "n_vox": n,
            "vertices": verts, "faces": faces,
            "seconds": time.time() - t0}


# ------------------------------------------------------------------ 2. 气管中心线
def centerline_job(job):
    """气管：直接骨架化出中心线（不剪枝细径化），payload 直接回父进程。

    气管是解剖上唯一确定的树，mask_centerlines 内部做闭运算 + 只留最大连通域
    + 剪 1.5mm 毛刺，与血管那套分级剪枝不是一回事，几何逻辑完全不动。
    payload 只有几十 KB，走返回值不必落盘。
    """
    _ensure_path(job.get("code_dir") or _CODE_DIR)
    import lung3d_vessels as lv

    t0 = time.time()
    m = _load_mask(job["mask_path"])
    dd = lv.mask_centerlines(m, job["spacing"], affine=job.get("affine"))
    del m
    return {"ok": dd is not None, "tag": job.get("tag"), "payload": dd,
            "seconds": time.time() - t0}


# ------------------------------------------------------------------ 3. 隐式曲面
def implicit_job(job):
    """中心线 payload -> SDF 等值面 -> 减面 -> 量化。三个结构互不依赖。"""
    import numpy as np

    _ensure_path(job.get("code_dir") or _CODE_DIR)
    import lung3d_vessels as lv

    t0 = time.time()
    dd = job["payload"]
    logs = []
    ims = lv.implicit_mesh_payload(
        np.asarray(dd["pos"]), np.asarray(dd["rad"]), np.asarray(dd["offs"]),
        max_faces=job.get("max_faces"), log=logs.append)
    return {"ok": bool(ims), "key": job.get("key"), "tag": job.get("tag"),
            "payload": ims, "log": logs, "seconds": time.time() - t0}


# ------------------------------------------------------------------ 4. 网格导出
def mesh_job(job):
    """单结构 STL/OBJ 导出，含「尺寸超限 -> 加大剪除 / 降采样」的试算循环。

    与原串行逻辑的差别只有一处：超限判断不再靠「真写一个 10MB 文件再 stat」，
    而是用三角数算二进制 STL 的精确大小（平滑只移动顶点、不改拓扑）。血管
    网格常要试 3~4 轮，这样每轮省掉一遍 VTK 平滑与写盘。
    """
    import numpy as np
    import nibabel as nib

    _ensure_path(job.get("code_dir") or _CODE_DIR)
    from lung3d_mesh_export import export_mesh

    t0 = time.time()
    name = job["name"]
    affine = np.asarray(job["affine"], float)
    logs = []

    if job.get("mask_path"):
        m = np.asarray(nib.load(job["mask_path"]).get_fdata() > 0.5)
    else:
        comb = np.asarray(nib.load(job["combined_path"]).dataobj)
        m = comb == int(job["label"])
        del comb
    n_vox = int(m.sum())
    if n_vox == 0:
        return {"ok": False, "name": name, "n_vox": 0, "log": logs,
                "record_volume": job.get("record_volume", False),
                "seconds": time.time() - t0}

    is_vessel = name in ("lung_arteries", "lung_veins")
    # 主结构（含肺叶、气管、结节）都做尺寸重试，与原串行逻辑一致；
    # 只有细径化后的血管网格（lung_*_refined）是固定 ds_factor、不重试。
    do_retry = bool(job.get("retry", True))
    target_mb = float(job.get("target_mb", 1.0))
    extra_ds = float(job.get("base_ds", 1.0))
    cur_prune = float(job.get("prune_mm", 0.0)) if is_vessel else 0.0
    stl_path = job.get("stl_path")
    obj_path = job.get("obj_path")
    final_kw = {"prune_mm": cur_prune} if is_vessel else {}

    # 血管重试会把「试算 -> 加大剪除 -> 再试算」走 4 轮，每轮的距离变换只与
    # 降采样倍数有关：同一个 cache 传给每一轮，prune_mm 变化时直接复用距离场。
    _dist_cache = {}

    def _try(ds, kw, dry):
        return export_mesh(m, affine, stl_path if not dry else None,
                           obj_path if not dry else None,
                           label_name=name, ds_factor=ds, dry_run=dry,
                           dist_cache=_dist_cache, **kw)

    if not do_retry:
        # 细径化后的血管网格：固定 ds_factor，不做尺寸重试（与原行为一致）
        ok, ntri, size_mb = _try(extra_ds, final_kw, False)
    elif is_vessel:
        # 血管默认会超限：先试算找到能落进 target_mb 的参数，再真写一次
        ok, ntri, est = _try(extra_ds, final_kw, True)
        attempt = 0
        while ok and est > target_mb and attempt < 4:
            attempt += 1
            if cur_prune < 4.0:
                cur_prune = max(cur_prune * 1.8, cur_prune + 0.6)
                final_kw = {"prune_mm": cur_prune}
                logs.append("%s: 试算 %.1fMB 超过 %.1fMB，剪除=%.1fmm"
                            % (name, est, target_mb, cur_prune))
            else:
                extra_ds *= 1.6
                logs.append("%s: 试算 %.1fMB 超过 %.1fMB，降采样=x%.1f"
                            % (name, est, target_mb, extra_ds))
            ok, ntri, est = _try(extra_ds, final_kw, True)
        if not ok:
            return {"ok": False, "name": name, "n_vox": n_vox, "log": logs,
                    "record_volume": job.get("record_volume", False),
                    "seconds": time.time() - t0}
        ok, ntri, size_mb = _try(extra_ds, final_kw, False)
    else:
        # 非血管结构基本一次就过，直接真写；真超限再降采样。
        # 超限后先用试算确认新倍数够用，避免又白写一遍大文件。
        written_ds = extra_ds
        ok, ntri, size_mb = _try(extra_ds, final_kw, False)
        n = 0
        while ok and size_mb > target_mb and n < 4:
            n += 1
            extra_ds *= 1.6
            ok2, ntri2, est = _try(extra_ds, final_kw, True)
            if not ok2:
                ok = False
                break
            logs.append("%s: %.1fMB 超过 %.1fMB，降采样=x%.1f"
                        % (name, size_mb, target_mb, extra_ds))
            if est <= target_mb:
                ok, ntri, size_mb = _try(extra_ds, final_kw, False)
                written_ds = extra_ds
                break
            ntri, size_mb = ntri2, est
        # 跑到重试上限仍超限：按最后（最大）降采样倍数落盘，与原逻辑一致
        if ok and written_ds != extra_ds:
            ok, ntri, size_mb = _try(extra_ds, final_kw, False)

    del m
    return {"ok": bool(ok), "name": name, "n_vox": n_vox, "ntri": int(ntri),
            "size_mb": float(size_mb), "log": logs,
            "record_volume": job.get("record_volume", False),
            "seconds": time.time() - t0}
