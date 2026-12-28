#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
肺薄层CT三维重建批处理脚本（TotalSegmentator + MONAI 肺结节检测 + VTK 3D导出）

功能：
  1. 读取 DICOM 序列或 NIfTI 文件；由 DICOM 转换得到的 ct.nii.gz 在 NIfTI
     扩展区保留 PatientID / StudyDate / AccessionNumber / UID 等标识（schema
     lung3d.dicom/1），供本地留档核查
  2. TotalSegmentator(lung_vessels) 自动分割: 肺动脉 / 肺静脉 / 气管（气道壁不再输出）
  3. MONAI RetinaNet(LUNA16) 肺结节检测 -> 结节3D边界框
  4. 合并为统一标签体数据 combined.nii.gz
  5. 每个结构分别导出 STL(binary) / OBJ 三维模型
  6. 生成 report.json 体积报告 + 结节列表
  7. 生成 labels.json 结构标注(显示名/配色/角色)，供查看端读取；
     同一份标注同时内嵌进 combined.nii.gz 的 NIfTI 头扩展（文件自描述）
  8. 可选：肺叶五叶分割（6~10 标签）、血管细径化（refined/combined.nii.gz）、
     小程序上传包（upload/，仅动脉/静脉/气管/结节）

用法：
  单个病例:  python lung3d_reconstruct.py --input DICOM目录或.nii.gz --output 输出目录
  批量病例:  python lung3d_reconstruct.py --input 含多个病例子目录的父目录 --output 输出目录
  常用选项:
    --device cuda / cpu        推理设备
    --fast                     使用 TotalSegmentator 快速模式(低分辨率,省显存)
    --nodule-score 0.3         结节检测分数阈值
    --no-nodules               跳过结节检测
    --nodule-model 目录        MONAI 结节模型目录(默认 lung3d/monai_nodule)
    --lobes                    追加肺叶五叶分割(1.5mm 精细)
    --lobes-fast               肺叶改用 3mm 模型
    --vessel-refine            血管细径化(骨架重建)，输出 refined/combined.nii.gz
    --upload-pack              生成小程序上传包 upload/
"""
import argparse
import json
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

# 控制台/管道默认 GBK(cp936)，本文件里「cm³」「⚠」等字符打印时会抛
# UnicodeEncodeError 直接中断重建（2026-12-10 导出脚本就是这么挂的）。
# 统一按 UTF-8 输出；pythonw 下 stdout 为 None，reconfigure 不存在 → 忽略。
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# 预先加载 torch：必须早于 SimpleITK / VTK 等 ITK 系库。
# 否则 ITK 先加载自带的运行时 DLL 之后，torch 的 c10.dll 会因
# [WinError 1114] 动态链接库(DLL)初始化例程失败，导致 TotalSegmentator
# 与 MONAI 全部不可用（表现为启动即报 c10.dll 加载失败）。
try:
    import torch  # noqa: F401  仅用于提前加载，实际使用处仍按需 import
except Exception:
    pass

import numpy as np

# 同目录的 lung3d_vessels.py（血管细径化）在打包/从别的目录启动时也要能 import
_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

# 减少 PyTorch CUDA 显存碎片化（需在 torch 初始化 CUDA 前设置）
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
# nnU-Net 预处理 worker 数：必须在 import nnunetv2 之前设置（其 configuration 模块在导入时读取）
os.environ.setdefault("nnUNet_def_n_proc", "2")
os.environ.setdefault("nnUNet_def_n_proc_export", "2")

# ---------------------------------------------------------------------------
# TotalSegmentator 部署引导（2026-12-14 从 lung3d_gui.py 迁到引擎层）
# 原先只有 Qt 图形界面会做这段引导；控制台/发布脚本直接调 process_case，
# 走不到它，于是打包版会去 GitHub 拉权重、并且开着匿名使用统计。
# 放在引擎里，所有入口（控制台、发布、命令行）行为一致。
# ---------------------------------------------------------------------------
_TS_BUNDLED_WEIGHTS = os.path.join(_HERE, "totalseg_weights")
if os.path.isdir(_TS_BUNDLED_WEIGHTS):
    os.environ.setdefault("TOTALSEG_WEIGHTS_PATH", _TS_BUNDLED_WEIGHTS)
    if os.environ.get("LOCALAPPDATA"):
        _ts_base = os.environ["LOCALAPPDATA"]
    elif sys.platform.startswith("linux"):
        _ts_base = os.environ.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config")
    else:
        _ts_base = os.path.expanduser("~")
    _ts_home = os.path.join(_ts_base, "Lung3D", "totalseg")
    os.environ.setdefault("TOTALSEG_HOME_DIR", _ts_home)
    try:
        os.makedirs(_ts_home, exist_ok=True)
        _cfg = os.path.join(_ts_home, "config.json")
        if not os.path.exists(_cfg):
            import json as _json
            with open(_cfg, "w", encoding="utf-8") as _f:
                _json.dump({
                    "totalseg_id": "totalseg_" + os.urandom(4).hex().upper(),
                    "send_usage_stats": False,
                    "prediction_counter": 0,
                }, _f, indent=4)
    except Exception:
        pass
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

DEVICE_DEFAULT = "cuda"


def free_gpu_memory():
    """强制释放 Python/GC 可回收对象并归还 PyTorch 显存缓存，供下一步骤使用。"""
    import gc
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# 工具：DICOM -> NIfTI
# ---------------------------------------------------------------------------
def is_dicom_file(p: Path) -> bool:
    if p.suffix.lower() in (".dcm", ".dicom"):
        return True
    # 先看 128 字节 preamble 后的 DICM 魔数：910 个文件的病例上，这一步
    # 比 pydicom.dcmread 快一个量级（只读 132 字节，不解析任何标签）。
    # 没有 preamble 的非标 DICOM 继续退回 dcmread 判定，行为不变。
    try:
        with open(p, "rb") as f:
            f.seek(128)
            if f.read(4) == b"DICM":
                return True
    except OSError:
        return False
    try:
        import pydicom
        with pydicom.dcmread(str(p), stop_before_pixels=True):
            return True
    except Exception:
        return False


def is_nifti_file(p: Path) -> bool:
    return p.is_file() and p.name.lower().endswith((".nii", ".nii.gz"))


def find_dicom_cases(root: Path):
    """root 里找病例：root 本身含DICOM -> 返回[root]；否则返回含DICOM或NIfTI的子目录。"""
    if root.is_file():
        return [root] if is_nifti_file(root) else []
    files = list(root.iterdir()) if root.is_dir() else []
    dicom_files = [f for f in files if f.is_file() and is_dicom_file(f)]
    nifti_files = [f for f in files if is_nifti_file(f)]
    if dicom_files or nifti_files:
        return [root]
    cases = []
    if root.is_dir():
        for sub in sorted(root.iterdir()):
            if not sub.is_dir():
                continue
            try:
                sub_files = list(sub.iterdir())
            except OSError:
                continue
            if any(f.is_file() and is_dicom_file(f) for f in sub_files) or any(
                is_nifti_file(f) for f in sub_files
            ):
                cases.append(sub)
    return cases


def _read_dicom_headers(files):
    """单遍读 DICOM 头：{Path: Dataset}。

    2026-11-24：一条 910 文件的 CT 病例，原来「选序列 / 排序 / 层序日志 / 几何自检」
    各自 dcmread 一遍，同一个头被读 4 次（每次约 2~4ms，合计 8~15s，而且是在
    病例开跑前纯等待）。现在只在选序列时读一遍，后面的步骤复用同一份头。
    """
    import pydicom

    out = {}
    for p in files:
        try:
            out[p] = pydicom.dcmread(str(p), stop_before_pixels=True)
        except Exception:
            pass
    return out


def _pick_best_series_file(dicom_dir: Path, series_uid: str = ""):
    """挑选用于重建的 DICOM 序列文件列表。返回 (files, headers)。

    背景：一个病例目录里常含定位像/多种序列（本次问题：910 个文件分属 4 个
    SeriesInstanceUID）。SimpleITK 的 GetGDCMSeriesFileNames 在含中文路径或
    多序列时可能只返回 1 个文件，导致读出 (X, Y, 1) 全 0 的空体数据，
    后续分割必然失败。

    策略：
      1. 若指定 series_uid，直接取该序列；
      2. 用 pydicom 统计所有序列，按「文件数最多」优先（真 CT 序列切片数远多于定位像），
         同数时取像素非空者；
      3. 同一序列内按 ImagePositionPatient / InstanceNumber 排序，保证层序正确；
      4. 过滤掉没有像素位置信息、像素全 0 的定位像序列。

    headers 一并返回，供 _sort_series_files / _layer_order_note /
    _verify_slice_geometry 复用，避免重复读盘。
    """
    files = sorted(p for p in dicom_dir.iterdir() if p.is_file() and is_dicom_file(p))
    if not files:
        return [], {}
    headers = _read_dicom_headers(files)
    if not headers:
        return [], {}
    if series_uid:
        selected = [p for p, ds in headers.items()
                    if getattr(ds, "SeriesInstanceUID", None) == series_uid]
        return _sort_series_files(selected, headers=headers), headers

    groups = {}
    for p, ds in headers.items():
        uid = getattr(ds, "SeriesInstanceUID", None)
        groups.setdefault(uid, []).append((p, ds))

    def series_rank(item):
        _, ds = item
        ipp = getattr(ds, "ImagePositionPatient", None)
        return (0 if ipp else 1, 0 if int(getattr(ds, "Rows", 0) or 0) > 1 else 1)

    best = None
    for uid, items in groups.items():
        items.sort(key=series_rank)
        # 定位像通常只有 1 个文件；优先选文件数最多的序列
        cand = (len(items), -sum(series_rank(i)[0] for i in items), uid or "")
        if best is None or cand > best[0]:
            best = (cand, items)
    if best is None:
        return [], headers
    return _sort_series_files([p for p, _ in best[1]], headers=headers), headers


def _slice_normal(iop):
    """由 ImageOrientationPatient 求层法向(row_dir × col_dir)，即体数据 k 轴方向。"""
    if iop is None or len(iop) < 6:
        return None
    r = np.asarray(iop[:3], dtype=float)
    c = np.asarray(iop[3:6], dtype=float)
    n = np.cross(r, c)
    ln = float(np.linalg.norm(n))
    if not np.isfinite(ln) or ln < 1e-6:
        return None
    return n / ln


# 层法向的主轴 -> 平扫方位。轴位(横断面)的层法向沿 ±z，矢状位沿 ±x，冠状位沿 ±y。
_PLANE_BY_NORMAL_AXIS = ("sagittal", "coronal", "axial")
_PLANE_CN = {"axial": "轴位(横断面)", "sagittal": "矢状位", "coronal": "冠状位",
             "oblique": "斜位", "unknown": "无法判定"}

# 轴位判定阈值。CT 机架倾斜(gantry tilt)可达 30°，此时 |n_z| 仍有 0.87；
# 矢状/冠状位重建的 |n_z| 基本为 0，两者拉得很开，0.85 是安全分界。
AXIAL_MIN_NZ = 0.85


def series_plane(iop):
    """判定序列方位。返回 (plane, normal)。plane 取 axial/sagittal/coronal/oblique/unknown。"""
    n = _slice_normal(iop)
    if n is None:
        return "unknown", None
    if abs(float(n[2])) >= AXIAL_MIN_NZ:
        return "axial", n
    ax = int(np.argmax(np.abs(n)))
    base = _PLANE_BY_NORMAL_AXIS[ax]
    # 法向落在两条轴之间（超过约 32° 倾角）算斜位，别硬套矢状/冠状
    if abs(float(n[ax])) < 0.94:
        return "oblique", n
    return base, n


def assert_axial_series(iop, where="", allow_nonaxial=False,
                        what="这批 DICOM 序列",
                        basis="ImageOrientationPatient 算出的层法向"):
    """非轴位序列直接拒绝：本流程的肺叶/肺段/血管分割与三维摆位全按轴位写死。

    DICOM 的层排序本身是按「IPP 在层法向上的投影」做的，对任意方位都自洽；
    但下游一串假设（层间/面内间距的含义、体数据 k 轴即头足方向、网页端摆位）
    都只对轴位成立，矢状位/冠状位重建序列喂进来能跑完却出错误的几何，
    所以宁可在这里明确报错，也不要产出一个看着像正常、实际不可信的三维模型。

    返回方位描述字符串，方便调用方写日志。
    """
    plane, n = series_plane(iop)
    desc = "%s%s" % (_PLANE_CN.get(plane, plane),
                     "" if n is None else "（层法向 %.2f,%.2f,%.2f）" % (n[0], n[1], n[2]))
    if plane == "unknown":
        print("  ⚠ 读不到 ImageOrientationPatient，无法判定方位，按原流程继续")
        return desc
    if plane == "axial" or allow_nonaxial:
        if plane != "axial":
            print("  ⚠ 非轴位序列（%s），因 --allow-nonaxial 放行，几何可能不可信" % desc)
        return desc

    hint = ("矢状位" if plane == "sagittal" else "冠状位" if plane == "coronal" else "斜位")
    raise ValueError(
        "拒绝重建：%s是【%s】重建序列，不是轴位(横断面)薄层。\n"
        "  依据：%s为 (%s)，正常轴位的层法向应接近 (0,0,±1)。\n"
        "\n"
        "  为什么必须拦：本流程的肺叶/肺段/血管分割、结节直径与体积、以及网页端的三维摆位，\n"
        "  都建立在「层栈方向 = 头足方向、层间距 = 层厚」这个前提上。%s重建序列的层栈方向是\n"
        "  左右（矢状位）或前后（冠状位），能跑完但几何不可信 —— 结节位置、体积、三维朝向都可能是错的。\n"
        "\n"
        "  请改用 PACS 里原始的轴位薄层序列重新导出（Series Description 多为 Axial / 横断面，\n"
        "  层数数百，ImageOrientationPatient ≈ 1\\0\\0\\0\\1\\0）。\n"
        "  确实要用非轴位数据加 --allow-nonaxial（后果自负）。%s"
        % (what, hint,
           basis, "" if n is None else "%.3f, %.3f, %.3f" % (n[0], n[1], n[2]),
           hint, ("  来源：" + where) if where else ""))


def assert_axial_nifti(path, allow_nonaxial=False):
    """直接喂 NIfTI 时没有 DICOM 头，用 affine 的 i/j 轴反推 IOP 再判方位。

    与 assert_axial_series 共用同一套阈值（AXIAL_MIN_NZ），避免两处判据漂移。
    affine 的列就是体数据 i/j 轴方向（≈ DICOM 的 row/col 方向），
    所以 iop = i/|i| + j/|j| 可以直接交给 series_plane。
    """
    try:
        import nibabel as nib
        aff = np.asarray(nib.load(str(path)).affine, dtype=float)
        i, j = aff[:3, 0], aff[:3, 1]
        ni, nj = float(np.linalg.norm(i)), float(np.linalg.norm(j))
    except Exception as e:
        print("  ⚠ 读 NIfTI 头失败（%s），跳过方位检查" % e)
        return "unknown"
    if not (np.isfinite(ni) and np.isfinite(nj)) or ni < 1e-6 or nj < 1e-6:
        print("  ⚠ NIfTI affine 异常，跳过方位检查")
        return "unknown"
    iop = [float(x) for x in (i / ni)] + [float(x) for x in (j / nj)]
    return assert_axial_series(
        iop, where=str(path), allow_nonaxial=allow_nonaxial,
        what="这个 NIfTI 体数据", basis="affine 的 i/j 轴算出的层法向")



def _sort_series_files(paths, headers=None):
    """按「层在体数据 k 轴上的物理位置」升序排列切片文件。

    headers: 已经读好的 {Path: Dataset}，给出时不再重复 dcmread（见
    _read_dicom_headers 的说明）。

    ⚠️ 为什么不能只按 InstanceNumber 排：
    SimpleITK/ITK 的 ImageSeriesReader 会用我们给出的文件顺序组装体数据，
    但 direction 的第 3 列取自 ImageOrientationPatient 的叉乘 —— 它对同一台设备
    恒定（轴位即 +z），**不随实际层间距的正负而变**。所以当数据的编号方向与
    层法向相反时（编号增大 z 反而减小，即「自头向足编号」，如西门子光子计数 CT
    NAEOTOM Alpha），就会得到「像素层序与 affine 声明相反」的体数据：affine 的 z
    符号错误，整卷上下镜像，进而使分割、结节检测、网格导出全部上下颠倒。
    对「自足向头编号」的常规 CT 不会暴露，因此以前一直没被发现。

    正确做法：一律按物理层位置(IPP 在层法向上的投影)升序排列，使
        k 增大 -> 沿层法向(轴位即朝头侧)前进
    与 ITK 的 direction 自洽。对常规 CT，该排序结果与按 InstanceNumber 排序完全一致，
    行为不变（不会改坏本来正确的病例）。

    IOP/IPP 缺失或投影退化(所有层投影相同)时，退回按 (InstanceNumber, z) 排序。
    """
    import pydicom

    metas = []
    for p in paths:
        ds = None
        if headers is not None:
            ds = headers.get(p)
        if ds is None:
            try:
                ds = pydicom.dcmread(str(p), stop_before_pixels=True)
            except Exception:
                pass
        inst = getattr(ds, "InstanceNumber", None) if ds is not None else None
        inst = float(inst) if inst not in (None, "") else 0.0
        ipp = getattr(ds, "ImagePositionPatient", None) if ds is not None else None
        iop = getattr(ds, "ImageOrientationPatient", None) if ds is not None else None
        metas.append((p, inst, ipp, iop))

    normal = None
    for _, _, _, iop in metas:
        normal = _slice_normal(iop)
        if normal is not None:
            break

    has_ipp = normal is not None and all(
        ipp is not None and len(ipp) >= 3 and np.all(np.isfinite(np.asarray(ipp[:3], dtype=float)))
        for _, _, ipp, _ in metas)
    if has_ipp:
        proj = [float(np.dot(np.asarray(ipp[:3], dtype=float), normal))
                for _, _, ipp, _ in metas]
        if max(proj) - min(proj) > 1e-3:          # 投影确有区分度 -> 按物理位置升序
            order = sorted(range(len(metas)), key=lambda i: (proj[i], metas[i][1]))
            return [metas[i][0] for i in order]

    # 退化：保留原行为 —— 按 (InstanceNumber, IPP z) 升序
    def key(i):
        _, inst, ipp, _ = metas[i]
        z = float(ipp[2]) if ipp is not None and len(ipp) >= 3 else 0.0
        return (inst, z)

    try:
        order = sorted(range(len(metas)), key=key)
        return [metas[i][0] for i in order]
    except Exception:
        return paths


def _layer_order_note(file_list, headers=None):
    """给出层序描述：编号方向 + 体数据 k 轴实际朝向，便于日志一眼确认。"""
    import pydicom

    try:
        insts, zs = [], []
        for p in file_list:
            ds = headers.get(p) if headers is not None else None
            if ds is None:
                ds = pydicom.dcmread(str(p), stop_before_pixels=True)
            insts.append(int(ds.InstanceNumber))
            zs.append(float(ds.ImagePositionPatient[2]))
    except Exception:
        return None
    if len(file_list) < 2:
        return None

    i_lo, i_hi = int(np.argmin(insts)), int(np.argmax(insts))
    if zs[i_lo] > zs[i_hi] + 1e-6:
        num_dir = "自头向足"
    elif zs[i_lo] < zs[i_hi] - 1e-6:
        num_dir = "自足向头"
    else:
        num_dir = "无法判定(编号与 z 无对应)"
    axis = "朝头侧(升 z)" if zs[-1] > zs[0] else "朝足侧(降 z)"
    return (f"层序自检: {len(file_list)} 层, 编号{num_dir}; "
            f"已按物理层位置升序排列 -> k 轴 {axis}, "
            f"第1层 z={zs[0]:.2f} 第{len(file_list)}层 z={zs[-1]:.2f}")


def _verify_slice_geometry(img, file_list, tol_mm=1.0, headers=None):
    """校验体数据 k 轴的几何声明是否与文件层序一致，必要时翻转纠正。

    ITK 的 direction 第 3 列由 IOP 叉乘决定，与实际层间距正负无关；若文件层序
    与法向相反（见 _sort_series_files 说明），体素层序就会与 affine 声明相反。
    这里用首末层的 ImagePositionPatient 实测物理位置校验；不自洽且 k 轴近似
    z 向时，翻转 direction 的 z 列予以纠正（ITK 的 origin 恰为第 0 层的物理位置，
    翻转后即自洽）。返回 None 表示正常，否则返回说明字符串。
    """
    import pydicom

    if not file_list or len(file_list) < 2:
        return None
    try:
        d0 = headers.get(file_list[0]) if headers is not None else None
        dN = headers.get(file_list[-1]) if headers is not None else None
        if d0 is None:
            d0 = pydicom.dcmread(str(file_list[0]), stop_before_pixels=True)
        if dN is None:
            dN = pydicom.dcmread(str(file_list[-1]), stop_before_pixels=True)
        ipp0 = np.asarray(d0.ImagePositionPatient, dtype=float)
        ippN = np.asarray(dN.ImagePositionPatient, dtype=float)
    except Exception:
        return None

    nz = img.GetSize()[2]
    p0 = np.asarray(img.TransformIndexToPhysicalPoint((0, 0, 0)), dtype=float)
    pN = np.asarray(img.TransformIndexToPhysicalPoint((0, 0, nz - 1)), dtype=float)
    err0 = float(np.linalg.norm(p0 - ipp0))
    errN = float(np.linalg.norm(pN - ippN))
    if err0 <= tol_mm and errN <= tol_mm:
        return None

    d = np.asarray(img.GetDirection(), dtype=float).reshape(3, 3)
    if abs(d[2, 2]) < 0.9:      # k 轴非 z 向，翻转 z 列无意义
        return (f"[方向自检] 体素层序与 affine 不自洽(首层偏差 {err0:.1f}mm/末层偏差 {errN:.1f}mm)，"
                f"且 k 轴非 z 向(dir_z={d[2, 2]:.2f})，无法自动纠正，请核查层序！")

    d2 = d.copy()
    d2[:, 2] *= -1.0
    img.SetDirection(tuple(float(v) for v in d2.ravel()))
    q0 = np.asarray(img.TransformIndexToPhysicalPoint((0, 0, 0)), dtype=float)
    qN = np.asarray(img.TransformIndexToPhysicalPoint((0, 0, nz - 1)), dtype=float)
    if (float(np.linalg.norm(q0 - ipp0)) <= tol_mm
            and float(np.linalg.norm(qN - ippN)) <= tol_mm):
        return (f"[方向自检] 检出体素层序与 affine 相反(首层偏差 {err0:.1f}mm/末层偏差 {errN:.1f}mm)，"
                f"已翻转 k 轴方向予以纠正")

    img.SetDirection(tuple(float(v) for v in d.ravel()))    # 纠正无效 -> 复原
    return (f"[方向自检] 体素层序与 affine 不自洽且自动纠正无效"
            f"(首层偏差 {err0:.1f}mm/末层偏差 {errN:.1f}mm)，请核查数据层序！")


# ---------------------------------------------------------------------------
# ct.nii.gz 内嵌 DICOM 患者/检查标识（本地留档）
# ---------------------------------------------------------------------------
DICOM_META_SCHEMA = "lung3d.dicom/1"
# 与 combined.nii.gz 的标签扩展同用 ecode 4（JSON 文本），读取方式一致
DICOM_META_EXT_CODE = 4


def _dicom_meta_for_nifti(headers, file_list):
    """从已读的 DICOM 头抽取患者/检查/序列标识，随 ct.nii.gz 一起留档。

    背景：ct.nii.gz 由 SimpleITK 直接写出，DICOM 的 PatientID / StudyDate /
    AccessionNumber 等标签不会进入 NIfTI，原始 DICOM 一旦移位或删除就再也查不到。
    这里把核查表需要的字段整理成 JSON 写进 NIfTI 扩展区（schema=lung3d.dicom/1）；
    没有可用的 DICOM 头（如直接喂 .nii.gz 输入）时返回 {}，不写扩展。
    """
    ds = None
    for p in (file_list or []):
        ds = (headers or {}).get(p)
        if ds is not None:
            break
    if ds is None:
        return {}

    def _s(key):
        v = getattr(ds, key, None)
        return "" if v is None else str(v).strip()

    def _f(key):
        v = getattr(ds, key, None)
        try:
            return None if v in (None, "") else round(float(v), 6)
        except (TypeError, ValueError):
            return None

    kernel = getattr(ds, "ConvolutionKernel", None)
    if kernel is not None and not isinstance(kernel, str):
        try:
            kernel = "\\".join(str(x) for x in kernel)      # pydicom MultiValue
        except TypeError:
            kernel = str(kernel)
    spacing = getattr(ds, "PixelSpacing", None)
    try:
        pixel_spacing = [round(float(x), 6) for x in spacing] if spacing else None
    except (TypeError, ValueError):
        pixel_spacing = None

    def _i(key):
        try:
            return int(getattr(ds, key, None))
        except (TypeError, ValueError):
            return None

    return {
        "schema": DICOM_META_SCHEMA,
        "patient": {
            "id": _s("PatientID"),
            "name": _s("PatientName"),
            "sex": _s("PatientSex"),
            "age": _s("PatientAge"),
            "birth_date": _s("PatientBirthDate"),
            "position": _s("PatientPosition"),
        },
        "study": {
            "study_date": _s("StudyDate"),
            "study_time": _s("StudyTime"),
            "accession_number": _s("AccessionNumber"),
            "study_id": _s("StudyID"),
            "study_uid": _s("StudyInstanceUID"),
            "description": _s("StudyDescription"),
            "institution": _s("InstitutionName"),
        },
        "series": {
            "series_uid": _s("SeriesInstanceUID"),
            "series_number": _s("SeriesNumber"),
            "description": _s("SeriesDescription"),
            "n_slices": len(file_list or []),
            "slice_thickness_mm": _f("SliceThickness"),
            "pixel_spacing_mm": pixel_spacing,
            "rows": _i("Rows"),
            "columns": _i("Columns"),
            "kvp": _f("KVP"),
            "convolution_kernel": str(kernel) if kernel else "",
            "manufacturer": _s("Manufacturer"),
            "model": _s("ManufacturerModelName"),
        },
    }


def _write_nifti_with_dicom_meta(src_nii: Path, dst_nii: Path, meta: dict):
    """把 meta 写进 NIfTI 头扩展（JSON）与 descrip，成功返回 True。

    descrip 只有 80 字节，放一行摘要（PID/SD/ACC）便于不解析扩展也能一眼看到；
    完整字段在扩展区。失败时打印告警并返回 False，由调用方回退为不含标识的原文件，
    不中断重建。
    """
    if not meta:
        return False
    try:
        import nibabel as nib

        img = nib.load(str(src_nii))
        payload = json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        img.header.extensions.append(
            nib.nifti1.Nifti1Extension(DICOM_META_EXT_CODE, payload))
        p, s = meta.get("patient", {}), meta.get("study", {})
        short = "PID=%s SD=%s ACC=%s" % (
            p.get("id") or "-", s.get("study_date") or "-",
            s.get("accession_number") or "-")
        img.header["descrip"] = short.encode("ascii", "replace")[:79]
        nib.save(img, str(dst_nii))
        return True
    except Exception as e:
        print("  ⚠ 写入 DICOM 标识到 ct.nii.gz 失败（%s），本病例 ct.nii.gz 将不含患者信息" % e)
        return False


def dicom_to_nifti(dicom_dir: Path, out_nii: Path, series_uid: str = "",
                   out_full: Path = None, allow_nonaxial: bool = False):
    """读取 DICOM 序列并写出 NIfTI。

    out_full: 若提供，先把原始全分辨率体数据写到该路径（未降采样），
              供肺结节检测使用——小结节在面内 2 倍抽取后会丢失/变形，
              检测必须用原始分辨率；分割与网格仍用降采样后的 out_nii。
              out_full 应位于 ASCII 临时目录（ITK 不支持中文路径写出）。
    allow_nonaxial: 默认拒绝矢状位/冠状位重建序列（见 assert_axial_series）。

    写出的 ct.nii.gz 头扩展区带 DICOM 患者/检查标识（见 _dicom_meta_for_nifti）。
    """
    import shutil
    import tempfile
    import SimpleITK as sitk

    file_list, headers = _pick_best_series_file(dicom_dir, series_uid)
    dicom_meta = _dicom_meta_for_nifti(headers, file_list)

    # 方位闸门：非轴位序列在进 ITK 之前就拦掉（矢状/冠状位会跑完但几何不可信）
    first_iop = None
    for p in (file_list or [None]):
        ds = headers.get(p) if (headers and p is not None) else None
        if ds is not None:
            first_iop = getattr(ds, "ImageOrientationPatient", None)
            if first_iop is not None:
                break
    plane_desc = ("未知" if first_iop is None
                  else assert_axial_series(first_iop, where=str(dicom_dir),
                                           allow_nonaxial=allow_nonaxial))
    print("  方位自检: %s" % plane_desc)

    reader = sitk.ImageSeriesReader()
    reader.MetaDataDictionaryArrayUpdateOn()
    reader.LoadPrivateTagsOn()
    if file_list:
        reader.SetFileNames([str(p) for p in file_list])
        img = reader.Execute()
        # 方向自检：确认体素层序与 affine 声明一致（防整卷上下镜像）
        note = _verify_slice_geometry(img, file_list, headers=headers)
        if note:
            print("  " + note)
        summary = _layer_order_note(file_list, headers=headers)
        if summary:
            print("  " + summary)
    else:
        # 退化为直接读取目录（部分未标号数据）
        img = sitk.ReadImage(str(dicom_dir))

    # 自检：空体数据（形状含 1 或像素全 0）说明序列选择失败，直接报错更明确
    import numpy as np
    arr = sitk.GetArrayFromImage(img)          # (z, y, x)
    if arr.ndim != 3 or min(arr.shape) < 8 or not np.any(arr):
        raise ValueError(
            f"DICOM 序列读取异常：得到体数据形状 {arr.shape}（层数过少或像素全 0）。\n"
            f"该目录可能含多个序列/定位像，请在 3D Slicer 中确认正确的 CT 序列，"
            f"或用单序列的 nii.gz 输入。")

    # 前端整数抽取降采样（纯切片、无插值，直接降低后续全部计算量）：
    #   - 面内 1024x1024 / 0.379mm -> 2 取 1 -> 512x512 / 0.758mm
    #   - 层间 0.379mm -> 3 取中间 -> 等效 1.14mm 层厚
    # 用 floor 保证只有明显薄于目标的轴才抽取（1mm 左右规格的数据不受影响）。
    sp = np.array(img.GetSpacing(), dtype=float)            # (x, y, z)
    tgt_xy = float(os.environ.get("CT_TARGET_XY_SPACING_MM", "0.76"))
    tgt_z = float(os.environ.get("CT_TARGET_Z_SPACING_MM", "1.14"))
    targets = (tgt_xy, tgt_xy, tgt_z)
    strides = [max(1, int(np.floor(t / s + 1e-6))) for t, s in zip(targets, sp)]
    if any(s > 1 for s in strides):
        # 抽取前先落盘原始全分辨率副本（结节检测用），此时 img 仍是原始分辨率
        if out_full is not None:
            out_full.parent.mkdir(parents=True, exist_ok=True)
            sitk.WriteImage(img, str(out_full))
        ox, oy, oz = [s // 2 for s in strides]              # 每组取中间
        arr = arr[oz::strides[2], oy::strides[1], ox::strides[0]]
        if arr.size == 0 or not np.any(arr):
            raise ValueError("DICOM 降采样后体数据为空，请检查切片方向与层厚信息。")
        img2 = sitk.GetImageFromArray(arr)
        img2.SetSpacing(tuple(float(v) for v in (sp * np.array(strides))))
        img2.SetOrigin(img.TransformIndexToPhysicalPoint((ox, oy, oz)))
        img2.SetDirection(img.GetDirection())
        img = img2
        del arr

    # ITK 的 nifti C 库无法写入含非 ASCII(如中文)字符的路径，
    # 因此先写到 ASCII 临时目录，再用 Python(Unicode 安全)复制到目标路径。
    out_nii.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix="lung3d_"))
    tmp_file = tmp_dir / "ct.nii.gz"
    tmp_meta = tmp_dir / "ct_meta.nii.gz"
    try:
        sitk.WriteImage(img, str(tmp_file))
        if dicom_meta and _write_nifti_with_dicom_meta(tmp_file, tmp_meta, dicom_meta):
            tmp_file = tmp_meta
            print("  留档标识已写入 ct.nii.gz: PatientID=%s StudyDate=%s AccessionNumber=%s （%s 扩展）"
                  % (dicom_meta["patient"].get("id") or "-",
                     dicom_meta["study"].get("study_date") or "-",
                     dicom_meta["study"].get("accession_number") or "-",
                     DICOM_META_SCHEMA))
        shutil.copyfile(tmp_file, out_nii)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return out_nii


def load_nifti(path: Path):
    import nibabel as nib

    return nib.load(str(path))


# ---------------------------------------------------------------------------
# 1) TotalSegmentator lung_vessels
# ---------------------------------------------------------------------------
LUNG_VESSEL_CLASSES = {
    "lung_arteries": 1,
    "lung_veins": 2,
    "lung_airways": 3,
    # 气道壁: 仅保留标签映射供历史数据/pack_data 使用，新重建不再输出(EXCLUDED_OUTPUT_KEYS)
    "lung_airways_wall": 4,
}
NODULE_LABEL = 5
# 磨玻璃灶：2026-10-26 起并入肺结节，不再作为独立结构输出。
# 用户要求网页端只保留「动脉 / 静脉 / 气管 / 结节 / 肺段」五类，
# 磨玻璃与实性结节同为病灶、同色（黄），分开列只是多一个开关。
# 做法：直接复用结节标签，combined 里两者天然合成同一块掩膜；
# 检测结果（ggo_report / ggo_in_3d）仍完整写进 report.json 备查。
GGO_LABEL = NODULE_LABEL

# 气道壁网格表面毛刺多，新重建不再输出该结构（combined/labels.json/mesh 均不含）
EXCLUDED_OUTPUT_KEYS = {"lung_airways_wall"}

# 肺叶五叶：TotalSegmentator total 任务的 10~14 类，标签依次取 6~10
LOBE_CLASSES = {
    "lung_upper_lobe_left": 6,
    "lung_lower_lobe_left": 7,
    "lung_upper_lobe_right": 8,
    "lung_middle_lobe_right": 9,
    "lung_lower_lobe_right": 10,
}
# 肺叶标签 -> 中文名，供病灶清单标注「病灶在哪个肺叶」
LOBE_CN = {6: "左肺上叶", 7: "左肺下叶", 8: "右肺上叶",
           9: "右肺中叶", 10: "右肺下叶"}

# 结构标注表：key -> (显示名, RGB 配色, 处理角色)
# 说明：这些名称属于「数据侧的标注信息」，会随 combined.nii.gz 一并写入输出目录的
# labels.json。查看端（网页 / 小程序 / 移动端）不内置任何结构名称，一律读取该文件，
# 从而让查看端保持为与领域无关的通用三维模型查看器。
# role: vessel=管状结构(按管径剪除远端细支) / wall=管壁类(单独降采样且不平滑)
#       其余取值(airway / lesion 等)仅作标注，处理上按普通结构对待。
# 配色：肺动脉=蓝、肺静脉=深红、气管=绿、肺结节=黄。
#       lung_airways_wall 条目仅用于历史数据标注，新重建不再产出该结构。
STRUCTURE_LABELS = {
    "lung_arteries":     ("肺动脉",     [0.20, 0.40, 1.00], "vessel"),
    "lung_veins":        ("肺静脉",     [0.85, 0.17, 0.17], "vessel"),
    "lung_airways":      ("气管",       [0.20, 1.00, 0.30], "airway"),
    "lung_airways_wall": ("气道壁",     [0.90, 0.60, 0.20], "wall"),
    "lung_nodules":      ("肺结节",     [1.00, 1.00, 0.10], "lesion"),
    "lung_ggo":          ("磨玻璃灶",   [1.00, 1.00, 0.10], "lesion"),
    "lung_upper_lobe_left":   ("左肺上叶", [0.95, 0.66, 0.71], "lobe"),
    "lung_lower_lobe_left":   ("左肺下叶", [0.89, 0.52, 0.59], "lobe"),
    "lung_upper_lobe_right":  ("右肺上叶", [0.63, 0.75, 0.94], "lobe"),
    "lung_middle_lobe_right": ("右肺中叶", [0.54, 0.67, 0.91], "lobe"),
    "lung_lower_lobe_right":  ("右肺下叶", [0.46, 0.60, 0.87], "lobe"),
}


# 逐病灶结节的名字随病例变化（nodule_1..N 与「结节1 20.0mm」），没法写死在
# 上面的常量表里，由主流程在生成标签时填进来。键是结构 key。
EXTRA_STRUCTURE_LABELS = {}


def build_labels_payload(labels):
    """构造 labels.json 同款标注结构：{schema, structures:[{label,key,name,role,color}]}。"""
    items = []
    for label, key in sorted(labels.items()):
        name, color, role = (STRUCTURE_LABELS.get(key)
                             or EXTRA_STRUCTURE_LABELS.get(key)
                             or (key, None, ""))
        item = {"label": int(label), "key": key, "name": name, "role": role}
        if color:
            item["color"] = list(color)
        items.append(item)
    return {"schema": "lung3d.labels/1", "structures": items}


def write_labels_json(case_dir, labels):
    """把结构标注（显示名 / 配色 / 角色）写入 case_dir/labels.json，供查看端读取。

    labels: {标签值: 结构key}，与 report.json 的 labels 字段一致。
    未在 STRUCTURE_LABELS 中登记的结构，显示名回退为 key、配色由查看端自动分配。
    """
    path = Path(case_dir) / "labels.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(build_labels_payload(labels), f, ensure_ascii=False, indent=2)
    return path


def save_combined_nifti(combined, affine, path, labels):
    """保存 combined.nii.gz，并把结构标注（与 labels.json 同款 JSON）写入 NIfTI 头扩展。

    这样单个 combined.nii.gz 即自描述：即使 labels.json 丢失，查看端/API
    仍能从文件头读回各标签值对应的显示名/配色/角色。
    """
    import nibabel as nib

    img = nib.Nifti1Image(combined, affine)
    payload = json.dumps(build_labels_payload(labels), ensure_ascii=False).encode("utf-8")
    # 扩展码 4 = NIfTI Comment（通用、各工具容忍度最高）
    img.header.extensions.append(nib.nifti1.Nifti1Extension(4, payload))
    nib.save(img, str(path))
    return Path(path)


def ts_device(device: str) -> str:
    """TotalSegmentator 用 'gpu'/'cpu'，MONAI 用 'cuda'/'cpu'，做统一转换。"""
    return "gpu" if device == "cuda" else "cpu"


def _limit_nnunet_workers(n: int):
    """限制 nnU-Net 预处理后台进程数。

    nnU-Net 默认按 CPU 核数开启多个预处理 worker，每个 worker 会把整个 CT
    体数据载入内存；层数多/体素大的 CT（如 900+ 层）会直接把内存耗尽，
    导致 "Background workers died"。这里通过环境变量强制限制为 n。
    """
    os.environ["nnUNet_def_n_proc"] = str(max(1, int(n)))
    os.environ.setdefault("nnUNet_def_n_proc_export", str(max(1, int(n))))


def run_lung_vessels(nii_path: Path, seg_dir: Path, device: str, fast: bool):
    from totalsegmentator.python_api import totalsegmentator

    seg_dir.mkdir(parents=True, exist_ok=True)
    # 默认把 nnU-Net 后台 worker 限制为 2 个，避免大体积 CT 预处理时爆内存
    _limit_nnunet_workers(int(os.environ.get("LUNG3D_NNUNET_PROC", "2")))

    t0 = time.time()
    nr_thr_resamp = int(os.environ.get("LUNG3D_NR_THR_RESAMP", "1"))
    # 导出阶段每个 worker 都要把整个分割体数据读成 float64(~1GB/512^3 级)，
    # TS 默认 nr_thr_saving=6 会在 16GB 机器上直接耗尽提交内存(MemoryError)。
    nr_thr_saving = int(os.environ.get("LUNG3D_NR_THR_SAVING", "1"))
    totalsegmentator(
        str(nii_path),
        str(seg_dir),
        task="lung_vessels",
        device=ts_device(device),
        fast=fast,
        nora_tag=True,
        quiet=True,
        nr_thr_resamp=nr_thr_resamp,
        nr_thr_saving=nr_thr_saving,
    )
    elapsed = time.time() - t0
    masks = {}
    for name in LUNG_VESSEL_CLASSES:
        p = seg_dir / f"{name}.nii.gz"
        if not p.exists():
            continue
        if name in EXCLUDED_OUTPUT_KEYS:
            # 已排除结构（如气道壁，网格毛刺多）：删除掩膜，避免带入 combined/labels/mesh
            try:
                p.unlink()
            except OSError:
                pass
            continue
        masks[name] = p
    return masks, elapsed


def run_lung_lobes(nii_path: Path, seg_dir: Path, device: str, fast: bool = False):
    """肺叶五叶分割：TotalSegmentator total 任务的 10~14 类。

    fast=False 走 1.5mm 精细模型（分片 291~295），fast=True 走 3mm 的 297。
    不用 roi_subset：那会先跑一遍 6mm 粗分割做裁剪，需要额外的 Dataset298 权重。
    """
    from totalsegmentator.python_api import totalsegmentator

    seg_dir.mkdir(parents=True, exist_ok=True)
    _limit_nnunet_workers(int(os.environ.get("LUNG3D_NNUNET_PROC", "2")))
    t0 = time.time()
    totalsegmentator(
        str(nii_path),
        str(seg_dir),
        task="total",
        device=ts_device(device),
        fast=fast,
        nora_tag=True,
        quiet=True,
        nr_thr_resamp=int(os.environ.get("LUNG3D_NR_THR_RESAMP", "1")),
        nr_thr_saving=int(os.environ.get("LUNG3D_NR_THR_SAVING", "1")),
    )
    elapsed = time.time() - t0
    masks = {}
    for name in LOBE_CLASSES:
        p = seg_dir / f"{name}.nii.gz"
        if p.exists():
            masks[name] = p
    # 说明：total 任务会同时输出全部 117 个器官掩膜，肺叶只是其中 5 个。
    # 这里刻意不做批量删除——某些环境对批量删除有保护，会中断整个流程；
    # seg_lobes 目录多出的器官掩膜不影响结果，需要时用户可自行清理。
    return masks, elapsed


# ---- 肺叶分割挪到第二张卡：与血管分割同时跑 -------------------------------
# 两段 GPU 推理互不依赖（肺叶只要 nii_path，血管只要 nii_path），但原来在流程里
# 是前后串行的，单例 110s + 140s 全算在关键路径上。改成子进程并行的两个要点：
#   ① CUDA_VISIBLE_DEVICES 只在 CUDA 初始化时生效，父进程已初始化过 CUDA，
#      所以必须起新进程、在启动前设环境变量，才能真正落到第二张卡；
#   ② 结果走 JSON 文件而不是 stdout —— pythonw 启动时子进程 stdout 可能是 None。
_TS_WORKER = Path(__file__).resolve().parent / "lung3d_ts_worker.py"


def _visible_gpu_count() -> int:
    try:
        import torch
        return int(torch.cuda.device_count())
    except Exception:
        return 0


def _free_gb(idx: int) -> float:
    try:
        import torch
        free, _total = torch.cuda.mem_get_info(idx)
        return free / float(1 << 30)
    except Exception:
        return 0.0


def start_lobes_async(nii_path, seg_dir, fast=False, gpu=None, log=print):
    """把肺叶分割丢到第二张卡先跑起来；返回句柄，稍后用 join_lobes_async 收结果。

    条件不满足（只有一张卡 / 没有 worker 脚本 / 显式关闭）时返回 None，
    调用方按原样串行执行，行为与改动前完全一致。
    """
    if os.environ.get("LUNG3D_GPU_SPLIT", "1") == "0":
        return None
    if not _TS_WORKER.exists():
        return None
    if gpu is None:
        gpu = int(os.environ.get("LUNG3D_LOBE_GPU", "1"))
    n = _visible_gpu_count()
    if n >= 2:
        gpu = min(int(gpu), n - 1)          # 默认落到第二张卡
    elif n == 1:
        # 只有一张可见卡（批处理按卡钉住进程时就是这样）。实测两段推理并发
        # 在同一张卡上与本机双卡几乎一样快（GPU 利用率只有 20% 上下，
        # 瓶颈在 nnU-Net 的 CPU 预处理与 117 个掩膜落盘），所以同卡并行也值得做；
        # 但两套模型要同时驻留，显存不够 8GB 就退回串行，避免小卡 OOM。
        need = float(os.environ.get("LUNG3D_SPLIT_MIN_FREE_GB", "8"))
        if _free_gb(0) < need:
            return None
        gpu = 0
    else:
        return None

    seg_dir = Path(seg_dir)
    seg_dir.mkdir(parents=True, exist_ok=True)
    res = seg_dir / "_ts_worker.json"
    try:
        res.unlink()
    except OSError:
        pass

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["PYTHONIOENCODING"] = "utf-8"
    cmd = [sys.executable, str(_TS_WORKER),
           "--task", "total",
           "--input", str(nii_path),
           "--output", str(seg_dir),
           "--result", str(res),
           "--code-dir", str(Path(__file__).resolve().parent)]
    if fast:
        cmd.append("--fast")
    logf = open(seg_dir / "_ts_worker.log", "w", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(cmd, cwd=str(Path(__file__).resolve().parent), env=env,
                            stdout=logf, stderr=subprocess.STDOUT,
                            stdin=subprocess.DEVNULL)
    return {"proc": proc, "logf": logf, "result": res, "seg_dir": seg_dir,
            "t0": time.time(), "gpu": gpu}


def join_lobes_async(handle, log=print):
    """等肺叶子进程结束。成功返回 (masks, seconds)；失败返回 (None, seconds) 由调用方回退。"""
    if not handle:
        return None, 0.0
    try:
        handle["proc"].wait()
    finally:
        try:
            handle["logf"].close()
        except OSError:
            pass
    elapsed = time.time() - handle["t0"]

    info = {}
    try:
        info = json.loads(Path(handle["result"]).read_text(encoding="utf-8"))
    except Exception:
        pass
    if not info.get("ok"):
        log("  !!! 肺叶并行子进程失败（回退串行）: %s"
            % (info.get("error") or "无结果文件"))
        return None, elapsed
    masks = {}
    for name in LOBE_CLASSES:
        p = Path(handle["seg_dir"]) / f"{name}.nii.gz"
        if p.exists():
            masks[name] = p
    return masks, elapsed


# ---------------------------------------------------------------------------
# 2) MONAI 肺结节检测
# ---------------------------------------------------------------------------
# 滑窗 roi 候选项：由大到小，上限即官方 bundle 的 512×512×192。
_SW_ROI_LADDER = ((512, 512, 192), (512, 512, 128), (512, 512, 96), (512, 512, 64), (256, 256, 64))
# 显存占用经验模型（本机 8GB 卡同一进程内实测两点拟合；峰值≈固定开销+随窗口体素线性增长的激活）：
#   roi 512×512×192 (50.3M 体素) -> torch 峰值 8.75GB（> 卡上 7.96GB，溢出导致抖动）
#   roi 512×512×96  (25.2M 体素) -> torch 峰值 4.73GB
#   peak_GB ≈ 0.70 + 0.160 × (roi 体素数 / 1e6)
_SW_PEAK_INTERCEPT_GB = 0.70
_SW_PEAK_PER_MVOX_GB = 0.160
# 允许占用的显存比例：留足余量，避免接近上限后 PyTorch 分配器抖动
_SW_PEAK_BUDGET_FRACTION = 0.60


def _estimate_sw_peak_gb(roi):
    return _SW_PEAK_INTERCEPT_GB + _SW_PEAK_PER_MVOX_GB * (roi[0] * roi[1] * roi[2] / 1e6)


def _pick_sliding_window_roi():
    """按可用显存挑选滑窗 roi，上限为官方 bundle 的 512×512×192。

    为什么必须按显存调：8GB 卡上官方 roi 的 torch 峰值显存达 8.75GB，**超过了卡上可用的 7.96GB**，
    分配给 PyTorch 的显存被压到接近上限后调度严重抖动（本机 Windows 上 expandable_segments
    不被支持，启动时有告警），同一份数据一次滑窗前向实测 744.3s；把 roi 缩到 512×512×96
    （总计算量不变，只是窗口更小）后峰值 4.73GB，只要 29.4s（约 25 倍），
    且前 6 个检出框与官方 roi 完全一致。
    显存充裕时仍使用官方 roi，行为不变。
    """
    import torch

    try:
        if not torch.cuda.is_available():
            return _SW_ROI_LADDER[0], "无 CUDA，roi 取官方值"
        total_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    except Exception:
        return _SW_ROI_LADDER[0], "无法读取显存信息，roi 取官方值"
    budget = _SW_PEAK_BUDGET_FRACTION * total_gb
    for roi in _SW_ROI_LADDER:
        if _estimate_sw_peak_gb(roi) <= budget:
            return roi, (f"显存 {total_gb:.1f}GB，按预算 {budget:.1f}GB 选用 roi {roi}"
                         f"（该 roi 预估峰值 {_estimate_sw_peak_gb(roi):.1f}GB）")
    return _SW_ROI_LADDER[-1], f"显存 {total_gb:.1f}GB 偏小，roi 取最小候选 {_SW_ROI_LADDER[-1]}"


class LiveLog(list):
    """既是 list（各处按 log.append 用），又实时回显到 stdout。

    重建一例要七八分钟，日志原先攒到最后才打，中途只能看到一个空文件——
    排查并行阶段的问题时完全没法定位。这里只多一个 echo，不改任何调用方。

    2026-11-19 起每行前面加 `[+123.4s]` 的进程内耗时：并行化之后，
    "哪一步吃掉了剩下的时间" 只看日志就能回答，不用再靠产物时间戳反推。
    `LUNG3D_LOG_TIME=0` 可关掉（老脚本按无前缀解析日志时用）。
    """

    def __init__(self, echo=True, stamp=None):
        super().__init__()
        # pythonw 下 sys.stdout 是 None，print 会抛异常，直接关掉回显
        self._echo = bool(echo) and sys.stdout is not None
        if stamp is None:
            stamp = (os.environ.get("LUNG3D_LOG_TIME", "1") or "1").strip() != "0"
        self._stamp = bool(stamp)
        self._t0 = time.time()
        self.marks = []            # [(label, 累计秒)]，供末尾打印阶段耗时

    def elapsed(self):
        return time.time() - self._t0

    def append(self, msg):
        msg = str(msg)
        if self._stamp:
            msg = "[+%7.1fs] %s" % (self.elapsed(), msg)
        super().append(msg)
        if self._echo:
            try:
                print(msg, flush=True)
            except Exception:
                pass

    def extend(self, items):
        for m in items:
            self.append(m)

    def mark(self, label):
        """记一个阶段边界，并记入 marks（末尾汇总各阶段耗时用）。"""
        self.marks.append((label, round(self.elapsed(), 1)))
        self.append("==== %s ====" % label)

    def stage_table(self):
        """[(阶段名, 该阶段耗时秒)] —— 相对上一个 mark 的增量。"""
        out = []
        prev = 0.0
        for label, t in self.marks:
            out.append((label, round(t - prev, 1)))
            prev = t
        out.append(("（收尾）", round(self.elapsed() - prev, 1)))
        return out


class NoduleDetector:
    def __init__(self, model_dir, device="cuda", score_thresh=0.3):
        import torch
        from monai.apps.detection.networks.retinanet_network import (
            RetinaNet,
            resnet_fpn_feature_extractor,
        )
        from monai.apps.detection.networks.retinanet_detector import RetinaNetDetector
        from monai.apps.detection.utils.anchor_utils import AnchorGeneratorWithAnchorShape
        from monai.networks.nets import resnet

        self.torch = torch
        self.score_thresh = score_thresh
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        backbone = resnet.resnet50(
            spatial_dims=3,
            n_input_channels=1,
            conv1_t_stride=[2, 2, 1],
            conv1_t_size=[7, 7, 7],
        )
        feature_extractor = resnet_fpn_feature_extractor(backbone, 3, False, [1, 2], None)
        anchor_generator = AnchorGeneratorWithAnchorShape(
            feature_map_scales=[1, 2, 4],
            base_anchor_shapes=[[6, 8, 4], [8, 6, 5], [10, 10, 6]],
        )
        self.network = RetinaNet(
            spatial_dims=3,
            num_classes=1,
            num_anchors=3,
            feature_extractor=feature_extractor,
            size_divisible=[16, 16, 8],
            use_list_output=False,
        ).to(self.device)

        ckpt = torch.load(
            os.path.join(model_dir, "models", "model.pt"),
            map_location="cpu",
            weights_only=False,
        )
        self.network.load_state_dict(ckpt)
        self.network.eval()

        self.detector = RetinaNetDetector(
            network=self.network,
            anchor_generator=anchor_generator,
            debug=False,
            spatial_dims=3,
            num_classes=1,
            size_divisible=[16, 16, 8],
        )
        self.detector.eval()  # 关键：切换到推理模式，否则会要求 GT 目标
        self.detector.set_target_keys(box_key="box", label_key="label")
        self.detector.set_box_selector_parameters(
            score_thresh=0.02, topk_candidates_per_level=1000, nms_thresh=0.22, detections_per_img=300
        )

        # 滑窗推理（与官方 bundle 的 inference.json 完全一致）：
        #   set_sliding_window_inferer(roi_size=[512,512,192], overlap=0.25,
        #                              sw_batch_size=1, mode="constant", device="cpu")
        # 触发判据同官方 RetinaNetInferer：体素数 >= roi 体素数时启用滑窗。
        # 为什么必须要：整卷一次前向时，本卷重采样后 552×552×254≈77.4M 体素，
        # 中间特征图远超 8GB 显存 -> CUDA OOM -> 自动降级 CPU（单例约 7~14 分钟）。
        # device="cpu" 指「拼接输出所在设备」，网络本身仍在 GPU 上算，
        # 只是重叠窗口的累积缓冲放 CPU，从而把显存占用压到单个窗口的量级。
        self.sw_roi_size = [512, 512, 192]
        roi_env = os.environ.get("NODULE_SW_ROI", "").strip()
        if roi_env:
            self.sw_roi_size = [int(v) for v in roi_env.replace("x", ",").split(",")]
            self.sw_roi_note = f"roi 由环境变量 NODULE_SW_ROI 指定 = {self.sw_roi_size}"
        else:
            auto_roi, self.sw_roi_note = _pick_sliding_window_roi()
            self.sw_roi_size = [int(v) for v in auto_roi]
        self.sw_overlap = float(os.environ.get("NODULE_SW_OVERLAP", "0.25"))
        self.sw_enabled = os.environ.get("NODULE_SLIDING_WINDOW", "1") != "0"
        self.sw_force = os.environ.get("NODULE_FORCE_SLIDING_WINDOW", "0") == "1"
        self.detector.set_sliding_window_inferer(
            roi_size=self.sw_roi_size,
            overlap=self.sw_overlap,
            sw_batch_size=1,
            mode="constant",
            device=os.environ.get("NODULE_SW_STITCH_DEVICE", "cpu"),
        )

    @staticmethod
    def _preprocess(nii_path):
        from monai.transforms import (
            EnsureChannelFirst,
            EnsureType,
            LoadImage,
            Orientation,
            ScaleIntensityRange,
            Spacing,
        )

        img = LoadImage(reader="itkreader")(str(nii_path))  # MetaTensor
        img = EnsureChannelFirst()(img)
        img = Orientation(axcodes="RAS")(img)
        img = Spacing(pixdim=[0.703125, 0.703125, 1.25])(img)
        img = ScaleIntensityRange(a_min=-1024.0, a_max=300.0, b_min=0.0, b_max=1.0, clip=True)(img)
        img = EnsureType()(img)
        return img

    def predict(self, nii_path):
        """返回 (boxes_cccwhd_world_RAS, scores, labels)"""
        from monai.apps.detection.transforms.dictionary import (
            AffineBoxToWorldCoordinated,
            ClipBoxToImaged,
            ConvertBoxModed,
        )
        from monai.transforms import Compose

        img = self._preprocess(nii_path)  # MetaTensor (C,H,W,D)，携带 affine
        batch_img = img.unsqueeze(0).to(self.device)

        # 与官方 RetinaNetInferer 相同的启用判据：体素数 >= 滑窗 roi 体素数时用滑窗。
        # 体数据较小(如单肺/低剂量重建)时仍走整卷一次前向，保持原有行为。
        roi_numel = int(np.prod(self.sw_roi_size))
        img_numel = int(np.prod(img.shape[1:]))
        use_inferer = bool(self.sw_enabled and (self.sw_force or img_numel >= roi_numel))
        if use_inferer:
            print(f"  [结节检测] 体数据 {tuple(int(x) for x in img.shape[1:])}={img_numel / 1e6:.1f}M "
                  f"体素 >= 滑窗 roi {tuple(self.sw_roi_size)}={roi_numel / 1e6:.1f}M，启用滑窗推理"
                  f"（{self.sw_roi_note}）")
        else:
            print(f"  [结节检测] 体数据 {tuple(int(x) for x in img.shape[1:])}={img_numel / 1e6:.1f}M "
                  f"体素 < 滑窗 roi {roi_numel / 1e6:.1f}M，整卷一次前向")

        with self.torch.no_grad():
            if self.device.type == "cuda":
                with self.torch.autocast("cuda", dtype=self.torch.float16):
                    preds = self.detector([batch_img[0]], use_inferer=use_inferer)
            else:
                preds = self.detector([batch_img[0]], use_inferer=use_inferer)

        pred = preds[0]
        box = pred["box"].to("cpu")
        label = pred["label"].to("cpu")
        score = pred["label_scores"].to("cpu")

        data = {
            "box": box,
            "label": label,
            "label_scores": score,
            "image": img.to("cpu"),  # 保留 MetaTensor 元数据供后处理使用
        } 
        post = Compose(
            [
                ClipBoxToImaged(box_keys="box", label_keys="label", box_ref_image_keys="image", remove_empty=True),
                # itkreader+affine_lps_to_ras=True 时 meta affine 已是 RAS(与nibabel一致)，
                # 因此这里用 affine_lps_to_ras=False，输出的世界坐标即 RAS，可直接用 nibabel affine 转回体素。
                AffineBoxToWorldCoordinated(box_keys="box", box_ref_image_keys="image", affine_lps_to_ras=False),
                ConvertBoxModed(box_keys="box", src_mode="xyzxyz", dst_mode="cccwhd"),
            ]
        )
        out = post(data)
        boxes = out["box"].numpy()
        scores = out["label_scores"].numpy()

        keep = scores >= self.score_thresh
        boxes = boxes[keep]
        scores = scores[keep]
        return boxes, scores, np.ones(len(boxes), dtype=np.int64)


def box_to_voxel_mask(boxes_cccwhd, nifti, shape):
    """把世界坐标(RAS,mm)下的 cccwhd 框转换成原图体素空间的椭球掩膜。"""
    aff = nifti.affine
    inv = np.linalg.inv(aff)
    mask = np.zeros(shape, dtype=np.uint8)

    def world_to_voxel(xyz):
        h = np.ones(4)
        h[:3] = xyz
        return inv @ h

    for i, b in enumerate(boxes_cccwhd):
        cx, cy, cz, w, h, d = b
        hw, hh, hd = w / 2.0, h / 2.0, d / 2.0
        corners = [
            world_to_voxel([cx + sx * hw, cy + sy * hh, cz + sz * hd])
            for sx in (-1, 1)
            for sy in (-1, 1)
            for sz in (-1, 1)
        ]
        c = np.array(corners)
        vmin = np.floor(c[:, :3].min(axis=0)).astype(int)
        vmax = np.ceil(c[:, :3].max(axis=0)).astype(int)
        center = world_to_voxel([cx, cy, cz])[:3]

        # 用角点平均步长估算体素半径
        radii = []
        for ax in range(3):
            steps = np.abs(c[:, ax] - center[ax])
            steps = steps[steps > 1e-6]
            radii.append(float(steps.mean()) if len(steps) else 1.0)

        x0 = max(0, int(vmin[0]))
        x1 = min(shape[0] - 1, int(vmax[0]))
        y0 = max(0, int(vmin[1]))
        y1 = min(shape[1] - 1, int(vmax[1]))
        z0 = max(0, int(vmin[2]))
        z1 = min(shape[2] - 1, int(vmax[2]))

        if x0 > x1 or y0 > y1 or z0 > z1:
            continue
        xx, yy, zz = np.mgrid[x0 : x1 + 1, y0 : y1 + 1, z0 : z1 + 1]
        rx, ry, rz = max(radii[0], 1e-3), max(radii[1], 1e-3), max(radii[2], 1e-3)
        inside = (
            ((xx - center[0]) / rx) ** 2
            + ((yy - center[1]) / ry) ** 2
            + ((zz - center[2]) / rz) ** 2
            <= 1.0
        )
        mask[x0 : x1 + 1, y0 : y1 + 1, z0 : z1 + 1][inside] = i + 1
    return mask


def _load_bool_cached(cache, path):
    """按路径缓存二值掩膜（>0.5）。

    一例里肺叶 5 卷、血管/气管 3 卷会被「肺段模型输入 / 肺外假阳性判据 /
    网格导出的肺叶体积」分别再读一遍，每卷 133MB 的 nii.gz 解压要 3~5 s。
    读一次共用可省 30~40 s（bool 卷每张 100 MB，重建机内存充足）。

    返回的是缓存对象本身，调用方**不得就地修改**——要用 ``a | b`` 而不是
    ``a |= b``，否则会把缓存里的掩膜改掉，后面几处就都错了。
    """
    import nibabel as nib

    key = str(path)
    a = cache.get(key)
    if a is None:
        a = np.asarray(nib.load(key).dataobj) > 0.5
        cache[key] = a
    return a


def build_lung_field(nifti, tissue_hu=-500.0, air_hu=-400.0):
    """从 CT 粗分割肺野（含肺内实性结构），返回与图像同形状的 bool 掩膜，失败返回 None。

    逐层：组织(tissue_hu 以上)填孔得身体轮廓 -> 轮廓内的低密度区(air_hu 以下)为空气；
    3D 连通域只保留肺大小量级的分量（排除肠气/气泡等），再整体填孔，
    使血管、结节等肺内实性结构包含在肺野内。
    16GB 内存约束：逐层处理，仅保留 air/field 两个布尔体，不做全量 float 转换。
    """
    from scipy import ndimage

    data = np.asanyarray(nifti.dataobj)
    if data.ndim == 4:
        data = data[..., 0]
    # 与 viewer3d 相同的启发式：未应用 RescaleIntercept 的原始存储值(0..4095) -> HU
    if data.dtype.kind in ("u", "i") and data.size and int(data.min()) >= 0 and int(data.max()) <= 4095:
        data = data.astype(np.int16) - 1024

    shape = data.shape[:3]
    air = np.zeros(shape, dtype=bool)
    for k in range(shape[2]):
        sl = data[:, :, k]
        body = ndimage.binary_fill_holes(sl > tissue_hu)
        air[:, :, k] = body & (sl < air_hu)
    if not air.any():
        return None

    lab, _ = ndimage.label(air)
    sizes = np.bincount(lab.ravel())
    if sizes.size <= 1:
        return None
    comp_sizes = sizes[1:]                       # 0 是背景
    ids = np.arange(1, sizes.size)
    biggest = int(comp_sizes.max())
    if biggest <= 0:
        return None
    # 只保留 >= 最大分量 10% 的（左右肺通常经气管连成 1~2 个大分量），最多取 4 个
    sel = ids[comp_sizes >= 0.10 * biggest]
    if sel.size > 4:
        sel = sel[np.argsort(comp_sizes[comp_sizes >= 0.10 * biggest])[-4:]]
    del ids, comp_sizes, sizes, air

    field = np.isin(lab, sel)
    field = ndimage.binary_fill_holes(field)     # 肺内实性结构(血管/结节)算入肺野
    return field


def filter_nodules_outside_lung(boxes, scores, nifti, lung_field, margin_mm=None):
    """剔除中心落在肺组织以外的检测框。

    中心在肺野内 -> 保留；中心不在肺野内但在距肺野 margin_mm 以内 -> 保留
    （容许紧贴胸膜/纵隔的结节，减小误删）；超出 -> 删除。
    margin_mm 默认取环境变量 NODULE_LUNG_MARGIN_MM（缺省 2）。
    2026-11-19 由 8 收到 2：8mm 的容差把肋骨/胸壁/纵隔里的假阳性也放了进来
    （实测有一例 9.8mm 球、球内均 HU +176 的肋骨假阳性，整球吊在肺外），
    收紧到 2mm 只留真正紧贴胸膜的结节；剩余漏网的再由
    lung3d_lesions.build_lesion_masks 的「越出肺野+球内高密度」判据兜底。
    返回 (boxes, scores, removed_count)。lung_field 为 None 时原样返回。
    """
    if lung_field is None or len(boxes) == 0:
        return boxes, scores, 0
    from scipy import ndimage

    if margin_mm is None:
        margin_mm = float(os.environ.get("NODULE_LUNG_MARGIN_MM", "2"))
    inv = np.linalg.inv(nifti.affine)
    shape = lung_field.shape
    spacing = np.linalg.norm(nifti.affine[:3, :3], axis=0)   # 各轴体素间距(mm)
    spacing = np.where(spacing < 1e-6, 1.0, spacing)
    # 窗口半径：margin 对应的体素数 + 1（窗口内 EDT 在 <=margin 范围内等价于全场距离）
    rad = np.ceil(margin_mm / spacing).astype(int) + 1

    boxes = np.asarray(boxes)
    scores = np.asarray(scores)
    keep = np.zeros(len(boxes), dtype=bool)
    for i, b in enumerate(boxes):
        c = inv @ np.array([b[0], b[1], b[2], 1.0])
        idx = np.rint(c[:3]).astype(int)
        if np.any(idx < 0) or np.any(idx >= np.array(shape)):
            continue  # 图像外 -> 删除
        if lung_field[tuple(idx)]:
            keep[i] = True
            continue
        lo = np.maximum(idx - rad, 0)
        hi = np.minimum(idx + rad + 1, np.array(shape))
        sub = lung_field[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        if not sub.any():
            continue  # 窗口内无肺野 -> 删除
        dist = ndimage.distance_transform_edt(~sub, sampling=spacing)
        if float(dist[tuple(idx - lo)]) <= margin_mm:
            keep[i] = True
    removed = int((~keep).sum())
    return boxes[keep], scores[keep], removed


# ---------------------------------------------------------------------------
# 3) 合并 + 体积报告
# ---------------------------------------------------------------------------
def build_ggo_mask(shape, spacing, candidates, max_items=None, log=None):
    """把磨玻璃候选转成体素掩膜，返回 (mask, used)。

    形状用球体、直径取 ggo 通道用 50% 对比等值面重测出的 diameter_mm。
    不用阈值分割真实形状的原因：纯磨玻璃的 HU(-800~-500) 与正常肺实质(-880)
    大面积重叠，任何绝对阈值都切不出边界，硬切只会得到不规则碎块，在三维里
    比一个规整的球更误导。球体表达的是「位置 + 尺寸」，与临床报直径的口径一致。
    """
    m = np.zeros(shape, dtype=bool)
    used = []
    cands = list(candidates or [])
    if not cands:
        return m, used
    if max_items is None:
        try:
            max_items = int(os.environ.get("GGO_MESH_MAX_ITEMS", "3"))
        except Exception:
            max_items = 3
    # 三维里只画「值得看」的尺寸：<6mm 的候选在 512³ 体数据上就是个米粒大的点，
    # 混在肺门血管里既看不清又容易被当成噪点；这类小病灶留在 report.json 里。
    try:
        min_mm = float(os.environ.get("GGO_MESH_MIN_MM", "6.0"))
    except Exception:
        min_mm = 6.0

    sp = np.asarray(spacing, dtype=float).ravel()
    if sp.size != 3 or not np.all(sp > 0):
        sp = np.array([1.0, 1.0, 1.0])

    for c in cands[:max(0, max_items)]:
        try:
            cz, cy, cx = (float(v) for v in c.get("center_voxel"))
            d_mm = float(c.get("diameter_mm") or 0.0)
        except (TypeError, ValueError):
            continue
        r_mm = d_mm / 2.0
        # 直径太小（默认 <6mm）的候选不画进三维，只留在文字报告里
        if not np.isfinite([cz, cy, cx]).all() or d_mm < max(3.0, min_mm):
            continue
        rz, ry, rx = r_mm / sp
        z0 = max(0, int(np.floor(cz - rz))); z1 = min(shape[0], int(np.ceil(cz + rz)) + 1)
        y0 = max(0, int(np.floor(cy - ry))); y1 = min(shape[1], int(np.ceil(cy + ry)) + 1)
        x0 = max(0, int(np.floor(cx - rx))); x1 = min(shape[2], int(np.ceil(cx + rx)) + 1)
        if z1 <= z0 or y1 <= y0 or x1 <= x0:
            continue
        gz = (np.arange(z0, z1, dtype=np.float32) - cz) * sp[0]
        gy = (np.arange(y0, y1, dtype=np.float32) - cy) * sp[1]
        gx = (np.arange(x0, x1, dtype=np.float32) - cx) * sp[2]
        d2 = (gz[:, None, None] ** 2 + gy[None, :, None] ** 2 + gx[None, None, :] ** 2)
        m[z0:z1, y0:y1, x0:x1] |= (d2 <= r_mm * r_mm)
        used.append({
            "index": c.get("index"),
            "diameter_mm": round(d_mm, 1),
            "center_voxel": [int(round(cz)), int(round(cy)), int(round(cx))],
            "center_mm_ras": c.get("center_mm_ras"),
        })

    if log is not None and used:
        vv = float(np.prod(sp)) / 1000.0
        vol = float(m.sum()) * vv
        log.append(
            "  磨玻璃灶并入肺结节（同一标签 %d）：%d 个，直径 %s mm，合计 %.2f cm³"
            % (GGO_LABEL, len(used),
               "/".join("%.1f" % u["diameter_mm"] for u in used), vol))
        skipped = len(cands) - len(used)
        if skipped > 0:
            log.append("    （另有 %d 个候选 <%.0fmm 或超出上限，未画入三维，见 report.json）"
                       % (skipped, min_mm))
    return m, used


def build_combined(mask_paths, shape, affine, nodule_mask=None, nodule_label=5,
                   lobe_masks=None, override_masks=None, ggo_mask=None,
                   ggo_label=None):
    combined = np.zeros(shape, dtype=np.uint8)
    import nibabel as nib

    # 先铺肺叶，血管/气管后写，避免管状结构被肺叶标签覆盖
    for name, label in LOBE_CLASSES.items():
        p = (lobe_masks or {}).get(name)
        if not p:
            continue
        data = np.asarray(nib.load(str(p)).get_fdata() > 0.5)
        if data.shape != shape:
            continue
        combined[data] = label

    for name, label in LUNG_VESSEL_CLASSES.items():
        if name in EXCLUDED_OUTPUT_KEYS:
            continue
        if override_masks and name in override_masks:
            # 细径化后的血管掩膜直接来自内存，不再读文件
            data = np.asarray(override_masks[name])
            if data.shape != shape:
                continue
            combined[data] = label
            continue
        p = mask_paths.get(name)
        if not p:
            continue
        img = nib.load(str(p))
        data = img.get_fdata()
        data = np.asarray(data > 0.5)
        if data.shape != shape:
            data = np.pad(data, [(0, max(0, shape[i] - data.shape[i])) for i in range(3)])
            data = data[: shape[0], : shape[1], : shape[2]]
        combined[data] = label
    if nodule_mask is not None:
        combined[nodule_mask > 0] = nodule_label
    # 磨玻璃灶最后写：它要在最上层，不能被肺叶/血管标签盖掉
    if ggo_mask is not None and ggo_mask.any():
        combined[np.asarray(ggo_mask, dtype=bool)] = (GGO_LABEL if ggo_label is None
                                                      else int(ggo_label))
    return combined


def build_upload_combined(masks, shape, artery, vein, nodule_mask,
                          nodule_label=5, ggo_mask=None, ggo_label=None,
                          lesion_masks=None):
    """上传用的精简标签体：1 动脉 / 2 静脉 / 3 气管 / 5 结节 / 40+ 逐病灶结节

    不从 build_combined 的结果裁剪，而是重新叠加：否则被气管壁(4)、肺叶(6~10)
    覆盖掉的血管位置会变成空洞。
    2026-10-26 起磨玻璃并入结节（同用标签 5），肺叶也不再进上传包——肺段模型
    需要肺叶当输入通道，但肺段已经是最终输出，肺叶只算不传。
    2026-11-16 起改成逐病灶独立标签（lesion_masks），每个结节在后端就是一条
    独立结构；此时 nodule_mask / ggo_mask 不再使用，避免同一个病灶画两次。
    """
    import nibabel as nib

    up = np.zeros(shape, dtype=np.uint8)
    up[np.asarray(artery, dtype=bool)] = 1
    up[np.asarray(vein, dtype=bool)] = 2
    p = masks.get("lung_airways")
    if p:
        aw = np.asarray(nib.load(str(p)).dataobj) > 0.5
        if aw.shape == shape:
            up[aw] = 3
    if lesion_masks:
        # 逐病灶：病灶标签写在最上层，各自独立。
        # 2026-11-19 起传入的是 build_lesion_masks 的 entry（带 bbox/sub），
        # 走局部写入——全卷布尔赋值每个球要扫 1 亿体素；同时兼容旧的
        # (label, 全卷掩膜) 二元组。
        import lung3d_lesions as _lles
        for _lm in lesion_masks:
            if isinstance(_lm, dict):
                _lles.paint_lesion(up, _lm)
                continue
            _lab, _m = _lm
            if _m is not None and np.asarray(_m).any():
                up[np.asarray(_m, dtype=bool)] = int(_lab)
        return up
    if nodule_mask is not None:
        up[nodule_mask > 0] = nodule_label
    if ggo_mask is not None and np.asarray(ggo_mask).any():
        up[np.asarray(ggo_mask, dtype=bool)] = (GGO_LABEL if ggo_label is None
                                                else int(ggo_label))
    return up


def build_solid_lobe_masks(lobe_masks, shape, spacing, inner_masks, log=None):
    """把 TotalSegmentator 的肺叶掩膜补成「实心区域」，返回 {key: bool 数组}。

    为什么必须补：TS 的肺叶掩膜把肺内血管/气管的位置挖掉了，直接出网格会在肺叶
    上留下一整套管状隧道。实测左肺上叶体素 152.8 万、欧拉数 0（有隧道），网格
    欧拉数 −240；渲成 20% 半透明后，隧道内壁（>2000 cm²）比肺叶外表面
    （1346 cm²）还大，满屏都是噪点状纹理。
    scipy 的 binary_fill_holes 补不了：这些隧道在肺门处是通到外面去的。

    做法：把「被血管/气管/病灶占掉的体素」按最近肺叶补回去。
    距离变换在 3 倍降采样上做（内存只有全分辨率的 1/27，2G 容器也扛得住），
    再 order=0 上采样，误差约 2mm——只影响肺叶内部补洞，不动胸膜面轮廓。
    """
    import nibabel as nib
    from scipy import ndimage as ndi

    lobes = {}
    for key in LOBE_CLASSES:
        p = (lobe_masks or {}).get(key)
        if not p:
            continue
        try:
            a = np.asarray(nib.load(str(p)).dataobj) > 0.5
        except Exception:
            continue
        if a.shape == shape:
            lobes[key] = a
    if not lobes:
        return {}

    lab = np.zeros(shape, dtype=np.uint8)
    for key, a in lobes.items():
        lab[a] = LOBE_CLASSES[key]

    free = np.zeros(shape, dtype=bool)
    for a in (inner_masks or ()):
        if a is not None and np.asarray(a).shape == shape:
            free |= np.asarray(a, dtype=bool)
    free &= (lab == 0)
    n_free = int(free.sum())
    if n_free:
        ds = 3
        small = np.ascontiguousarray(lab[::ds, ::ds, ::ds])
        sp = np.asarray(spacing, dtype=float) * ds
        _dist, inds = ndi.distance_transform_edt(small == 0, sampling=sp,
                                                return_indices=True)
        del _dist
        near = small[inds[0], inds[1], inds[2]]
        del inds
        near_up = ndi.zoom(near, ds, order=0)[:shape[0], :shape[1], :shape[2]]
        lab = np.where(free & (near_up > 0), near_up, lab).astype(np.uint8)
        if log is not None:
            log.append("    肺叶补实心：%d 个体素（血管/气管/病灶）按最近肺叶归属"
                       % n_free)
    return {k: (lab == LOBE_CLASSES[k]) for k in lobes}


def write_upload_pack(case_dir, case_name, masks, shape, affine, packs,
                      nodule_mask, log, ggo_mask=None, lobe_masks=None,
                      refine_info=None, implicit=True, seg_items=None,
                      seg_dir=None, lesion_masks=None, lesion_defs=None,
                      airway_cl=None):
    """生成上传包：每版一个精简 nii + 一个自包含 zip。

    packs: [(variant, 动脉掩膜, 静脉掩膜), ...]，variant 取 original / refined

    为什么一定要用这里出的 zip，而不是把整个病例目录打包：
    病例目录里的 combined.nii.gz 是桌面版用的完整标签（含肺叶 6~10），
    后端会把这些也当结构做成网格；这个 zip 里只有 combined.nii.gz 一个精简标签文件。
    """
    import lung3d_vessels as lv
    import nibabel as nib

    manifest = {}
    up_orig = None

    # 肺叶自 2026-10-26 起不再进上传包：肺段已经是最终输出，肺叶只是肺段模型的
    # 输入通道，页面上再叠一层肺叶会遮住段边界。build_solid_lobe_masks 保留，
    # 供历史病例或需要时手动调用。
    _ = lobe_masks

    for variant, a_arr, v_arr in packs:
        if a_arr is None or v_arr is None:
            continue
        up = build_upload_combined(masks, shape, a_arr, v_arr, nodule_mask,
                                   ggo_mask=ggo_mask,
                                   lesion_masks=lesion_masks)
        # 逐病灶结节的标签是运行时才定的（40 起），白名单要跟着放宽，
        # 否则这里会把所有结节标签当成「意外标签」剔掉。
        lesion_ids = [int(e["label"]) if isinstance(e, dict) else int(e[0])
                      for e in (lesion_masks or [])]
        allowed = set(lv.UPLOAD_LABEL_IDS) | set(lesion_ids)
        got = [int(x) for x in np.unique(up) if int(x) > 0]
        if not set(got) <= allowed:
            log.append(f"  !!! 上传包出现意外标签 {got}，已剔除")
            up = np.where(np.isin(up, sorted(allowed)), up, 0).astype(up.dtype)
            got = [int(x) for x in np.unique(up) if int(x) > 0]
        d = case_dir / "upload" / variant
        d.mkdir(parents=True, exist_ok=True)
        p = d / "combined.nii.gz"
        meta = lv.make_label_meta(up, affine, variant, case=case_name,
                                  label_ids=tuple(lv.UPLOAD_META_IDS) + tuple(lesion_ids),
                                  extra_defs=lesion_defs or None)
        lv.save_labeled_nifti(up, affine, p, meta)
        with open(d / "labels.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        # 肺段：只在 refined 版带（original 版血管没剪枝，段边界参考价值低，
        # 也避免 zip 翻倍）。清单单独一份 segments.json，不改动 labels.json 的
        # 标签体系——肺段不在 combined 里，没有 label 值可用。
        seg_files = []
        seg_json = None
        if variant == "refined" and seg_items:
            seg_json = d / "segments.json"
            with open(seg_json, "w", encoding="utf-8") as f:
                json.dump({"structures": seg_items}, f, ensure_ascii=False, indent=2)
            for it in seg_items:
                sp_glb = (seg_dir or (case_dir / "upload" / "segments")) / it["mesh_file"]
                if sp_glb.exists():
                    seg_files.append(sp_glb)
        zp = case_dir / "upload" / f"lung3d_upload_{variant}.zip"
        # 中心线：只随 refined 版走（original 的血管没剪枝，中心线没意义）。
        # 动脉/静脉直接用细径化时顺手打包的那份；气管现算一次。
        cl_file = None
        im_file = None
        if refine_info and variant == "refined":
            payloads = {}
            for k, nm in (("lung_arteries", "artery"), ("lung_veins", "vein")):
                dd = (refine_info.get(nm) or {}).get("centerlines")
                if dd:
                    payloads[k] = dd
            aw = masks.get("lung_airways")
            if aw:
                if airway_cl:
                    # 细径化阶段已经跟动脉/静脉并行算好，直接复用
                    payloads["lung_airways"] = airway_cl
                else:
                    try:
                        m_aw = np.asarray(nib.load(str(aw)).dataobj) > 0.5
                        sp0 = np.linalg.norm(np.asarray(affine)[:3, :3], axis=0)
                        dd = lv.mask_centerlines(m_aw, sp0, affine=affine)
                        if dd:
                            payloads["lung_airways"] = dd
                    except Exception as e:
                        log.append(f"  !!! 气管中心线生成失败（将退回三角网格）: {e}")
            if payloads:
                # 连通性体检：血管/气管是延续的树，骨架断开一定是上游出了问题。
                # 只报警不改数据（补桥等于伪造解剖结构），便于定位掩膜/剪枝缺陷。
                for k in sorted(payloads):
                    dd = payloads[k]
                    try:
                        conn = lv.centerline_connectivity(
                            dd["pos"], dd["rad"], dd["offs"])
                        log.append("  " + lv.format_connectivity(conn, tag=k))
                        if conn.get("fragmented"):
                            log.append("  [WARN] %s 骨架不连通，网格会出现碎块：%s"
                                       % (k, conn.get("warn")))
                    except Exception as e:
                        log.append("  [WARN] %s 连通性检测失败: %s" % (k, e))
                clp = d / "centerlines.bin"
                if lv.write_centerlines_bin(payloads, clp):
                    cl_file = clp
                    log.append(
                        "  centerlines.bin (%.0f KB)：%s"
                        % (clp.stat().st_size / 1024.0,
                           "、".join("%s %d 点" % (k, len(v["pos"]))
                                    for k, v in payloads.items())))
                # 隐式曲面版（SDF + marching cubes）：分叉处天然圆角，
                # 没有扫掠的过渡球相切折痕。面数按结构给。
                # 2026-11-04 从 72000/72000/42000 降到 40000/40000/24000：
                # 实测 VTK 精确点到面误差（exp14_facebudget.py，病例 100555）
                #   动脉 7.2万 mean 0.036 p95 0.092 → 4万 mean 0.061 p95 0.156
                #   静脉 7.2万 mean 0.041 p95 0.103 → 4万 mean 0.068 p95 0.172
                #   气管 4.2万 mean 0.026 p95 0.069 → 2.4万 mean 0.046 p95 0.120
                # 按弦高 r(1-cos(π/n)) 反推，最细支仍有 9 边形（4 万）；
                # 再降到 2.4 万只剩 4.6 边形，放大能看出棱，所以那是下限。
                # implicit.bin 三角 186k → 104k，单例省约 0.7MB。
                if implicit and payloads:
                    try:
                        # 面数上限维持 4 万：实测同一例提到 9.5 万面，网格
                        # 碎块从 23 个涨到 86 个（细支碎点不再被减面抹掉），
                        # 显著碎块 5→7，并没有改善。真正要去掉碎点靠
                        # implicit_mesh_payload 里的 min_part_verts 过滤。
                        lim = {"lung_arteries": 40000, "lung_veins": 40000,
                               "lung_airways": 24000}
                        # 三个结构的 SDF 等值面互不依赖，各自独立成一棵树，
                        # 并行跑；结果仍按 payloads 的顺序写回，implicit.bin
                        # 的字节内容与串行完全一致。
                        import lung3d_parallel as lp

                        _code_dir = str(Path(__file__).resolve().parent)
                        _jobs = [dict(key=k, tag=k, payload=payloads[k],
                                      max_faces=lim.get(k, 60000),
                                      code_dir=_code_dir) for k in payloads]
                        log.append("  隐式曲面：%d 个结构并行…" % len(_jobs))
                        ims = {}
                        for _r in lp.run_jobs(lp.implicit_job, _jobs, log=log.append):
                            for _line in _r.get("log") or []:
                                log.append(_line)
                            if _r.get("ok") and _r.get("payload"):
                                ims[_r["key"]] = _r["payload"]
                            else:
                                log.append("  !!! 隐式曲面失败（%s）: %s"
                                           % (_r.get("key"), _r.get("error")))
                        imp = d / "implicit.bin"
                        if lv.write_implicit_bin(ims, imp):
                            im_file = imp
                            log.append(
                                "  implicit.bin (%.0f KB)：%s"
                                % (imp.stat().st_size / 1024.0,
                                   "、".join("%s %d 三角" % (k, v["ntris"])
                                            for k, v in ims.items())))
                    except Exception as e:
                        log.append(f"  !!! 隐式曲面生成失败（退回中心线扫掠）: {e}")
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
            z.write(p, "combined.nii.gz")
            z.write(d / "labels.json", "labels.json")
            if cl_file is not None:
                z.write(cl_file, "centerlines.bin")
            if im_file is not None:
                z.write(im_file, "implicit.bin")
            if seg_json is not None:
                z.write(seg_json, "segments.json")
            # 病灶清单：网页侧栏逐条显示用。不带它，小程序/网页上就只剩
            # 一个合并后的「肺结节」体积，看不出里面有几个、在哪个肺段。
            _lesion_json = Path(case_dir) / "lesions.json"
            if _lesion_json.exists():
                z.write(_lesion_json, "lesions.json")
            # GLB 本身已是二进制打包格式，再 deflate 收益很小，直接存储
            for sp_glb in seg_files:
                z.write(sp_glb, "meshes/" + sp_glb.name,
                        compress_type=zipfile.ZIP_STORED)
        manifest[variant] = f"{variant}/combined.nii.gz"
        if variant == "original":
            up_orig = up
        body = len([x for x in meta["structures"] if x["included"]])
        log.append(f"  上传包: upload/{variant}/combined.nii.gz "
                   f"({p.stat().st_size/1048576:.2f} MB，{body} 个结构，标签 {got}"
                   f"{'，+%d 个肺段' % len(seg_files) if seg_files else ''})")
        log.append(f"           upload/{zp.name} "
                   f"({zp.stat().st_size/1048576:.2f} MB，可直接发到小程序)")

    lab = lv.make_label_meta(
        up_orig if up_orig is not None else np.zeros(shape, np.uint8),
        affine, "table", case=case_name, label_ids=lv.UPLOAD_META_IDS)
    lab["variants"] = manifest
    lab["note"] = ("included=true 为本包实际包含的结构；气管壁(4)已排除，但保留名称便于"
                   "前端映射；磨玻璃灶并入结节（同用标签 5）；肺段在 segments.json 与"
                   " meshes/seg01-18.glb，不走标签体系")
    with open(case_dir / "upload" / "labels.json", "w", encoding="utf-8") as f:
        json.dump(lab, f, ensure_ascii=False, indent=2)

    readme = case_dir / "upload" / "上传说明.txt"
    readme.write_text(
        "网页/小程序上传请用这里的 lung3d_upload_refined.zip：\n"
        "  里面是 combined.nii.gz（标签 1 动脉 / 2 静脉 / 3 气管 / 5 结节，磨玻璃已并入结节）\n"
        "  + meshes/seg01-18.glb（18 个肺段，本地已网格化，服务端直接使用）\n"
        "  + segments.json（肺段编号、中文名、配色、体积）\n"
        "  + centerlines.bin / implicit.bin（血管与气管的中心线与隐式曲面）\n"
        "  + labels.json（结构中文名、配色、role）。\n\n"
        "网页端共 5 类结构：动脉 / 静脉 / 气管 / 结节 / 肺段。肺叶不再输出。\n"
        "肺段默认 20% 半透明，点一下可切到 0/20/50/100%。\n",
        encoding="utf-8")
    return manifest


# 单个结构的 STL/OBJ 导出搬到了 lung3d_mesh_export：网格导出现在走子进程
# 并行，而本模块顶层 import torch（为了 c10.dll 早于 ITK 系 DLL 加载），
# worker 不该为了一个导出函数白等 torch 启动。
from lung3d_mesh_export import export_mesh  # noqa: F401


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def process_case(case_input: Path, case_dir: Path, args):
    """处理单个病例；负责创建并在结束后清理临时全分辨率 CT 目录。"""
    import shutil
    import tempfile

    tmp_root = Path(tempfile.mkdtemp(prefix="lung3d_full_"))
    try:
        return _process_case_impl(case_input, case_dir, args, tmp_root)
    finally:
        # 进程池要在删临时目录之前收掉：worker 的结果还落在 tmp_root 里
        try:
            import lung3d_parallel as _lp
            _lp.shutdown_pool()
        except Exception:
            pass
        shutil.rmtree(tmp_root, ignore_errors=True)


def _process_case_impl(case_input: Path, case_dir: Path, args, tmp_root: Path):
    import nibabel as nib

    case_dir.mkdir(parents=True, exist_ok=True)
    log = LiveLog()
    log.append(f"[{case_input.name}] 开始处理")
    report_segments = None
    # 肺段标签体（1~18，x/y/z），只有跑了肺段模型才有；病灶清单用它标注「在哪一段」
    seg_vol = None

    # 1. 转 NIfTI
    log.mark("① 启动")
    # 结节检测用的原始全分辨率 CT（tempfile: ASCII 路径，ITK 才能写出）。
    # 分割/网格仍用降采样后的 nii_path。
    full_nii = None
    nii_direct = False
    if case_input.is_dir():
        niftis = [f for f in case_input.iterdir() if is_nifti_file(f)]
        has_dicom = any(f.is_file() and is_dicom_file(f) for f in case_input.iterdir())
        if has_dicom:
            nii_path = case_dir / "ct.nii.gz"
            full_nii = tmp_root / "ct_full.nii.gz"
            t0 = time.time()
            dicom_to_nifti(case_input, nii_path, out_full=full_nii,
                           allow_nonaxial=bool(getattr(args, "allow_nonaxial", False)))
            # 未发生抽取时没有 full 副本，检测直接用 nii_path
            if not full_nii.exists():
                full_nii = None
            log.append(f"  DICOM->NIfTI 完成 ({time.time()-t0:.1f}s)")
        elif niftis:
            nii_path = niftis[0]
        else:
            raise ValueError(f"无法识别的输入(目录内无DICOM/NIfTI): {case_input}")
    elif is_nifti_file(case_input):
        nii_path = case_input
        nii_direct = True
    else:
        raise ValueError(f"无法识别的输入: {case_input}")

    if not nii_path.exists():
        raise FileNotFoundError(f"找不到图像: {nii_path}")

    # 直接喂 NIfTI 时没有 DICOM 头可查，用 affine 判一次方位（DICOM 那条路已在
    # dicom_to_nifti 里拦过，这里补上唯一的盲区）
    if nii_direct:
        log.append("  方位自检: " + assert_axial_nifti(
            nii_path, allow_nonaxial=bool(getattr(args, "allow_nonaxial", False))))

    # 肺结节检测在原始全分辨率 CT 上进行（降采样会丢小结节）；
    # 检出框是世界坐标(mm)，后续直接投影到降采样网格，天然对齐。
    det_nii = full_nii if full_nii is not None else nii_path

    # 2. TotalSegmentator lung_vessels
    # 肺叶只要 nii_path、与血管互不依赖，先把它丢到第二张卡上跑起来，
    # 两段 GPU 推理就能并行走（单卡或显式关闭时退化为原来的串行）。
    seg_dir = case_dir / "seg_totalseg"
    lobe_job = None
    if (getattr(args, "lobes", False) and args.device == "cuda"
            and not getattr(args, "no_gpu_split", False)):
        try:
            lobe_job = start_lobes_async(nii_path, case_dir / "seg_lobes",
                                         fast=getattr(args, "lobes_fast", False))
        except Exception as e:
            log.append(f"  !!! 肺叶并行启动失败（回退串行）: {e}")
            lobe_job = None
        if lobe_job:
            _vis = os.environ.get("CUDA_VISIBLE_DEVICES") or "全部"
            log.append(f"  肺叶分割已启动（子进程 GPU{lobe_job['gpu']}，"
                       f"本进程可见卡 {_vis}），与血管分割并行")
    masks, ts_elapsed = run_lung_vessels(nii_path, seg_dir, args.device, args.fast)
    log.append(f"  TotalSegmentator lung_vessels 完成 ({ts_elapsed:.1f}s)")
    log.append("    输出结构: " + ", ".join(masks.keys()))
    log.mark("② 血管分割（与肺叶并行）")

    # 释放 TotalSegmentator 占用的显存，避免下一步 MONAI 检测显存不足
    free_gpu_memory()

    # 3. 肺结节检测
    nodule_mask = None
    nodule_report = []
    n_removed_outside = 0
    if not args.no_nodules:
        devices = [args.device]
        if args.device == "cuda":
            devices.append("cpu")  # GPU 显存不足时降级到 CPU
        for dev in devices:
            try:
                detector = NoduleDetector(args.nodule_model, device=dev, score_thresh=args.nodule_score)
                t0 = time.time()
                # 检测输入用原始全分辨率(det_nii)；掩膜落在降采样网格(nii_path)
                boxes, scores, _ = detector.predict(det_nii)
                log.append(f"  MONAI 肺结节检测完成 ({time.time()-t0:.1f}s)，检出 {len(boxes)} 个"
                           + ("" if dev == args.device else f"，(设备: {dev})"))
                nifti = nib.load(str(nii_path))
                if len(boxes):
                    # 删除落在肺组织以外的检测结果（肠气、体壁、床板等误检）
                    if os.environ.get("NODULE_LUNG_FILTER", "1") != "0":
                        try:
                            lung_field = build_lung_field(nifti)
                            boxes, scores, removed = filter_nodules_outside_lung(
                                boxes, scores, nifti, lung_field)
                            n_removed_outside += removed
                            if removed:
                                log.append(f"  肺外检测过滤: 剔除 {removed} 个肺野外的检测结果"
                                           f"（保留 {len(boxes)} 个，容差 {os.environ.get('NODULE_LUNG_MARGIN_MM', '2')}mm）")
                        except MemoryError:
                            log.append("  肺外检测过滤: 内存不足，跳过过滤（保留全部检测）")
                        except Exception as fe:
                            log.append(f"  肺外检测过滤失败（保留全部检测）: {fe}")
                    if len(boxes):
                        nodule_mask = box_to_voxel_mask(boxes, nifti, nifti.shape)
                for i, (b, s) in enumerate(zip(boxes, scores)):
                    nodule_report.append(
                        {
                            "index": i + 1,
                            "center_mm_ras": [round(float(x), 2) for x in b[:3]],
                            "size_mm": [round(float(x), 2) for x in b[3:]],
                            "score": round(float(s), 4),
                        }
                    )
                break
            except Exception as e:
                msg = str(e)
                if dev == args.device and args.device == "cuda" and "out of memory" in msg.lower():
                    log.append(f"  !!! GPU 显存不足: {msg}\n      自动改用 CPU 重试（较慢）…")
                    free_gpu_memory()
                    continue
                log.append(f"  !!! 结节检测失败: {e}")
                break
        free_gpu_memory()

    # 3.2 磨玻璃结节(GGO)通道
    # 主检测器 monai_nodule 是 LUNA16 系 RetinaNet，对纯磨玻璃几乎无响应
    # （实测肺内最高分 0.135，阈值 0.3），漏诊的 GGO 全部靠这条通道补。
    ggo_report = None
    if not args.no_nodules and not getattr(args, "no_ggo", False):
        try:
            import lung3d_ggo

            t0 = time.time()
            ggo_report = lung3d_ggo.detect_ggo(
                nii_path,
                [p for k, p in masks.items()
                 if k in ("lung_arteries", "lung_veins", "lung_airways")],
                log=lambda s: log.append(s),
                faint=getattr(args, "ggo_faint", None),
            )
            log.append(f"  （磨玻璃通道耗时 {time.time() - t0:.1f}s）")
        except Exception as e:
            log.append(f"  !!! 磨玻璃通道失败（不影响其他结果）: {e}")
            ggo_report = None
        free_gpu_memory()
        log.mark("③ 结节检测 + 磨玻璃通道")

    # 3.5 肺叶分割（可选；启动阶段已丢到第二张卡并行跑，这里只是收结果）
    lobe_masks = {}
    if getattr(args, "lobes", False):
        try:
            t0 = time.time()
            if lobe_job is not None:
                got, waited = join_lobes_async(lobe_job, log=lambda s: log.append(s))
                lobe_job = None
                if got:
                    lobe_masks = got
                    log.append(
                        f"  TotalSegmentator 肺叶完成（并行，等待 {time.time()-t0:.1f}s），"
                        f"{len(lobe_masks)} 个肺叶")
            if not lobe_masks:
                # 单卡 / 子进程失败 / 未并行启动：按原逻辑串行补跑
                lobe_masks, _ = run_lung_lobes(
                    nii_path,
                    case_dir / "seg_lobes",
                    args.device,
                    fast=getattr(args, "lobes_fast", False),
                )
                log.append(
                    f"  TotalSegmentator 肺叶完成 ({time.time()-t0:.1f}s)，"
                    f"{len(lobe_masks)} 个肺叶"
                    + ("" if lobe_masks else "（模型可能只下载了一部分，详见日志）")
                )
        except Exception as e:
            log.append(f"  !!! 肺叶分割失败: {e}")
        free_gpu_memory()

    log.mark("④ 肺叶分割（含等待）")

    # 4. 合并标签体数据（结构标注同时写入 NIfTI 头扩展，文件自描述）
    nifti = nib.load(str(nii_path))
    shape = nifti.shape
    affine = nifti.affine

    # 4.0 病灶（结节）标签延后到 4.6 才写
    # 2026-11-16：不再把实性结节与磨玻璃球合并成一个标签 5。每个病灶单独占
    # 一个标签（40 起），后端对 combined 的每个标签都单独建网格、单独出一行
    # 结构，于是网页侧栏里就是「结节1 20.0mm」这样一条，与肺段、气管并列，
    # 各自有独立的显隐与透明度。
    # 标签值要等病灶合并之后才定，而合并要用到 combined 里的肺叶标签做归属，
    # 所以这里只铺解剖层，病灶标签在 4.6 之后统一写入并保存。
    combined = build_combined(masks, shape, affine, None, lobe_masks=lobe_masks)
    labels = {
        **{v: k for k, v in LUNG_VESSEL_CLASSES.items()
           if k not in EXCLUDED_OUTPUT_KEYS and k in masks},
        **{v: k for k, v in LOBE_CLASSES.items() if k in lobe_masks},
    }
    combined_path = case_dir / "combined.nii.gz"

    # 4.5 血管细径化（骨架重建）+ 小程序上传包
    art_src = masks.get("lung_arteries")
    vei_src = masks.get("lung_veins")
    art = np.asarray(nib.load(str(art_src)).dataobj) > 0.5 if art_src else None
    vei = np.asarray(nib.load(str(vei_src)).dataobj) > 0.5 if vei_src else None

    refined = None
    refine_info = None
    ref_dir = None
    art_r = vei_r = None
    airway_cl = None      # 气管中心线 payload：并行阶段顺手算好，上传包直接复用
    if getattr(args, "vessel_refine", False) and art is not None and vei is not None:
        try:
            import lung3d_vessels as lv

            sp = np.linalg.norm(affine[:3, :3], axis=0)
            t0 = time.time()
            # 肺掩膜只用来定「人体垂直中心线」（左右轴 + 每侧横向范围）：
            # 两肺之间的纵隔是无掩膜空档，据此判左右轴最稳。
            # 并行时只传它的三轴 any 投影（几 KB），不搬整卷 82MB 的 bool 体积。
            #
            # 2026-11-24 修：lobe_masks 的值是 NIfTI **路径**（run_lung_lobes 与
            # join_lobes_async 存的都是 Path），原来直接 np.asarray(Path, bool)
            # 拿到的是标量 True，_fr 整卷变 True -> _lr_axis_proj 找不到纵隔空档，
            # 恒返回 ax=0(z 轴)，左右判据实际按「上下半」在算，血管细径化的半径
            # 渐变方向是错的。现在逐叶读入、只在三轴 any 投影上累积（any 可分配），
            # 既不误用路径，也不额外累积 5 次全卷 OR。
            frame_proj = None
            if lobe_masks:
                _projs = None
                for _m in lobe_masks.values():
                    try:
                        _a = np.asarray(nib.load(str(_m)).dataobj) > 0.5
                    except Exception:
                        continue
                    if _a.shape != shape:
                        continue
                    _q = lv._frame_proj(_a)
                    del _a
                    if _projs is None:
                        _projs = [np.array(_q[0], dtype=bool),
                                  np.array(_q[1], dtype=bool),
                                  np.array(_q[2], dtype=bool)]
                    else:
                        for _i in range(3):
                            _projs[_i] |= _q[_i]
                if _projs is not None and (_projs[0].any() or _projs[1].any()
                                           or _projs[2].any()):
                    frame_proj = (_projs[0], _projs[1], _projs[2])
                _projs = None

            # 动脉、静脉、气管三路互不依赖，同时开跑。气管这一步原来是上传包
            # 阶段才算的 mask_centerlines，提前到这里一起做，payload 直接复用。
            import lung3d_parallel as lp

            _code_dir = str(Path(__file__).resolve().parent)
            _par_dir = tmp_root / "par"
            _par_dir.mkdir(parents=True, exist_ok=True)
            _kw = dict(
                delta=getattr(args, "vessel_delta", None),
                frac=getattr(args, "vessel_frac", None),
                rmax=getattr(args, "vessel_rmax", None),
                rmin=getattr(args, "vessel_rmin", None),
                origin=getattr(args, "vessel_origin", None))
            log.append("  血管骨架重建（细径化）+ 气管中心线：三路并行…")
            _pairs = []
            for _tag, _src in (("artery", art_src), ("vein", vei_src)):
                if not _src:
                    continue
                _pairs.append((lp.refine_mask_job, dict(
                    tag=_tag, code_dir=_code_dir, mask_path=str(_src),
                    spacing=sp, affine=affine, frame_proj=frame_proj,
                    out_npy=str(_par_dir / (_tag + ".npy")),
                    out_pkl=str(_par_dir / (_tag + ".pkl")), **_kw)))
            _aw_src = masks.get("lung_airways")
            if _aw_src:
                _pairs.append((lp.centerline_job, dict(
                    tag="airway", code_dir=_code_dir, mask_path=str(_aw_src),
                    spacing=sp, affine=affine)))
            _res = {r.get("tag"): r for r in lp.submit_all(_pairs, log=log.append)}
            _ra = _res.get("artery") or {}
            _rv = _res.get("vein") or {}
            if not (_ra.get("ok") and _rv.get("ok")):
                raise RuntimeError("细径化并行任务失败：动脉 %s；静脉 %s"
                                   % (_ra.get("error", "") or "ok",
                                      _rv.get("error", "") or "ok"))
            art_r = np.load(_ra["out_npy"])
            vei_r = np.load(_rv["out_npy"])
            import pickle as _pickle
            with open(_ra["out_pkl"], "rb") as _f:
                _pa = _pickle.load(_f)
            with open(_rv["out_pkl"], "rb") as _f:
                _pv = _pickle.load(_f)
            info_a = _pa["info"]
            info_v = _pv["info"]
            airway_cl = (_res.get("airway") or {}).get("payload")
            for _p in (_pa, _pv):
                for _line in _p.get("log") or []:
                    log.append(_line)
            log.append("    三路并行用时 %.1fs（动脉 %.1fs / 静脉 %.1fs / 气管 %.1fs）"
                       % (time.time() - t0, _pa.get("seconds", 0),
                          _pv.get("seconds", 0),
                          (_res.get("airway") or {}).get("seconds", 0)))
            vv = float(np.abs(np.linalg.det(affine)) / 1000.0)
            log.append(
                f"    动脉 {info_a['voxels_in']*vv:.1f} -> {info_a['voxels_out']*vv:.1f} cm3，"
                f"分支 {info_a['branches_total']} -> {info_a['branches_kept']}；"
                f"静脉 {info_v['voxels_in']*vv:.1f} -> {info_v['voxels_out']*vv:.1f} cm3，"
                f"分支 {info_v['branches_total']} -> {info_v['branches_kept']}"
            )
            # 掩膜修补只在真动了数据时才单独打一行，健康掩膜不刷日志
            for _nm, _inf in (("动脉", info_a), ("静脉", info_v)):
                _rp = _inf.get("mask_repair") or {}
                if _rp.get("enabled") and (_rp.get("bridge_voxels") or
                                           _rp.get("hole_voxels") or
                                           _rp.get("speck_voxels")):
                    # format_repair 只存在于部分版本的 lung3d_vessels（服务端有、
                    # 桌面/仓库这份没有），缺失时自己拼，别让一行日志把整段 refine 打断
                    _fmt = getattr(lv, "format_repair", None)
                    _txt = (_fmt(_rp) if callable(_fmt) else
                            " 掩膜修补：桥接 %d / 填洞 %d / 去斑 %d 体素"
                            % (_rp.get("bridge_voxels", 0),
                               _rp.get("hole_voxels", 0),
                               _rp.get("speck_voxels", 0)))
                    log.append("    %s%s" % (_nm, _txt))

            refined = build_combined(
                masks, shape, affine, None, lobe_masks=lobe_masks,
                override_masks={"lung_arteries": art_r, "lung_veins": vei_r},
            )
            # 放在 refined/ 子目录，不放病例根目录：后端 extract_from_case_dir
            # 会扫根目录下所有 *.nii.gz，把 refined 版当成独立结构再出一大团网格
            ref_dir = case_dir / "refined"
            ref_dir.mkdir(parents=True, exist_ok=True)
            # 保存延后到 4.6：病灶标签要在 4.6 之后才写入，两个版本必须一致
            refine_info = {"artery": info_a, "vein": info_v,
                           "output": "refined/combined.nii.gz"}

            # 上传前自检：模拟后端降采样后血管是否还被切断
            try:
                chk_a = lv.downsample_break_report(art_r)
                chk_v = lv.downsample_break_report(vei_r)
                refine_info["upload_check"] = {"factor": 2, "artery": chk_a,
                                               "vein": chk_v}
                for nm, chk in (("动脉", chk_a), ("静脉", chk_v)):
                    log.append(
                        f"    上传前自检: {nm} 连通块 {chk['components_before']} -> "
                        f"{chk['components_after']}"
                        + ("（有断裂风险）" if chk["broken"] else "（连续）"))
            except Exception as e:
                log.append(f"    (上传前自检跳过: {e})")
        except Exception as e:
            import traceback
            log.append(f"  !!! 血管细径化失败，保留原始血管: {e}")
            log.append(traceback.format_exc())
            refined = None
            art_r = vei_r = None

    log.mark("⑤ 细径化 + 掩膜修补（三路）")

    # 掩膜读取缓存：肺叶 5 卷 + 血管/气管 3 卷在后面被「肺段模型输入 /
    # 肺外假阳性判据 / 网格导出的肺叶体积」分别再读一次。每卷 133MB 的
    # nii.gz 解压 3~5 s，共用一份可省 30~40 s。
    _mask_cache = {}

    # 4.8 肺段（2026-10-26 起取代肺叶上网页）
    # 肺叶仍要算——它是肺段模型的 9 通道输入之一——但只有肺段进上传包。
    # 18 段在本地网格化后随包上传，服务端只负责拷贝，不做 marching cubes
    # （18 段在 1.5G 内存的容器里跑会顶到上限，且慢 3~4 倍）。
    seg_items = None
    seg_dir = None
    if getattr(args, "segments", False):
        try:
            import lung3d_segments as lseg

            ok, why = lseg.available()
            if not ok:
                log.append(f"  !!! 肺段跳过：{why}")
            elif not lobe_masks:
                log.append("  !!! 肺段跳过：需要肺叶作为模型输入通道，但肺叶未生成"
                           "（请同时带 --lobes）")
            else:
                t_seg = time.time()
                # 肺掩膜：优先用 total 任务同时输出的整肺（没有挖血管的空洞），
                # 回退到五叶并集——但肺叶掩膜把肺内血管挖掉了，必须闭运算补洞，
                # 否则 predict 里的肺外清零会把血管周围的段一起清掉。
                lung_m = None
                for nm in ("lung_left", "lung_right"):
                    p_lr = case_dir / "seg_lobes" / (nm + ".nii.gz")
                    if p_lr.exists():
                        a_lr = _load_bool_cached(_mask_cache, p_lr)
                        lung_m = a_lr if lung_m is None else (lung_m | a_lr)
                if lung_m is None:
                    from scipy import ndimage as ndi

                    acc = None
                    for name in LOBE_CLASSES:
                        p_lb = (lobe_masks or {}).get(name)
                        if not p_lb:
                            continue
                        a_lb = _load_bool_cached(_mask_cache, p_lb)
                        acc = a_lb if acc is None else (acc | a_lb)
                    if acc is not None:
                        lung_m = ndi.binary_closing(acc, iterations=3)
                if lung_m is None:
                    log.append("  !!! 肺段跳过：拿不到肺掩膜")
                else:
                    arrays = {"lung": lung_m}
                    for k_src, k_nii in (("airway", "lung_airways"),
                                         ("artery", "lung_arteries"),
                                         ("vein", "lung_veins")):
                        p_s = masks.get(k_nii)
                        arrays[k_src] = (_load_bool_cached(_mask_cache, p_s)
                                         if p_s else np.zeros(shape, bool))
                    arrays["lobe"] = lseg.make_lobe_label(
                        lobe_masks, shape, log=log.append,
                        lobe_arrays={k: _load_bool_cached(_mask_cache, v)
                                     for k, v in (lobe_masks or {}).items()})
                    seg_vol, seg_meta = lseg.predict(arrays, affine, log=log.append)
                    seg_meshes = lseg.mesh_segments(seg_vol, affine, log=log.append)
                    seg_dir = case_dir / "upload" / "segments"
                    seg_items = lseg.write_meshes(seg_meshes, seg_dir,
                                                  log=log.append)
                    # 体积以体素为准（网格减面会缩 3~5%），报告里不写网格体积
                    for it in seg_items:
                        it["volume_cm3"] = seg_meta["volumes_cm3"].get(it["key"])
                    log.append("  肺段 %d/%d 段，缺 %s，合计 %.1f cm³（%.1fs）" % (
                        len(seg_items), 18,
                        "、".join(seg_meta["missing"]) or "无",
                        seg_meta["total_cm3"], time.time() - t_seg))
                    report_segments = seg_meta
        except Exception as e:
            import traceback

            log.append(f"  !!! 肺段生成失败（不影响其他结构）: {e}")
            log.append(traceback.format_exc())
            seg_items = None
            seg_dir = None

    log.mark("⑥ 肺段（推理 + 锥形化 + 网格化）")

    # 4.6 病灶（结节）：合并两个通道 -> 每个病灶一个独立标签
    # 起因：2026-11-16 用户反馈某例 190 层面磨玻璃未检出，实际是 4.7mm 纯磨玻璃
    # 被 GGO_MESH_MIN_MM(6mm) 挡在三维之外，而页面上没有任何地方能让人知道它
    # 存在——「看不见就当没有」比画错更危险。改成逐病灶标签后，每个结节都是
    # 鼠标能点到、能单独调透明度的一条结构，不再有"隐形的病灶"。
    #
    # 关闭逐病灶：LESION_MESH=0（退回旧的「全部合并成一个肺结节标签」）
    lesion_report = None
    lesion_entries = []
    lesion_ok = False
    ggo_mask = None      # 只有回退分支才会生成（逐病灶模式下不再需要）
    ggo_used = []
    if not args.no_nodules and os.environ.get("LESION_MESH", "1") != "0":
        try:
            import lung3d_lesions as lles

            try:
                import lung3d_segments as _lseg_meta
                _seg_keys, _seg_cn = _lseg_meta.SEG_KEYS, _lseg_meta.SEG_CN
            except Exception:
                _seg_keys, _seg_cn = None, None

            _sp = np.linalg.norm(affine[:3, :3], axis=0)
            lesion_report = lles.build_lesion_report(
                (ggo_report or {}).get("candidates"),
                nodule_report,
                affine=affine,
                spacing_mm=_sp,
                shape=shape,
                seg_vol=seg_vol,
                seg_keys=_seg_keys,
                seg_cn=_seg_cn,
                combined=combined,
                lobe_names=LOBE_CN,
                dicom_dir=case_input,
                log=log.append,
            )
            # 肺外判据（B）+ 裁到肺野（A）的参考肺野：优先五叶并集（与网页上
            # 看到的肺表面一致），没跑肺叶就退回 HU 粗分割肺野（含血管的填孔版）。
            # 五叶掩膜把肺内血管挖空了，裁剪时会把球体挖出血管形状的缺口，
            # 所以这里把血管/气管并回去（用未细径化的原始掩膜，边界更宽松）。
            _use_reject = os.environ.get("LESION_REJECT", "1") != "0"
            _use_clip = os.environ.get("LESION_CLIP", "1") != "0"
            _rej_lung = None
            if _use_reject or _use_clip:
                if lobe_masks:
                    try:
                        _acc = None
                        for _p in lobe_masks.values():
                            _a = _load_bool_cached(_mask_cache, _p)
                            _acc = _a if _acc is None else (_acc | _a)
                        for _k in ("lung_arteries", "lung_veins", "lung_airways"):
                            _vp = masks.get(_k)
                            if _vp:
                                # 必须用 a | b 而不是 a |= b：_acc 可能是
                                # 缓存里的肺叶数组本身，就地 or 会把它改掉。
                                _acc = _acc | _load_bool_cached(_mask_cache, _vp)
                        _rej_lung = _acc
                        del _acc, _a
                    except Exception as _e:
                        log.append(f"  ! 肺外判据：肺叶并集构建失败，改用粗分割肺野: {_e}")
                        _rej_lung = None
                if _rej_lung is None:
                    try:
                        _rej_lung = build_lung_field(nifti)
                    except Exception as _e:
                        log.append(f"  ! 肺外判据：肺野构建失败，跳过（{_e}）")
                        _rej_lung = None
            _rej_hu = None
            if _use_reject and _rej_lung is not None:
                try:
                    _rej_hu = np.asanyarray(nifti.dataobj)
                    if _rej_hu.ndim == 4:
                        _rej_hu = _rej_hu[..., 0]
                except Exception as _e:
                    log.append(f"  ! 肺外判据：CT 读取失败，跳过（{_e}）")
                    _rej_hu = None

            # 进三维的最小结节直径（mm）。命令行 --lesion-min-mm / GUI 数值框
            # 可覆盖；不传则用模块默认（2026-12-04 起 4.0）。只影响是否画进
            # 三维与侧栏，lesions.json 仍记录全部条目（in_3d=False）。
            _lesion_min_mm = getattr(args, "lesion_min_mm", None)
            if _lesion_min_mm is None:
                _lesion_min_mm = lles.LESION_MIN_MM
            # 敏感模式补出来的淡磨玻璃（软通道）单独卡 6mm：检测框虚高、
            # 4~6mm 档几乎全是血管断面/胸膜旁伪影。常规通道仍按上面的值。
            _lesion_min_faint = getattr(args, "lesion_min_mm_faint", None)
            if _lesion_min_faint is None:
                _lesion_min_faint = lles.LESION_MIN_MM_FAINT
            lesion_entries, lesion_skipped = lles.build_lesion_masks(
                lesion_report, shape, affine, _sp, log=log.append,
                hu=_rej_hu, lung=_rej_lung, clip_lung=_use_clip,
                min_mm=_lesion_min_mm, min_mm_faint=_lesion_min_faint)
            del _rej_lung, _rej_hu
            lles.write_lesion_report(lesion_report, case_dir / "lesions.json")
            log.append("  病灶清单: %d 条 -> lesions.json（%s）" % (
                lesion_report["count"],
                "层面号取自 DICOM"
                if lesion_report["slice_numbering"]["kind"] == "dicom_instance"
                else "无 DICOM 头，只给数组索引"))
            # 逐病灶标签写进两个版本（写在下层都不会盖住已有标签：只填病灶的球体）
            for e in lesion_entries:
                lles.paint_lesion(combined, e)
                if refined is not None:
                    lles.paint_lesion(refined, e)
                labels[e["label"]] = e["key"]
                EXTRA_STRUCTURE_LABELS[e["key"]] = (e["name"], e["color"],
                                                    e["role"])
            lesion_ok = True
        except Exception as e:
            log.append(f"  !!! 病灶清单/逐病灶标签生成失败（回退为单一肺结节）: {e}")
            lesion_report = None
            lesion_entries = []
            lesion_ok = False

    # 兜底：病灶模块不可用（或显式关闭）时，退回 2026-11-16 之前的做法——
    # 实性结节 + >=6mm 磨玻璃球合写标签 5，网页上仍是一条「肺结节」。
    if not lesion_ok:
        ggo_mask, ggo_used = build_ggo_mask(
            shape, np.linalg.norm(affine[:3, :3], axis=0),
            (ggo_report or {}).get("candidates"), log=log)
        if nodule_mask is not None:
            combined[nodule_mask > 0] = NODULE_LABEL
            if refined is not None:
                refined[nodule_mask > 0] = NODULE_LABEL
        if ggo_mask.any():
            combined[ggo_mask] = GGO_LABEL
            if refined is not None:
                refined[ggo_mask] = GGO_LABEL
        if (nodule_mask is not None and (nodule_mask > 0).any()) or ggo_mask.any():
            labels[NODULE_LABEL] = "lung_nodules"

    log.mark("⑦ 病灶清单 + 逐病灶标签")

    # 4.7 落盘（两个版本都在病灶标签写完之后统一保存）
    save_combined_nifti(combined, affine, combined_path, labels)
    log.append("  已保存 combined.nii.gz（结构标注已内嵌 NIfTI 头扩展）")
    if refined is not None and ref_dir is not None:
        save_combined_nifti(refined, affine, ref_dir / "combined.nii.gz", labels)
        log.append("  已保存 refined/combined.nii.gz")
    log.mark("⑧ 合并标签落盘")

    if getattr(args, "upload_pack", False):
        try:
            packs = [("original", art, vei)]
            if refined is not None:
                packs.append(("refined", art_r, vei_r))
            write_upload_pack(case_dir, case_input.name, masks, shape, affine,
                              packs, nodule_mask, log, ggo_mask=ggo_mask,
                              lobe_masks=lobe_masks, refine_info=refine_info,
                              implicit=getattr(args, "implicit", True),
                              seg_items=seg_items, seg_dir=seg_dir,
                              lesion_masks=lesion_entries,
                              lesion_defs=[{"id": e["label"], "key": e["key"],
                                            "name": e["name"],
                                            "color": e["color"],
                                            "role": e["role"]}
                                           for e in lesion_entries],
                              airway_cl=airway_cl)
        except Exception as e:
            log.append(f"  !!! 上传包生成失败: {e}")
        log.mark("⑨ 上传包 + 隐式曲面 + 中心线")

    # 5. 三维模型导出 STL / OBJ
    mesh_dir = case_dir / "mesh"
    mesh_dir.mkdir(exist_ok=True)
    voxel_volume = float(np.abs(np.linalg.det(affine)))
    volumes = {}
    # 网格统一按 1mm 各向同性重采样(MESH_TARGET_SPACING_MM)，并按体积目标自适应
    # 追加细血管剪除与额外降采样，保证每个 STL 可在小程序 WebGL 顺畅加载。
    target_mb = float(os.environ.get("MESH_TARGET_MB", "1.0"))
    base_ds = 1.0
    # 细血管剪除阈值(mm)：远端细血管是三角面数量的主要来源
    prune_mm = float(os.environ.get("DISTAL_PRUNE_MM", "1.0"))

    # 肺叶体积用原始掩膜：combined 里被血管/气管挖掉的洞不该出现在肺叶表面
    lobe_volumes = {}
    for label, name in labels.items():
        if name not in LOBE_CLASSES:
            continue
        src = lobe_masks.get(name)
        if not src:
            continue
        # 用缓存里的 bool 卷：原来 get_fdata() 会把 133MB 的 float32 解成
        # float64（838MB/卷），只为数个体积。
        m = _load_bool_cached(_mask_cache, src)
        if m.shape != shape:
            continue
        lobe_volumes[name] = round(float(m.sum() * voxel_volume / 1000.0), 2)

    # 每个结构一个任务并行导出：子进程自己按 label 从 combined.nii.gz 里取掩膜，
    # 不必把整卷标签体 pickle 过去；体素数也由子进程数完带回，父进程这一轮
    # 不再对全卷做十几次 combined == label 比较。
    import lung3d_parallel as lp

    _code_dir = str(Path(__file__).resolve().parent)
    _jobs = []
    for label, name in labels.items():
        if name in LOBE_CLASSES and name not in lobe_volumes:
            continue
        _jobs.append(dict(
            name=name, label=int(label), code_dir=_code_dir,
            record_volume=True,
            combined_path=str(combined_path),
            mask_path=str(lobe_masks[name]) if name in LOBE_CLASSES else None,
            affine=affine, stl_path=str(mesh_dir / f"{name}.stl"),
            obj_path=str(mesh_dir / f"{name}.obj"),
            target_mb=target_mb, base_ds=base_ds, prune_mm=prune_mm))
    # 5.5 细径化后的血管网格（肺叶/气管两版相同，不重复导出；也不进 volumes）
    if refined is not None and ref_dir is not None:
        for label, name in ((1, "lung_arteries"), (2, "lung_veins")):
            _jobs.append(dict(
                name=f"{name}_refined", label=int(label), code_dir=_code_dir,
                record_volume=False, retry=False,
                combined_path=str(ref_dir / "combined.nii.gz"),
                mask_path=None, affine=affine, base_ds=2.0,
                stl_path=str(mesh_dir / f"{name}_refined.stl"),
                obj_path=str(mesh_dir / f"{name}_refined.obj")))
    log.append("  网格导出：%d 个结构并行…" % len(_jobs))
    for _r in lp.run_jobs(lp.mesh_job, _jobs, log=log.append):
        for _line in _r.get("log") or []:
            log.append(_line)
        _nm = _r.get("name")
        if _r.get("record_volume"):
            volumes[_nm] = (lobe_volumes[_nm] if _nm in lobe_volumes
                            else round(float(_r.get("n_vox") or 0) * voxel_volume / 1000.0, 3))
        if not _r.get("n_vox"):
            continue
        if _r.get("ok"):
            log.append("  mesh: %s.stl (%.2fMB)" % (_nm, _r.get("size_mb") or 0.0))
        else:
            log.append("  !!! mesh 导出失败: %s %s" % (_nm, _r.get("error", "")))

    log.mark("⑩ 网格导出（多结构并行）")

    # 6. 报告
    report = {
        "case": case_input.name,
        "input": str(case_input),
        "nifti": str(nii_path),
        "labels": labels,
        "volumes_cm3": volumes,
        "nodules": nodule_report,
        "nodules_removed_outside_lung": n_removed_outside,
        "ggo": ggo_report,
        "nodules_3d": {
            # 逐病灶标签：每个结节在网页侧栏里是独立一条结构
            "count": len(lesion_entries),
            "items": [{
                "label": e["label"],
                "key": e["key"],
                "name": e["name"],
                "diameter_mm": e["diameter_mm"],
                "type": e["type"],
                "lesion_id": e["id"],
                "faint": bool(e.get("faint_only")),
                # 连续磨玻璃影融合的成员数（>1 表示由多峰值合成一个结构/一个病灶）
                "merged_count": int(e.get("merged_count") or 0),
                # 边界清晰度判定：lesion=病灶 / inflammation=考虑炎症
                "nature": e.get("nature"),
                "nature_cn": e.get("nature_cn"),
            } for e in lesion_entries],
            "note": ("每个病灶一个独立标签（40 起），以等效球近似写入 combined；"
                     "纯磨玻璃无明确边界，直径按 50% 对比等值面重测，不作精确分割"
                     if lesion_entries else
                     "本次没有可绘制的结节（或已关闭逐病灶模式）"),
        },
        "ai_scope": "结节检测覆盖实性结节为主；纯磨玻璃由 ggo 通道补充，仍需人工复核",
        "voxel_spacing_mm": [round(float(x), 4) for x in np.linalg.norm(affine[:3, :3], axis=0)],
        # 逐病灶明细另存 lesions.json：带肺段/肺叶、DICOM 层面号、命中通道，
        # 供复核与追溯；网页不读它，网页只按逐病灶结构显示。
        "lesions": ({
            "count": lesion_report["count"],
            "file": "lesions.json",
            "slice_numbering": lesion_report["slice_numbering"]["kind"],
        } if lesion_report else None),
    }
    if report_segments:
        # 肺段：网页端最终展示的就是这 18 段，网页/小程序都读这一份
        report["segments"] = {
            "count": len(seg_items or []),
            "missing": report_segments.get("missing", []),
            "total_cm3": report_segments.get("total_cm3"),
            "volumes_cm3": report_segments.get("volumes_cm3"),
            "structures": [{k: it.get(k) for k in
                            ("key", "name", "role", "color", "mesh_file",
                             "volume_cm3", "faces")} for it in (seg_items or [])],
            "note": "肺段取代肺叶成为网页端的解剖分段；肺叶仅作模型输入不输出",
        }
    if refine_info:
        # centerlines 是大块 numpy 数组，只进 centerlines.bin，不能落到 report.json
        rep = {}
        for k, v in refine_info.items():
            if isinstance(v, dict):
                v = {kk: vv for kk, vv in v.items() if kk != "centerlines"}
            rep[k] = v
        report["vessel_refine"] = rep
    if lobe_volumes:
        left = sum(v for k, v in lobe_volumes.items() if "_left" in k)
        right = sum(v for k, v in lobe_volumes.items() if "_right" in k)
        report["lobes"] = {
            "volumes_cm3": lobe_volumes,
            "left_total_cm3": round(left, 2),
            "right_total_cm3": round(right, 2),
            "total_cm3": round(left + right, 2),
        }
    with open(case_dir / "report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    labels_path = write_labels_json(case_dir, labels)
    log.append(f"  已保存 {labels_path.name}（结构标注，供查看端读取）")

    # 阶段耗时汇总：并行化之后，"时间到底花在哪一步"要一眼能看出来。
    # 每行 = 该阶段相对上一个阶段边界的增量（阶段名是刚结束的那一步）。
    try:
        rows = log.stage_table()
        log.append("  阶段耗时（秒）：")
        for _lb, _sec in rows:
            log.append("    %-34s %7.1f" % (_lb, _sec))
    except Exception:
        pass

    if not log._echo:          # 实时回显模式下这些行已经打过了
        for line in log:
            print(line)
    print(f"[{case_input.name}] 完成 -> {case_dir}")
    return report


def main():
    parser = argparse.ArgumentParser(
        description="肺CT三维重建批处理: TotalSegmentator(肺动静脉/气管) + MONAI(肺结节) + STL/OBJ导出"
    )
    parser.add_argument("--input", required=True, help="DICOM目录 / NIfTI 文件 / 含多个病例的父目录")
    parser.add_argument("--output", default="lung3d_output", help="输出根目录")
    parser.add_argument("--device", default=DEVICE_DEFAULT, help="推理设备: cuda 或 cpu")
    parser.add_argument("--fast", action="store_true", help="TotalSegmentator 快速模式(省显存)")
    parser.add_argument("--no-nodules", action="store_true", help="跳过肺结节检测")
    parser.add_argument("--no-ggo", action="store_true",
                        help="跳过磨玻璃结节(GGO)通道（默认开启，每例约 40~60 秒）")
    parser.add_argument("--ggo-faint", dest="ggo_faint", action="store_true", default=True,
                        help="敏感模式（默认开启）：打开淡磨玻璃补充通道（等值 GGO_SOFT=1）。"
                             "能捞回大而淡、球形度不足的磨玻璃，但候选数会翻 2~3 倍，"
                             "需人工复核；--no-ggo-faint 可关")
    parser.add_argument("--no-ggo-faint", dest="ggo_faint", action="store_false",
                        help="关闭敏感模式（淡磨玻璃补充通道）")
    parser.add_argument("--lesion-min-mm", type=float, default=None,
                        help="进三维的最小病灶直径 mm（默认 4.0）。只影响是否画进"
                             "三维与侧栏，lesions.json 仍记录全部条目")
    parser.add_argument("--lesion-min-mm-faint", type=float, default=None,
                        help="敏感模式补出来的淡磨玻璃单独的最小直径 mm（默认 6.0）。"
                             "这类候选检测框虚高、4~6mm 档几乎全是伪影")
    parser.add_argument("--allow-nonaxial", action="store_true",
                        help="允许矢状位/冠状位重建序列进入重建（默认拒绝：本流程按轴位写死，"
                             "非轴位能跑完但几何不可信）")
    parser.add_argument("--lobes", action="store_true",
                        help="增加肺叶五叶分割（1.5mm 精细模型，每例约 5~10 分钟）。"
                             "肺叶本身不再上网页，但 --segments 需要它当模型输入")
    parser.add_argument("--lobes-fast", action="store_true",
                        help="肺叶改用 3mm 模型（快，约 2 分钟，边界精度略低）")
    parser.add_argument("--no-gpu-split", action="store_true",
                        help="肺叶分割不与血管分割并行（默认有两张可见显卡时并行，"
                             "肺叶落在第二张卡上）")
    parser.add_argument("--segments", action="store_true",
                        help="肺段 18 段分割（需同时带 --lobes）。本地网格化后随上传包"
                             "发送，网页端只显示动脉/静脉/气管/结节/肺段")
    parser.add_argument("--vessel-refine", action="store_true",
                        help="血管细径化：骨架重建出 refined/combined.nii.gz（每例约 1 分钟）")
    parser.add_argument("--vessel-delta", type=float, default=None,
                        help="细径化统一削薄量 mm（默认 0.30，调大更细）")
    parser.add_argument("--vessel-frac", type=float, default=None,
                        help="内侧 1/frac 范围全保留（默认 0.33）")
    parser.add_argument("--vessel-origin", default=None,
                        choices=("midline", "hilum"),
                        help="内外判据原点：midline=人体垂直中心线（默认，横向距离，"
                             "与上下无关）；hilum=各连通域主干根点（旧行为，肺尖会被"
                             "误判成外周而过度删减）")
    parser.add_argument("--vessel-rmax", type=float, default=None,
                        help="外周要求的最小半径 mm（默认 2.5）")
    parser.add_argument("--vessel-rmin", type=float, default=None,
                        help="分支平均半径低于此值整条省略 mm"
                             "（默认 1.5，即直径 3.0mm；取 0.75 更细，"
                             "但后端 2 倍降采样后会断）")
    parser.add_argument("--upload-pack", action="store_true",
                        help="生成小程序上传包 upload/（仅动脉/静脉/气管/结节）")
    parser.add_argument("--no-implicit", dest="implicit", action="store_false",
                        help="不生成隐式曲面网格（implicit.bin），退回中心线扫掠。"
                             "隐式曲面分叉处是天然圆角，但要多传约 1.2MB 几何体")
    parser.add_argument("--nodule-score", type=float, default=0.3, help="结节检测分数阈值(默认0.3)")
    parser.add_argument(
        "--nodule-model",
        default=str(Path(__file__).resolve().parent / "monai_nodule"),
        help="MONAI 肺结节模型目录",
    )
    args = parser.parse_args()

    root = Path(args.input).resolve()
    out_root = Path(args.output).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    if not root.exists():
        sys.exit(f"输入不存在: {root}")

    cases = find_dicom_cases(root)
    if not cases and (root.is_file() and root.name.lower().endswith((".nii", ".nii.gz"))):
        cases = [root]
    if not cases:
        sys.exit("未找到可处理的病例（DICOM目录或NIfTI）。")

    print(f"共 {len(cases)} 个病例，输出到 {out_root}")
    failed = []
    for i, case in enumerate(cases, 1):
        case_dir = out_root / f"case_{i:03d}_{case.name}"
        try:
            process_case(case, case_dir, args)
        except Exception as e:
            print(f"!!! 病例 {case} 处理失败: {e}")
            # 方位闸门这类「输入不合格」的错误，堆栈没有信息量，只会把关键提示淹掉
            if "拒绝重建" not in str(e):
                import traceback

                traceback.print_exc()
            failed.append(str(case))

    if failed:
        print("\n以下病例失败:")
        for f in failed:
            print("  " + f)
        sys.exit(1)
    print("\n全部完成。")


if __name__ == "__main__":
    main()