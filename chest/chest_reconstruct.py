# -*- coding: utf-8 -*-
"""胸廓三维重建（独立软件）。

针对胸部薄层 CT，用 TotalSegmentator 的 total 任务一次性分割，产出以下结构
（全部合并为少量标签，供网页/小程序查看器渲染）：

  标签 1  胸廓        —— 24 根肋骨 + 胸骨 + 肋软骨 + 锁骨 + 肩胛骨 + 胸椎，合并为单一结构
  标签 2  肺          —— 五个肺叶合并
  标签 3  肺动脉      —— 中心线渲染（role=vessel）
  标签 4  肺静脉      —— 中心线渲染（role=vessel）
  标签 5  主动脉      —— 中心线渲染（role=vessel）
  标签 6  上下腔静脉  —— 上腔静脉 + 下腔静脉合并（role=vessel）
  标签 7  食管

与肺结节软件（lung3d_git）完全独立：不做肺结节检测，不 import 它的任何模块。
产物与后端 lung3d_api.py 完全兼容：
  * upload/lung3d_upload.zip 内含 combined.nii.gz（标签体）+ labels.json；
  * 后端按 labels.json 的 key/name/color/role 拆分并网格化，无需改后端。
"""
import argparse
import json
import os
import shutil
import sys
import tempfile
import time
import zipfile
from pathlib import Path

# 必须先 import torch，再 import SimpleITK / nibabel，否则 c10.dll 报 WinError 1114
try:
    import torch  # noqa: F401
except Exception:
    pass

import numpy as np

# nnU-Net 预处理 worker 数：必须在 import nnunetv2 之前设置
os.environ.setdefault("nnUNet_def_n_proc", "2")
os.environ.setdefault("nnUNet_def_n_proc_export", "2")

# 结构定义：标签 -> (key, 中文名, RGB 0~1, role)
# role: vessel=中心线渲染(体积小、圆滑)；bone/lobe/其他=普通网格
STRUCTURES = {
    1: ("chest_wall_bones", "胸廓",       [0.96, 0.91, 0.80], "bone"),
    2: ("lung",             "肺",         [0.88, 0.60, 0.70], "lobe"),
    3: ("lung_arteries",    "肺动脉",     [0.20, 0.40, 1.00], "vessel"),
    4: ("lung_veins",       "肺静脉",     [0.85, 0.17, 0.17], "vessel"),
    5: ("aorta",            "主动脉",     [1.00, 0.35, 0.30], "vessel"),
    6: ("vena_cava",        "上下腔静脉", [0.30, 0.20, 0.85], "vessel"),
    7: ("esophagus",        "食管",       [0.90, 0.70, 0.25], ""),
}

# TotalSegmentator total 任务里，每个输出结构要合并哪些原始类
# 胸廓 = 全部骨骼；肺 = 五叶；上下腔静脉 = 上腔 + 下腔
BONE_NAMES = (
    ["sternum", "costal_cartilages", "clavicula_left", "clavicula_right",
     "scapula_left", "scapula_right"]
    + [f"rib_left_{i}" for i in range(1, 13)]
    + [f"rib_right_{i}" for i in range(1, 13)]
    + [f"vertebrae_T{i}" for i in range(1, 13)]
)
LUNG_NAMES = ["lung_upper_lobe_left", "lung_lower_lobe_left",
              "lung_upper_lobe_right", "lung_middle_lobe_right",
              "lung_lower_lobe_right"]
# 肺动静脉来自 lung_vessels 任务（total 任务只有近心端 pulmonary_vein，
# 且没有 lung_arteries），所以这两类单独跑一次 lung_vessels。
ARTERY_NAMES = ["lung_arteries"]
VEIN_NAMES = ["lung_veins"]
AORTA_NAMES = ["aorta"]
CAVA_NAMES = ["superior_vena_cava", "inferior_vena_cava"]
ESOPHAGUS_NAMES = ["esophagus"]

# 标签 -> 需要合并的原始类列表
MERGE_MAP = {
    1: BONE_NAMES,
    2: LUNG_NAMES,
    3: ARTERY_NAMES,
    4: VEIN_NAMES,
    5: AORTA_NAMES,
    6: CAVA_NAMES,
    7: ESOPHAGUS_NAMES,
}


def _is_dicom_file(p):
    """判断是否 DICOM 文件（magic 字节 DICM 或前 128 字节后跟 DICM）。"""
    try:
        with open(str(p), "rb") as f:
            f.seek(128)
            return f.read(4) == b"DICM"
    except OSError:
        return False


def find_cases(root):
    """返回病例列表：单个 DICOM 目录 / NIfTI 文件 / 含多病例的父目录。"""
    root = Path(root)
    if not root.is_dir():
        if root.is_file() and root.name.lower().endswith((".nii", ".nii.gz")):
            return [root]
        return []
    # 当前目录直接是病例？
    files = list(root.iterdir()) if root.is_dir() else []
    if any(f.is_file() and _is_dicom_file(f) for f in files) or any(
            f.is_file() and f.name.lower().endswith((".nii", ".nii.gz")) for f in files):
        return [root]
    cases = []
    for sub in sorted(root.iterdir()):
        if not sub.is_dir():
            continue
        try:
            sf = list(sub.iterdir())
        except OSError:
            continue
        if any(f.is_file() and _is_dicom_file(f) for f in sf) or any(
                f.is_file() and f.name.lower().endswith((".nii", ".nii.gz")) for f in sf):
            cases.append(sub)
    return cases


def dicom_to_nifti(dicom_dir, out_nii):
    """读取 DICOM 序列并写出 NIfTI（照搬肺结节软件已验证的稳健实现）。"""
    import SimpleITK as sitk

    files = sorted(p for p in Path(dicom_dir).iterdir()
                   if p.is_file() and _is_dicom_file(p))
    reader = sitk.ImageSeriesReader()
    reader.MetaDataDictionaryArrayUpdateOn()
    reader.LoadPrivateTagsOn()
    # 按「文件数最多的序列」选，避免定位像干扰
    if files:
        import pydicom
        groups = {}
        for p in files:
            try:
                ds = pydicom.dcmread(str(p), stop_before_pixels=True)
                groups.setdefault(getattr(ds, "SeriesInstanceUID", None), []).append(p)
            except Exception:
                continue
        best = None
        for uid, items in groups.items():
            if best is None or len(items) > len(best[1]):
                best = (uid, items)
        chosen = best[1] if best else files
        # 按 InstanceNumber 排序，保证层序正确
        def _key(p):
            try:
                ds = pydicom.dcmread(str(p), stop_before_pixels=True)
                return (float(getattr(ds, "InstanceNumber", 0) or 0))
            except Exception:
                return 0.0
        chosen = sorted(chosen, key=_key)
        reader.SetFileNames([str(p) for p in chosen])
        img = reader.Execute()
    else:
        img = sitk.ReadImage(str(dicom_dir))

    arr = sitk.GetArrayFromImage(img)  # (z, y, x)
    if arr.ndim != 3 or min(arr.shape) < 8 or not np.any(arr):
        raise ValueError(f"DICOM 序列读取异常：形状 {arr.shape}（层数过少或像素全 0）。")

    # 面内降采样，与肺结节软件一致，控制计算量
    sp = np.array(img.GetSpacing(), dtype=float)
    tgt_xy = float(os.environ.get("CT_TARGET_XY_SPACING_MM", "0.76"))
    tgt_z = float(os.environ.get("CT_TARGET_Z_SPACING_MM", "1.14"))
    strides = [max(1, int(np.floor(t / s + 1e-6))) for t, s in zip((tgt_xy, tgt_xy, tgt_z), sp)]
    if any(s > 1 for s in strides):
        ox, oy, oz = [s // 2 for s in strides]
        arr = arr[oz::strides[2], oy::strides[1], ox::strides[0]]
        img2 = sitk.GetImageFromArray(arr)
        img2.SetSpacing(tuple(float(v) for v in (sp * np.array(strides))))
        img2.SetOrigin(img.TransformIndexToPhysicalPoint((ox, oy, oz)))
        img2.SetDirection(img.GetDirection())
        img = img2
        del arr

    out_nii.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix="chest_"))
    tmp_file = tmp_dir / "ct.nii.gz"
    try:
        sitk.WriteImage(img, str(tmp_file))
        shutil.copyfile(tmp_file, out_nii)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return out_nii


def run_segmentation(nii_path, seg_dir, device):
    """TotalSegmentator 两个任务：

    - total：全器官（骨骼/肺叶/心脏大血管/食管等）
    - lung_vessels：肺动静脉（total 任务没有 lung_arteries，且肺静脉精度不足）

    两者都输出到同一个 seg_dir，各自的类名天然不冲突。
    """
    from totalsegmentator.python_api import totalsegmentator

    seg_dir = Path(seg_dir)
    seg_dir.mkdir(parents=True, exist_ok=True)
    dev = "gpu" if device == "cuda" else "cpu"
    kw = dict(nora_tag=True, quiet=True, nr_thr_resamp=1, nr_thr_saving=1)

    t0 = time.time()
    print("    [1/2] total 全器官分割 ...", flush=True)
    totalsegmentator(str(nii_path), str(seg_dir), task="total", device=dev, **kw)
    t_total = time.time() - t0
    print("          total 用时 %.0fs" % t_total, flush=True)

    t1 = time.time()
    print("    [2/2] lung_vessels 肺动静脉分割 ...", flush=True)
    totalsegmentator(str(nii_path), str(seg_dir), task="lung_vessels", device=dev, **kw)
    t_vessel = time.time() - t1
    print("          lung_vessels 用时 %.0fs" % t_vessel, flush=True)

    return t_total + t_vessel


def build_combined(seg_dir, shape, affine):
    """把各原始类掩膜合并成标签体 (z,y,x) uint8，标签值见 STRUCTURES。"""
    import nibabel as nib

    combined = np.zeros(shape, dtype=np.uint8)
    seg_dir = Path(seg_dir)
    found = {}
    for label, names in MERGE_MAP.items():
        merged = np.zeros(shape, dtype=bool)
        n_ok = 0
        for nm in names:
            p = seg_dir / f"{nm}.nii.gz"
            if not p.exists():
                continue
            m = np.asanyarray(nib.load(str(p)).dataobj) > 0
            if m.shape != shape:
                m = np.pad(m, [(0, max(0, shape[i] - m.shape[i])) for i in range(3)])
                m = m[:shape[0], :shape[1], :shape[2]]
            merged |= m
            n_ok += 1
        if merged.any():
            combined[merged] = label
            found[label] = int(merged.sum())
    return combined, found


def write_labels_json(path, present_labels):
    """写 labels.json（后端读取 key/name/color/role 的标注配置）。"""
    structures = []
    for label in sorted(present_labels):
        key, name, color, role = STRUCTURES[label]
        structures.append({
            "label": int(label),
            "key": key,
            "name": name,
            "color": [round(float(c), 4) for c in color],
            "role": role,
        })
    payload = {"schema": "lung3d.labels/1", "structures": structures}
    with open(str(path), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def save_combined_nifti(combined, affine, path, labels_path):
    """保存 combined.nii.gz，并把 labels.json 内容写进 NIfTI 头扩展（自描述）。"""
    import nibabel as nib

    img = nib.Nifti1Image(combined, affine)
    with open(str(labels_path), "r", encoding="utf-8") as f:
        payload = f.read().encode("utf-8")
    img.header.extensions.append(nib.nifti1.Nifti1Extension(4, payload))
    nib.save(img, str(path))


def write_upload_pack(case_dir, combined, affine, present_labels):
    """生成上传包 upload/lung3d_upload.zip（combined.nii.gz + labels.json）。"""
    import nibabel as nib

    up_dir = Path(case_dir) / "upload"
    up_dir.mkdir(parents=True, exist_ok=True)
    nii_path = up_dir / "combined.nii.gz"
    labels_path = up_dir / "labels.json"
    write_labels_json(labels_path, present_labels)
    save_combined_nifti(combined, affine, nii_path, labels_path)

    zip_path = Path(case_dir) / "upload" / "lung3d_upload.zip"
    with zipfile.ZipFile(str(zip_path), "w", zipfile.ZIP_DEFLATED) as zf:
        # 文件名必须是 combined.nii.gz，后端才对它走「按标签拆分」分支
        zf.write(str(nii_path), "combined.nii.gz")
        zf.write(str(labels_path), "labels.json")
    return zip_path


def process_case(case, case_dir, args):
    """处理单个病例：DICOM→NIfTI → total 分割 → 合并标签 → 上传包。"""
    import nibabel as nib

    print(f"\n[病例] {case}")
    case_dir = Path(case_dir)
    case_dir.mkdir(parents=True, exist_ok=True)

    # 1) 输入 -> nii.gz
    nii_path = case_dir / "ct.nii.gz"
    if case.is_dir():
        dicom_to_nifti(case, nii_path)
    else:
        shutil.copyfile(str(case), str(nii_path))
    print(f"  CT: {nii_path}")

    img = nib.load(str(nii_path))
    shape = img.shape
    affine = img.affine
    print(f"  形状 {shape}")

    # 2) TotalSegmentator total + lung_vessels
    seg_dir = case_dir / "seg_totalseg"
    t0 = time.time()
    print("  分割中（TotalSegmentator total + lung_vessels，约 6~7 分钟）…", flush=True)
    elapsed = run_segmentation(nii_path, seg_dir, args.device)
    print(f"  分割完成，总用时 {elapsed:.0f}s")

    # 3) 合并标签
    combined, found = build_combined(seg_dir, shape, affine)
    present = sorted(found.keys())
    if not present:
        raise RuntimeError("未产出任何目标结构掩膜")
    sp = np.linalg.norm(np.asarray(affine)[:3, :3], axis=0)
    vv = float(np.prod(sp) / 1000.0)
    print("  结构体积:")
    for label in present:
        key, name, _, _ = STRUCTURES[label]
        print(f"    {name:8s} (label {label})  {found[label] * vv:8.1f} cm3")

    # 4) 写 labels.json + combined.nii.gz（病例目录根，供本地查看）
    labels_path = case_dir / "labels.json"
    write_labels_json(labels_path, present)
    save_combined_nifti(combined, affine, case_dir / "combined.nii.gz", labels_path)

    # 5) 上传包
    if args.upload_pack:
        zp = write_upload_pack(case_dir, combined, affine, present)
        print(f"  上传包: {zp.name} ({zp.stat().st_size // 1024} KB)")
    return case_dir


def main():
    parser = argparse.ArgumentParser(description="胸廓三维重建（独立软件，不含肺结节检测）")
    parser.add_argument("--input", required=True, help="DICOM 目录 / NIfTI 文件 / 含多病例的父目录")
    parser.add_argument("--output", default=r"E:\lung3d_chest\output", help="输出根目录")
    parser.add_argument("--device", default="cuda", help="cuda 或 cpu")
    parser.add_argument("--upload-pack", action="store_true", help="生成上传包 upload/lung3d_upload.zip")
    parser.add_argument("--no-upload-pack", dest="upload_pack", action="store_false",
                        help="不生成上传包")
    parser.set_defaults(upload_pack=True)
    args = parser.parse_args()

    root = Path(args.input).resolve()
    if not root.exists():
        sys.exit(f"输入不存在: {root}")
    out_root = Path(args.output).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    cases = find_cases(root)
    if not cases:
        sys.exit("未找到可处理的病例（DICOM 目录或 NIfTI）。")
    print(f"共 {len(cases)} 个病例，输出到 {out_root}")

    failed = []
    for i, case in enumerate(cases, 1):
        # 文件输入时 case.name 可能是 "xxx.nii.gz"，去掉 .nii/.nii.gz 后缀做目录名
        cname = case.name
        if case.is_file():
            cname = case.name
            if cname.lower().endswith(".nii.gz"):
                cname = cname[:-7]
            elif cname.lower().endswith(".nii"):
                cname = cname[:-4]
        case_dir = out_root / f"case_{i:03d}_{cname}"
        try:
            process_case(case, case_dir, args)
        except Exception as e:
            import traceback
            print(f"!!! 病例 {case} 失败: {e}")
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
