#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Lung3D 附加功能：肺叶（5 叶）分割 + 三维网格导出。

原理：TotalSegmentator 的 total 任务里已包含 5 个肺叶类别（10~14），
本脚本按 roi_subset 只取这 5 类，合并成单张标签图，再导出 STL/OBJ。

用法（在 Lung3D 安装目录下）：
  .venv\\Scripts\\python.exe lung3d_lobes.py --case "C:\\path\\case_001_SCT260"
  .venv\\Scripts\\python.exe lung3d_lobes.py --case ... --ct 其他.nii.gz --fastest
"""

import torch  # noqa: F401  必须最先导入：nibabel / SimpleITK 先加载会让 c10.dll 初始化失败
import argparse
import json
import time
from pathlib import Path

import numpy as np

# 名称, 标签值, 中文名
LOBES = [
    ("lung_upper_lobe_left",   1, "左肺上叶"),
    ("lung_lower_lobe_left",   2, "左肺下叶"),
    ("lung_upper_lobe_right",  3, "右肺上叶"),
    ("lung_middle_lobe_right", 4, "右肺中叶"),
    ("lung_lower_lobe_right",  5, "右肺下叶"),
]


def segment_lobes(ct_path: Path, raw_dir: Path, device: str, fast: bool, fastest: bool,
                  roi_subset: bool = False) -> float:
    from totalsegmentator.python_api import totalsegmentator

    raw_dir.mkdir(parents=True, exist_ok=True)
    # 注意：roi_subset 会先跑一遍 6mm 粗分割来算裁剪范围（需额外下载 Dataset298 权重）。
    # 胸部 CT 本身范围就小，直接跑整卷 3mm 模型更快，且可复用已缓存的 Dataset297。
    kwargs = {}
    if roi_subset:
        kwargs["roi_subset"] = [n for n, _, _ in LOBES]

    t0 = time.time()
    totalsegmentator(
        str(ct_path),
        str(raw_dir),
        task="total",
        device="gpu" if device == "cuda" else "cpu",
        fast=fast,
        fastest=fastest,
        nora_tag=True,
        quiet=True,
        **kwargs,
    )
    return time.time() - t0


def main():
    ap = argparse.ArgumentParser(description="肺叶 5 叶分割与网格导出")
    ap.add_argument("--case", required=True, help="病例输出目录（内含 ct.nii.gz）")
    ap.add_argument("--ct", default=None, help="指定 NIfTI，默认用 <case>/ct.nii.gz")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--fast", dest="fast", action="store_true", default=True, help="3mm 模型（默认，快）")
    ap.add_argument("--fastest", dest="fastest", action="store_true", default=False, help="6mm 模型（更快更粗）")
    ap.add_argument("--highres", dest="fast", action="store_false", help="1.5mm 模型（需额外下载权重，慢但精细）")
    ap.add_argument("--no-mesh", action="store_true", help="只出标签图，不生成网格")
    ap.add_argument("--no-smooth", action="store_true", help="网格不做平滑")
    ap.add_argument("--roi-subset", action="store_true",
                    help="只算肺叶（需额外的 6mm 裁剪模型 Dataset298，会先跑一遍粗分割）")
    args = ap.parse_args()

    case_dir = Path(args.case)
    ct_path = Path(args.ct) if args.ct else case_dir / "ct.nii.gz"
    if not ct_path.exists():
        raise FileNotFoundError(f"找不到图像: {ct_path}")

    print(f"输入: {ct_path}")
    print(f"模型: {'6mm' if args.fastest else ('3mm' if args.fast else '1.5mm')}  设备: {args.device}")

    # 1) 分割
    raw_dir = case_dir / "seg_lobes_raw"
    elapsed = segment_lobes(ct_path, raw_dir, args.device, args.fast, args.fastest,
                            roi_subset=args.roi_subset)
    print(f"TotalSegmentator total(肺叶) 完成 ({elapsed:.1f}s)")

    # 2) 合并成单张标签图
    import nibabel as nib

    ref = nib.load(str(ct_path))
    affine = ref.affine
    voxel_vol_cm3 = abs(float(np.linalg.det(affine[:3, :3]))) / 1000.0

    label_arr = np.zeros(ref.shape, dtype=np.uint8)
    volumes, missing, mesh_files = {}, [], []

    seg_out_dir = case_dir / "seg_lobes"
    seg_out_dir.mkdir(parents=True, exist_ok=True)
    mesh_dir = case_dir / "mesh_lobes"

    export_mesh = None
    if not args.no_mesh:
        from lung3d_reconstruct import export_mesh  # 复用主程序的网格导出

    for name, idx, cn in LOBES:
        mask_path = raw_dir / f"{name}.nii.gz"
        if not mask_path.exists():
            missing.append(name)
            continue
        mask = nib.load(str(mask_path)).get_fdata() > 0.5
        if mask.shape != ref.shape:
            print(f"  [警告] {name} 尺寸不一致，跳过")
            missing.append(name)
            continue
        label_arr[mask] = idx
        volumes[name] = round(float(mask.sum()) * voxel_vol_cm3, 2)
        print(f"  {cn:6s} {volumes[name]:8.2f} cm3")

        if export_mesh is not None and mask.any():
            mesh_dir.mkdir(parents=True, exist_ok=True)
            stl = mesh_dir / f"lobe_{name}.stl"
            obj = mesh_dir / f"lobe_{name}.obj"
            try:
                # export_mesh 返回 (ok, ntri, size_mb) 三元组，是非空 tuple 就恒为真；
                # 原来写成 if export_mesh(...) 等于「无论成功失败都当成导出成功」，
                # 失败时会把不存在的 stl 记进 mesh_files。
                ok, _ntri, _mb = export_mesh(
                    mask, affine, str(stl), str(obj),
                    label_name=cn, smooth=0 if args.no_smooth else 8)
                if ok:
                    mesh_files.append(str(stl))
                    print(f"    mesh: {stl.name}")
                else:
                    print(f"    [警告] 网格导出返回失败 {name}")
            except Exception as e:
                print(f"    [警告] 网格导出失败 {name}: {e}")

    lobes_nii = seg_out_dir / "lung_lobes.nii.gz"
    nib.save(nib.Nifti1Image(label_arr, affine), str(lobes_nii))
    print(f"标签图: {lobes_nii}")

    # 3) 报告
    left = sum(v for k, v in volumes.items() if k.startswith("lung_") and "_left" in k)
    right = sum(v for k, v in volumes.items() if "_right" in k)
    report = {
        "image": str(ct_path),
        "label_map": {str(i): n for n, i, _ in LOBES},
        "volumes_cm3": volumes,
        "left_total_cm3": round(left, 2),
        "right_total_cm3": round(right, 2),
        "total_cm3": round(left + right, 2),
        "model": "6mm" if args.fastest else ("3mm" if args.fast else "1.5mm"),
        "elapsed_s": round(elapsed, 1),
        "meshes": mesh_files,
        "missing": missing,
    }
    report_path = case_dir / "lobes_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"报告: {report_path}")
    print("完成。")


if __name__ == "__main__":
    main()
