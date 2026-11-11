"""Lung3D 预处理缓存：nii.gz -> 128^3 数组 npz。

复刻官方 transforms 链的前半段（GetLungBbox -> CropLung -> GetLobe -> Resample），
把结果落盘，训练时直接读，避免每轮重复解码 512x512x315 的 nii。

用法:
    python prepare_cache.py --cases cases --out cache --workers 10
"""
import argparse, os, sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import SimpleITK as sitk

from grid_utils import endpoint_spacing

SUFFIX = ["airway", "artery", "vein", "lungsegment"]
LOBE_MAP = {(1, 3): 1, (4, 5): 2, (6, 10): 3, (11, 14): 4, (15, 18): 5}
IN_RES = (128, 128, 128)


def _bbox(vol):
    def first_last(sums):
        idx = np.nonzero(sums)[0]
        return [int(idx[0]), int(idx[-1])]
    return np.array([
        first_last(vol.sum(axis=(1, 2))),
        first_last(vol.sum(axis=(0, 2))),
        first_last(vol.sum(axis=(0, 1))),
    ])


def _resize(arr, shape, interp=sitk.sitkNearestNeighbor):
    img = sitk.GetImageFromArray(arr.astype(np.float32))
    # 端点对齐：采样点是 (old-1)/(new-1) 间距，不是 old/new。
    # 旧公式在放大时末端多出一圈全背景体素（F07）。
    spacing = endpoint_spacing(arr.shape, shape)
    rs = sitk.ResampleImageFilter()
    rs.SetInterpolator(interp)
    rs.SetOutputSpacing(tuple(reversed(spacing)))
    rs.SetSize(tuple(reversed(shape)))
    rs.SetOutputOrigin(img.GetOrigin())
    rs.SetOutputDirection(img.GetDirection())
    out = sitk.GetArrayFromImage(rs.Execute(img))
    return out


def process_one(pid, cases_dir, out_dir):
    dst = os.path.join(out_dir, pid + ".npz")
    if os.path.exists(dst):
        return pid, "skip", 0
    src = os.path.join(cases_dir, pid)
    arrs = {}
    for s in SUFFIX:
        arrs[s] = sitk.GetArrayFromImage(sitk.ReadImage(os.path.join(src, s + ".nii.gz")))
    seg = arrs["lungsegment"]
    bb = _bbox(seg)
    sl = (slice(bb[0, 0], bb[0, 1] + 1),
          slice(bb[1, 0], bb[1, 1] + 1),
          slice(bb[2, 0], bb[2, 1] + 1))
    lobe = np.zeros_like(seg)
    for (a, b), li in LOBE_MAP.items():
        lobe[(seg >= a) & (seg <= b)] = li

    packed = {}
    for s in SUFFIX:
        packed[s] = _resize(arrs[s][sl], IN_RES).astype(np.uint8)
    packed["lobe"] = _resize(lobe[sl], IN_RES).astype(np.uint8)
    np.savez_compressed(dst, **packed)
    return pid, "ok", os.path.getsize(dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="E:/lung3d_train/cases")
    ap.add_argument("--out", default="E:/lung3d_train/cache")
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    pids = sorted(d for d in os.listdir(args.cases)
                  if os.path.isdir(os.path.join(args.cases, d)))
    print(f"共 {len(pids)} 例待处理，workers={args.workers}")
    done = skip = fail = 0
    t0 = __import__("time").time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(process_one, p, args.cases, args.out): p for p in pids}
        for i, f in enumerate(as_completed(futs), 1):
            pid = futs[f]
            try:
                _, st, sz = f.result()
                if st == "ok":
                    done += 1
                else:
                    skip += 1
            except Exception as e:
                fail += 1
                print(f"[FAIL] {pid}: {type(e).__name__}: {e}")
            if i % 50 == 0 or i == len(pids):
                el = __import__("time").time() - t0
                print(f"  {i}/{len(pids)}  成功{done} 跳过{skip} 失败{fail}  "
                      f"{el:.0f}s  预计剩余 {el/i*(len(pids)-i):.0f}s")
    print(f"完成: 新增{done} 跳过{skip} 失败{fail}")


if __name__ == "__main__":
    main()
