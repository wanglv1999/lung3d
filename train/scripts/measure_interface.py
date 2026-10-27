"""量化段间界面的"嵌套/粗糙"程度：对每对相邻段拟合平面，算沿法向的残差。

残差 RMS 越小，界面越接近平面（越像"从肺门张开的锥面"）；
嵌套、指状交错会让残差显著变大。

用法:
    python measure_interface.py <volA.nii.gz> [volB.nii.gz]
"""
import os
import sys

import numpy as np

import torch  # noqa: F401
import nibabel as nib
from scipy import ndimage as ndi

sys.path.insert(0, r"C:\Users\USERNAME\AppData\Local\Programs\Lung3D")
import lung3d_segments as lseg  # noqa: E402

LOBE_SEGS = ((1, (1, 2, 3)), (2, (4, 5)), (3, (6, 7, 8, 9, 10)),
             (4, (11, 12, 13, 14)), (5, (15, 16, 17, 18)))


def pairs_of(vol):
    out = []
    for lid, segs in LOBE_SEGS:
        cur = [c for c in segs if (vol == c).any()]
        for i in range(len(cur)):
            for j in range(i + 1, len(cur)):
                out.append((cur[i], cur[j]))
    return out


def iface_rms(vol, a, b, sp, thick=1):
    A = vol == a
    B = vol == b
    st = ndi.generate_binary_structure(3, 1)
    Ad = ndi.binary_dilation(A, st, iterations=thick)
    Bd = ndi.binary_dilation(B, st, iterations=thick)
    if not (Ad & B).any():
        return None
    band = (Ad & B) | (Bd & A)
    n = int(band.sum())
    if n < 100:
        return None
    pos = np.argwhere(band).astype(np.float64) * sp
    C = pos.mean(0)
    Q = pos - C
    cov = (Q.T @ Q) / n
    w, v = np.linalg.eigh(cov)
    s = Q @ v[:, int(np.argmin(w))]
    return dict(n=n, rms=float(np.sqrt((s ** 2).mean())),
                p90=float(np.percentile(np.abs(s), 90)),
                area_mm2=float(n * np.prod(sp)),
                span_mm=float(np.sqrt(w.max() * 12)))


def main():
    paths = sys.argv[1:]
    if len(paths) < 1:
        print("用法: python measure_interface.py <volA> [volB]")
        return
    im = nib.load(paths[0])
    sp = np.sqrt((np.asarray(im.affine)[:3, :3] ** 2).sum(0))
    vols = []
    for p in paths:
        v = np.asarray(nib.load(p).dataobj).astype(np.uint8)
        vols.append(v)
    pl = pairs_of(vols[0])

    hdr = "%-14s" % "界面"
    for p in paths:
        hdr += " %8s %8s %7s" % ("点数", "RMS", "P90")
    print(hdr)
    tot = [[] for _ in paths]
    for a, b in pl:
        line = "%-14s" % (lseg.SEG_KEYS[a] + "-" + lseg.SEG_KEYS[b])
        for k, v in enumerate(vols):
            r = iface_rms(v, a, b, sp)
            if not r:
                line += " %8s %8s %7s" % ("-", "-", "-")
            else:
                line += " %8d %8.2f %7.2f" % (r["n"], r["rms"], r["p90"])
                tot[k].append(r["rms"])
        if len(vols) == 2:
            r0 = iface_rms(vols[0], a, b, sp)
            r1 = iface_rms(vols[1], a, b, sp)
            if r0 and r1:
                line += "  %+6.1f%%" % (100.0 * (r1["rms"] / r0["rms"] - 1))
        print(line)
    print()
    for k, p in enumerate(paths):
        if tot[k]:
            print("%-40s 平均 RMS %.2f mm" % (os.path.basename(p),
                                              float(np.mean(tot[k]))))


if __name__ == "__main__":
    main()
