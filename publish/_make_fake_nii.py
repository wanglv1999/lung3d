# -*- coding: utf-8 -*-
"""生成一例纯合成的分割体积，用于验证云端链路与二维码，不含任何患者数据。

标签按 lung3d_vessels.UPLOAD_LABEL_IDS = (1, 2, 3, 5)：
    1=右肺  2=左肺  3=肺动脉  5=肺静脉
"""
import sys
from pathlib import Path

import numpy as np
import nibabel as nib

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else r"E:\lung3d_publish\fake_qr\case_001")


def main():
    n = 64
    data = np.zeros((n, n, n), dtype=np.uint8)
    z, y, x = np.ogrid[:n, :n, :n]

    def ball(cx, cy, cz, r, val):
        data[((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2) < r * r] = val

    def tube(x0, y0, z0, x1, y1, z1, r, val):
        # 用参数采样画一条粗管，避免容器类结构退化成球
        for t in np.linspace(0, 1, 40):
            cx = x0 + (x1 - x0) * t
            cy = y0 + (y1 - y0) * t
            cz = z0 + (z1 - z0) * t
            data[((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2) < r * r] = val

    # 双肺：两个椭球
    lung = (((x - 20) / 11.0) ** 2 + ((y - 32) / 15.0) ** 2 + ((z - 32) / 18.0) ** 2) < 1
    data[lung] = 1
    lung = (((x - 44) / 11.0) ** 2 + ((y - 32) / 15.0) ** 2 + ((z - 32) / 18.0) ** 2) < 1
    data[lung] = 2

    # 肺内血管：主干 + 分支，只为让网格有区分度
    tube(32, 32, 8, 32, 32, 56, 2.4, 3)
    tube(32, 32, 24, 20, 32, 32, 1.6, 3)
    tube(32, 32, 24, 44, 32, 32, 1.6, 3)
    tube(32, 32, 30, 32, 20, 40, 1.4, 5)
    tube(32, 32, 30, 32, 44, 40, 1.4, 5)
    ball(20, 32, 34, 2.0, 3)   # 小结节样的凸起
    ball(44, 32, 30, 2.0, 5)

    OUT.mkdir(parents=True, exist_ok=True)
    affine = np.diag([1.0, 1.0, 1.0, 1.0])
    img = nib.Nifti1Image(data, affine)
    img.set_qform(affine, code=1)
    img.set_sform(affine, code=1)
    p = OUT / "combined.nii.gz"
    nib.save(img, str(p))

    vals, counts = np.unique(data, return_counts=True)
    print("已生成:", p)
    print("体积:", p.stat().st_size, "字节")
    print("标签分布:", {int(v): int(c) for v, c in zip(vals, counts) if v})


if __name__ == "__main__":
    main()
