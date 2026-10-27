"""只重做肺段网格并重打上传包，不重跑分割（分割标签体用缓存）。

用于「只调网格参数」的场合：肺段分割 22 分钟里网格化只占 40 秒，
其余是 TotalSegmentator + 血管 + 隐式曲面，调参数时没必要重跑。

用法:
    python regen_segments.py --case E:\\lung3d_publish\\out_smooth\\case_001_ct.nii.gz
"""
import argparse
import json
import os
import shutil
import sys
import zipfile

import numpy as np

import torch  # noqa: F401  必须早于 nibabel
import nibabel as nib

sys.path.insert(0, r"C:\Users\USERNAME\AppData\Local\Programs\Lung3D")
import lung3d_segments as lseg  # noqa: E402

VOL = r"E:\lung3D\03_模型\评估\segvol_14090000.nii.gz"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True, help="含 upload/ 的病例目录")
    ap.add_argument("--vol", default=VOL)
    ap.add_argument("--budget", type=int, default=None)
    ap.add_argument("--offset", type=float, default=None)
    ap.add_argument("--ds", type=int, default=None)
    a = ap.parse_args()

    im = nib.load(a.vol)
    vol = np.asarray(im.dataobj).astype(np.uint8)
    aff = im.affine
    vox = float(abs(np.linalg.det(np.asarray(aff)[:3, :3]))) / 1000.0

    kw = {}
    if a.budget:
        kw["budget"] = a.budget
    if a.offset is not None:
        kw["offset"] = a.offset
    if a.ds:
        kw["ds_factor"] = a.ds
    meshes = lseg.mesh_segments(vol, aff, log=print, **kw)
    print("已网格化 %d 段" % len(meshes))

    up = os.path.join(a.case, "upload")
    meshdir = os.path.join(up, "segments")
    items = lseg.write_meshes(meshes, meshdir, log=print)

    # 体素体积（报告与清单都用它，网格体积只作参考）
    vox_vol = {c: round(int((vol == c).sum()) * vox, 2) for c in range(1, 19)}
    for it in items:
        it["volume_cm3"] = vox_vol.get(it["seg_id"], 0.0)
    structs = sorted(items, key=lambda x: x["seg_id"])

    sj = os.path.join(up, "refined", "segments.json")
    with open(sj, "w", encoding="utf-8") as f:
        json.dump({"structures": structs}, f, ensure_ascii=False, indent=2)
    print("已写", sj)

    # 重打 zip：只替换 meshes/seg*.glb 与 segments.json，其余原样搬运
    zp = os.path.join(up, "lung3d_upload_refined.zip")
    tmp = zp + ".new"
    keep_glb = {it["mesh_file"] for it in structs}
    with zipfile.ZipFile(zp) as zin, zipfile.ZipFile(tmp, "w") as zout:
        for info in zin.infolist():
            n = info.filename
            if n.startswith("meshes/seg") and n.endswith(".glb"):
                continue
            if n == "segments.json":
                continue
            zout.writestr(info, zin.read(n))
        zout.writestr(zipfile.ZipInfo("segments.json"),
                      json.dumps({"structures": structs}, ensure_ascii=False,
                                 indent=2), compress_type=zipfile.ZIP_DEFLATED)
        for it in structs:
            p = os.path.join(meshdir, it["mesh_file"])
            zout.write(p, "meshes/" + it["mesh_file"],
                       compress_type=zipfile.ZIP_STORED)
    os.replace(tmp, zp)
    total_kb = sum(i["kb"] for i in items)
    print("已重打 zip：%s（%.2f MB）" % (zp, os.path.getsize(zp) / 1048576.0))
    print("18 段合计 %d 面 / %.2f MB" % (sum(i["faces"] for i in items),
                                        total_kb / 1024.0))
    print("段间体积比（网格/体素）：" + " ".join(
        "%s=%.3f" % (i["key"], i["volume_cm3_mesh"] / max(i["volume_cm3"], 1e-6))
        for i in items[:6]) + " ...")


if __name__ == "__main__":
    main()
