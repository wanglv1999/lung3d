"""18 段标签 -> GLB 网格（带面数预算与体积护栏）。

与后端 mask_to_trimesh 的做法对齐：marching cubes -> 平滑 -> 二次误差减面 -> GLB。

用法:
    python mesh_segments.py --nii out_e2e/lungsegment_pred.nii.gz --out out_e2e/meshes --budget 3000
"""
import argparse, json, os

import numpy as np
import SimpleITK as sitk
import trimesh

from train_local import SEG_KEYS, SEG_CN

# 段配色：同侧相邻叶用相近色系，左右肺主色区分（红系=右，蓝系=左）
SEG_COLORS = {
    1: "#E6194B", 2: "#F58220", 3: "#FFD21E", 4: "#C48B00", 5: "#8C5A00",
    6: "#B8322F", 7: "#E06A3B", 8: "#F2A33C", 9: "#A8452B", 10: "#7A2E1E",
    11: "#1F6FB2", 12: "#2E9BD6", 13: "#54C4E0", 14: "#1B4F86",
    15: "#3F8F6B", 16: "#5BC08C", 17: "#2A6E52", 18: "#7FD1A8",
}


def mesh_one(mask, spacing, smooth=6, budget=0):
    from skimage import measure
    from scipy import ndimage as ndi

    m = mask.astype(np.float32)
    if smooth > 0:
        # 零交叉位置不受平滑影响，先做一遍高斯让面片更圆润
        m = ndi.gaussian_filter(m, sigma=(smooth * 0.15, smooth * 0.15, smooth * 0.15))
    v, f, _, _ = measure.marching_cubes(m, 0.5, spacing=spacing)
    mesh = trimesh.Trimesh(v, f, process=True)
    if budget and len(mesh.faces) > budget:
        try:
            import fast_simplification
            v2, f2 = fast_simplification.simplify(
                mesh.vertices.astype(np.float32), mesh.faces.astype(np.int32),
                target_reduction=1.0 - budget / len(mesh.faces))
            mesh = trimesh.Trimesh(v2, f2, process=True)
        except Exception as e:
            print(f"    减面失败: {e}")
    # 减面/行进立方体可能留下内向法线，GLB 里会表现为模型发黑或不渲染
    if mesh.volume < 0:
        mesh.invert()
    trimesh.repair.fix_normals(mesh)
    return mesh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nii", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--budget", type=int, default=3000, help="每段面数上限，0 不限制")
    ap.add_argument("--smooth", type=int, default=6)
    ap.add_argument("--min-vox", type=int, default=200, help="小于该体素数的段跳过")
    args = ap.parse_args()

    img = sitk.ReadImage(args.nii)
    vol = sitk.GetArrayFromImage(img).astype(np.uint8)
    sp = img.GetSpacing()
    os.makedirs(args.out, exist_ok=True)

    tot_f, tot_b, rep = 0, 0, {}
    for c in range(1, 19):
        m = (vol == c)
        n = int(m.sum())
        if n < args.min_vox:
            print(f"  seg{c:02d} 跳过（{n} 体素）")
            continue
        # 只取该段最大连通域，去掉零散碎片
        try:
            from scipy import ndimage as ndi
            lab, nl = ndi.label(m)
            if nl > 1:
                sizes = ndi.sum(m, lab, range(1, nl + 1))
                m = (lab == (int(np.argmax(sizes)) + 1))
        except Exception:
            pass
        mesh = mesh_one(m, sp, args.smooth, args.budget)
        p = os.path.join(args.out, f"seg{c:02d}.glb")
        mesh.export(p)
        sz = os.path.getsize(p)
        tot_f += len(mesh.faces)
        tot_b += sz
        rep[c] = {"seg_id": c, "key": SEG_KEYS[c], "cn": SEG_CN[c],
                  "file": f"seg{c:02d}.glb", "color": SEG_COLORS[c],
                  "voxels": n, "faces": len(mesh.faces), "kb": round(sz / 1024, 1),
                  "volume_cm3": round(n * float(np.prod(sp)) / 1000, 1)}
        print(f"  {SEG_KEYS[c]:6s} {SEG_CN[c]:10s} {len(mesh.faces):6d} 面 {sz/1024:7.1f} KB  "
              f"体积 {rep[c]['volume_cm3']:7.1f} cm3")

    print(f"\n合计 {tot_f} 面 / {tot_b/1048576:.2f} MB")
    with open(os.path.join(args.out, "mesh_report.json"), "w", encoding="utf-8") as f:
        json.dump({"total_faces": tot_f, "total_mb": round(tot_b / 1048576, 2),
                   "budget": args.budget, "per_segment": rep}, f, ensure_ascii=False, indent=2)
    # 小程序直接可用的结构清单（key / name / color / mesh）
    with open(os.path.join(args.out, "structures.json"), "w", encoding="utf-8") as f:
        json.dump([{"key": v["key"], "name": v["cn"], "color": v["color"],
                    "mesh": v["file"], "volume_cm3": v["volume_cm3"]}
                   for v in rep.values()], f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
