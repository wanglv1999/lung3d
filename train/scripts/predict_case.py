"""新病例推理：4 个解剖掩膜 + 肺掩膜 -> 18 段标签。

官方 prediction_lbav.py 依赖 lungsegment.nii.gz 算 bbox 并反推肺叶，新病例没有这个文件。
这里改为：肺掩膜算 bbox，lobe.nii.gz 直接作为输入（GetLobe 只在 data 缺 "lobe" 时才推导）。

用法:
    python predict_case.py --case E:/case_xxx --pkg E:/lung3d_train/model/lbav_xxx
    python predict_case.py --case ... --pkg ... --export-mesh   # 额外导出每段 STL
"""
import argparse, json, os, sys

import numpy as np
import SimpleITK as sitk
import torch
import torch.nn.functional as F

ROOT = "E:/lung3d_train"
sys.path.insert(0, os.path.join(ROOT, "code"))
from importlib import import_module
from train_local import build_model, SEG_NAMES, SEG_KEYS, SEG_CN

IN_RES = (128, 128, 128)


def read_mask(path):
    img = sitk.ReadImage(path)
    return sitk.GetArrayFromImage(img), img


def bbox_of(vol):
    def fl(s):
        idx = np.nonzero(s)[0]
        if len(idx) == 0:
            raise ValueError("掩膜为空，无法确定肺部范围")
        return int(idx[0]), int(idx[-1])
    return np.array([fl(vol.sum(axis=(1, 2))), fl(vol.sum(axis=(0, 2))), fl(vol.sum(axis=(0, 1)))])


def resize(arr, shape, interp=sitk.sitkNearestNeighbor):
    shape = tuple(int(x) for x in shape)
    img = sitk.GetImageFromArray(arr.astype(np.float32))
    sp = tuple(arr.shape[i] / shape[i] for i in range(3))
    r = sitk.ResampleImageFilter()
    r.SetInterpolator(interp)
    r.SetOutputSpacing(tuple(reversed(sp)))
    r.SetSize(tuple(reversed(shape)))
    r.SetOutputOrigin(img.GetOrigin())
    r.SetOutputDirection(img.GetDirection())
    return sitk.GetArrayFromImage(r.Execute(img))


def build_inputs(case_dir):
    lung, ref = read_mask(os.path.join(case_dir, "lung.nii.gz"))
    masks = {}
    for k in ("airway", "artery", "vein", "lobe"):
        a, _ = read_mask(os.path.join(case_dir, k + ".nii.gz"))
        masks[k] = a
    bb = bbox_of(lung)
    sl = (slice(bb[0, 0], bb[0, 1] + 1), slice(bb[1, 0], bb[1, 1] + 1), slice(bb[2, 0], bb[2, 1] + 1))
    parts = [torch.from_numpy(resize(masks[k][sl], IN_RES).astype(np.float32)).unsqueeze(0)
             for k in ("airway", "artery", "vein")]
    lobe = torch.from_numpy(resize(masks["lobe"][sl], IN_RES).astype(np.int64))
    if int(lobe.max()) > 5:
        raise ValueError(f"lobe 标签应在 0-5，实际最大 {int(lobe.max())}")
    onehot = torch.eye(6)[lobe.clamp(0, 5)].permute(3, 0, 1, 2)
    return torch.cat(parts + [onehot], 0)[None], bb, lung.shape, ref


def full_infer(model, inputs, n=128, win=0, stride=64):
    """在 n^3 体素网格上推理，返回 [n,n,n] 的类别图。

    win<=0 时整卷一次前向（24GB 卡实测可行，无块间接缝，速度快 27 倍）；
    win>0 时按 win^3 滑窗并用 softmax 概率加权融合，供显存不足时降级使用。
    """
    dev = next(model.parameters()).device
    axes = torch.linspace(-1, 1, n)
    base = torch.stack(torch.meshgrid(axes, axes, axes, indexing="ij"), -1)[None].to(dev)

    if win <= 0 or win >= n:
        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logit, _ = model(inputs.to(dev), base)
        return logit.float().argmax(1)[0].cpu().numpy().astype(np.uint8)

    from scipy.ndimage import gaussian_filter
    acc = np.zeros((19, n, n, n), dtype=np.float32)
    wgt = np.zeros((n, n, n), dtype=np.float32)
    # 余弦窗，中心权重高、边缘趋零，避免拼接硬边
    cw = np.sin(np.linspace(0, np.pi, win)) ** 2
    cw = (cw[:, None, None] * cw[None, :, None] * cw[None, None, :]).astype(np.float32)

    def starts_of(nn, w, s):
        r = list(range(0, nn - w + 1, s))
        if not r or r[-1] != nn - w:
            r.append(nn - w)
        return r

    k = 0
    with torch.no_grad():
        for i in starts_of(n, win, stride):
            for j in starts_of(n, win, stride):
                for m in starts_of(n, win, stride):
                    patch = base[:, m:m + win, j:j + win, i:i + win]
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        logit, _ = model(inputs.to(dev), patch)
                    pr = torch.softmax(logit.float(), 1)[0].cpu().numpy()
                    acc[:, m:m + win, j:j + win, i:i + win] += pr * cw
                    wgt[m:m + win, j:j + win, i:i + win] += cw
                    k += 1
    print(f"  滑窗 {k} 块完成")
    return (acc / np.maximum(wgt, 1e-6)).argmax(0).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True, help="含 lung/airway/artery/vein/lobe.nii.gz 的目录")
    ap.add_argument("--pkg", required=True, help="模型包目录（含 weights.pth 或 model_best.pth）")
    ap.add_argument("--out", default=None, help="输出目录，默认 <case>/segment_pred")
    ap.add_argument("--win", type=int, default=0, help=">0 时改为滑窗推理，用于显存不足的机器")
    ap.add_argument("--export-mesh", action="store_true")
    ap.add_argument("--face-budget", type=int, default=4000, help="每段面数上限，0 表示不限制")
    args = ap.parse_args()

    cfg = import_module("configs.lbav_config")
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = build_model(cfg).to(dev)
    wpath = os.path.join(args.pkg, "weights.pth")
    if not os.path.exists(wpath):
        wpath = os.path.join(args.pkg, "model_best.pth")
    w = torch.load(wpath, map_location=dev, weights_only=False)
    state = {k.replace("module.", ""): v for k, v in w.get("model", w).items()}
    model.load_state_dict(state)
    model.eval()
    print(f"载入 {wpath}  epoch={w.get('epoch')} best_dice={w.get('best_dice')}")

    inputs, bb, shape, ref = build_inputs(args.case)
    print(f"病例 {shape} 肺部范围 {bb.tolist()}")

    pred128 = full_infer(model, inputs, win=args.win)
    rest = resize(pred128.astype(np.float32), tuple(bb[:, 1] - bb[:, 0] + 1)).astype(np.uint8)
    full = np.zeros(shape, dtype=np.uint8)
    full[bb[0, 0]:bb[0, 1] + 1, bb[1, 0]:bb[1, 1] + 1, bb[2, 0]:bb[2, 1] + 1] = rest

    out_dir = args.out or os.path.join(args.case, "segment_pred")
    os.makedirs(out_dir, exist_ok=True)
    img = sitk.GetImageFromArray(full)
    img.CopyInformation(ref)
    dst = os.path.join(out_dir, "lungsegment_pred.nii.gz")
    sitk.WriteImage(img, dst)
    print(f"写入 {dst}")

    vox = float(np.prod(ref.GetSpacing()) / 1000.0)
    summary = {}
    for c in range(1, 19):
        n = int((full == c).sum())
        summary[c] = {"seg_id": c, "key": SEG_KEYS[c], "name": SEG_NAMES[c],
                      "cn": SEG_CN[c], "voxels": n, "volume_cm3": round(n * vox, 2)}
    present = [c for c in summary if summary[c]["voxels"] > 0]
    print(f"预测到 {len(present)}/18 段，总体积 {sum(v['volume_cm3'] for v in summary.values()):.1f} cm3")
    for c in present:
        print(f"  {summary[c]['key']:6s} {summary[c]['cn']:10s} {summary[c]['volume_cm3']:8.2f} cm3")
    with open(os.path.join(out_dir, "segments.json"), "w", encoding="utf-8") as f:
        json.dump({"structures": [summary[c] for c in present],
                   "missing_segments": [SEG_KEYS[c] for c in summary if c not in present]},
                  f, ensure_ascii=False, indent=2)

    if args.export_mesh:
        import trimesh
        from skimage import measure
        from scipy import ndimage as ndi
        sp = ref.GetSpacing()
        mdir = os.path.join(out_dir, "meshes")
        os.makedirs(mdir, exist_ok=True)
        tot_f, tot_b = 0, 0
        report = {}
        for c in present:
            m = (full == c)
            if m.sum() < 50:
                continue
            # 平滑前先闭运算填掉单层孔洞，避免面片碎裂
            m = ndi.binary_closing(m, ndi.generate_binary_structure(3, 1), iterations=1)
            v, fc, _, _ = measure.marching_cubes(m.astype(np.float32), 0.5, spacing=sp)
            mesh = trimesh.Trimesh(v, fc)
            # 逐段面数预算，避免 18 段拼起来撑爆小程序
            if args.face_budget and len(mesh.faces) > args.face_budget:
                try:
                    mesh = mesh.simplify_quadric_decimation(args.face_budget)
                except Exception:
                    pass
            p = os.path.join(mdir, f"seg{c:02d}.glb")
            mesh.export(p)
            sz = os.path.getsize(p)
            tot_f += len(mesh.faces)
            tot_b += sz
            report[c] = {"faces": len(mesh.faces), "glb_kb": round(sz / 1024, 1)}
            print(f"  seg{c:02d} {len(mesh.faces):6d} 面  {sz/1024:7.1f} KB")
        print(f"网格合计 {tot_f} 面 / {tot_b/1048576:.2f} MB -> {mdir}")
        with open(os.path.join(mdir, "mesh_report.json"), "w", encoding="utf-8") as f:
            json.dump({"total_faces": tot_f, "total_mb": round(tot_b / 1048576, 2),
                       "per_segment": report}, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
