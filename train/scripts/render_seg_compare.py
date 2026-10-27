"""肺段分割可视化：同一例的真值 vs 预测，3D 视图 + 切面叠加。

用法:
    python render_seg_compare.py --pkg model/lungsegment_v1 --pid lung3d_00500 --out out/seg_compare.png
"""
import argparse, json, os, sys

import numpy as np
import torch

ROOT = "E:/lung3d_train"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "code"))
from importlib import import_module
from train_local import build_model

# 18 段配色（左右肺各一套，同叶内相邻段色相接近）
PALETTE = [
    (0, 0, 0), (230, 25, 75), (245, 130, 48), (255, 225, 25), (210, 245, 60),
    (60, 180, 75), (70, 240, 240), (0, 130, 200), (145, 30, 180), (240, 50, 230),
    (128, 0, 0), (170, 110, 40), (128, 128, 0), (0, 128, 128), (0, 0, 128),
    (255, 150, 150), (85, 60, 20), (190, 190, 90), (60, 60, 190),
]


def load_model(pkg, cfg, dev):
    model = build_model(cfg).to(dev)
    p = os.path.join(pkg, "weights.pth")
    if not os.path.exists(p):
        p = os.path.join(pkg, "model_best.pth")
    w = torch.load(p, map_location=dev, weights_only=False)
    model.load_state_dict({k.replace("module.", ""): v for k, v in w.get("model", w).items()})
    return model.eval()


def infer(model, z, dev, n=128):
    eye = torch.eye(6)
    lobe = torch.from_numpy(z["lobe"]).long()
    onehot = eye[lobe].permute(3, 0, 1, 2).float()
    base = [torch.from_numpy(z[k]).float().unsqueeze(0) for k in ("airway", "artery", "vein")]
    inputs = torch.cat(base + [onehot], 0)[None].to(dev)
    ax = torch.linspace(-1, 1, n)
    grid = torch.stack(torch.meshgrid(ax, ax, ax, indexing="ij"), -1)[None].to(dev)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
        out, _ = model(inputs, grid)
    return out.float().argmax(1)[0].cpu().numpy().astype(np.uint8)


def actors_for(vtk, vol, spacing, opacity=1.0):
    """逐段二值化后做 marching cubes。

    注意：不能在标签图上直接取等值面——SetValue(0, c-0.5) 提取的是
    「label >= c」的并集，18 段会叠成一个整肺，看着全是一个颜色。
    """
    import vtk.util.numpy_support as ns

    D, H, W = vol.shape
    acts = []
    for c in range(1, 19):
        m = (vol == c)
        if not m.any():
            continue
        m = m.astype(np.float32)
        try:
            from scipy import ndimage as ndi
            m = ndi.gaussian_filter(m, 0.7)
        except Exception:
            pass
        img = vtk.vtkImageData()
        img.SetDimensions(W, H, D)
        img.SetSpacing(spacing[2], spacing[1], spacing[0])
        img.GetPointData().SetScalars(ns.numpy_to_vtk(np.ascontiguousarray(m.ravel()), deep=True))

        mc = vtk.vtkMarchingCubes()
        mc.SetInputData(img)
        mc.SetValue(0, 0.5)
        mc.ComputeNormalsOn()
        mc.Update()
        if mc.GetOutput().GetNumberOfPoints() == 0:
            continue
        mp = vtk.vtkPolyDataMapper()
        mp.SetInputConnection(mc.GetOutputPort())
        mp.ScalarVisibilityOff()
        r, g, b = [x / 255 for x in PALETTE[c]]
        a = vtk.vtkActor()
        a.SetMapper(mp)
        a.GetProperty().SetColor(r, g, b)
        a.GetProperty().SetOpacity(opacity)
        a.GetProperty().SetSpecular(0.2)
        a.GetProperty().SetSpecularPower(20)
        a.GetProperty().SetAmbient(0.28)
        a.GetProperty().SetDiffuse(0.78)
        acts.append(a)
    return acts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkg", default=os.path.join(ROOT, "model/lungsegment_v1"))
    ap.add_argument("--cache", default=os.path.join(ROOT, "cache"))
    ap.add_argument("--pid", required=True)
    ap.add_argument("--out", default=os.path.join(ROOT, "out/seg_compare.png"))
    ap.add_argument("--zoom", type=float, default=0.62, help="主视图相机视场缩放")
    args = ap.parse_args()

    cfg = import_module("configs.lbav_config")
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = load_model(args.pkg, cfg, dev)
    z = np.load(os.path.join(args.cache, args.pid + ".npz"))
    gt = z["lungsegment"].astype(np.uint8)
    print("推理中…")
    pred = infer(model, z, dev)

    inter = []
    for c in range(1, 19):
        p, t = (pred == c), (gt == c)
        if t.sum() == 0:
            continue
        inter.append(2 * np.logical_and(p, t).sum() / (p.sum() + t.sum() + 1e-8))
    print(f"{args.pid}  mean Dice {np.mean(inter):.4f}")

    import vtk
    # 各向同性 1mm 便于观察
    sp = (1.0, 1.0, 1.0)
    # 用真值算统一相机参数，保证两幅图视角完全一致
    nz = np.nonzero(gt)
    c0, c1, c2 = [float(a.mean()) for a in nz]
    span = float(max(nz[0].max() - nz[0].min(), nz[1].max() - nz[1].min(), nz[2].max() - nz[2].min()))
    center = (c2, c1, c0)          # VTK 是 (x,y,z) = (axis2, axis1, axis0)
    # 按相机视场角反算距离，保证整肺刚好占满画面（span 是最大外接尺寸）
    half_h = span * 0.60 / max(args.zoom, 0.1)
    dist = half_h / np.tan(np.radians(15.0))

    rw = vtk.vtkRenderWindow()
    rw.SetOffScreenRendering(1)
    rw.SetSize(2200, 1150)
    rw.SetMultiSamples(8)

    for k, (vol, title, dice) in enumerate([(gt, "真值（Lung3D 标注）", np.mean(inter)),
                                           (pred, "模型预测（epoch 99）", np.mean(inter))]):
        ren = vtk.vtkRenderer()
        ren.SetViewport(k * 0.5, 0.0, (k + 1) * 0.5, 1.0)
        ren.SetBackground(1.0, 1.0, 1.0)
        rw.AddRenderer(ren)
        for a in actors_for(vtk, vol, sp):
            ren.AddActor(a)

        cam = ren.GetActiveCamera()
        cam.SetFocalPoint(*center)
        cam.SetPosition(center[0], center[1] - dist, center[2] + dist * 0.08)
        cam.SetViewUp(0, 0, 1)
        cam.Azimuth(28)
        cam.Elevation(14)
        # 先定视角再按实际包围盒取景，两幅图视角一致且都不会被裁掉
        ren.ResetCamera()
        cam.Zoom(1.32)
        ren.ResetCameraClippingRange()

        light = vtk.vtkLight()
        light.SetLightTypeToCameraLight()
        light.SetPosition(0.3, -1, 0.6)
        light.SetIntensity(1.0)
        ren.AddLight(light)

        tp = vtk.vtkTextProperty()
        tp.SetFontFamilyToArial(); tp.SetFontSize(30)
        tp.SetColor(0.08, 0.08, 0.08); tp.BoldOn(); tp.ShadowOff()
        t1 = vtk.vtkTextActor()
        t1.SetTextProperty(tp)
        t1.SetInput(f"{title}\nmean Dice {dice:.3f}   {args.pid}")
        t1.SetTextScaleModeToNone()
        t1.GetPositionCoordinate().SetCoordinateSystemToNormalizedViewport()
        t1.SetPosition(0.03, 0.90)
        ren.AddViewProp(t1)

    rw.Render()
    w2i = vtk.vtkWindowToImageFilter(); w2i.SetInput(rw)
    w2i.SetScale(2); w2i.Update()
    wr = vtk.vtkPNGWriter(); wr.SetFileName(args.out); wr.SetInputConnection(w2i.GetOutputPort())
    wr.Write()
    print(f"图写入 {args.out}")


if __name__ == "__main__":
    main()
