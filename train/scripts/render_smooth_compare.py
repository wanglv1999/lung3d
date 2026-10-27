"""渲染肺段网格的平滑效果对比图（VTK 离屏）。

对比两件事：
  1. 着色方式 —— flat（相当于 GLB 缺 NORMAL）vs Phong（有顶点法线）
  2. 几何参数 —— 现状 / 加后平滑 / 后平滑+更多面

用法:
    python render_smooth_compare.py --seg 4
"""
import argparse
import os
import sys

import numpy as np

import torch  # noqa: F401  必须早于 nibabel
import nibabel as nib

sys.path.insert(0, r"C:\Users\USERNAME\AppData\Local\Programs\Lung3D")
import lung3d_mesh_vtk as mv  # noqa: E402
import trimesh  # noqa: E402

CACHE = r"E:\lung3D\03_模型\评估\segvol_14090000.nii.gz"
OUT = r"E:\lung3D\03_模型\评估\渲染"

VARIANTS = [
    ("B_后平滑20_5k",  6, 0.10, 5000, 20, 0.08),
    ("E_后平滑35_5k",  6, 0.10, 5000, 35, 0.10),
    ("F_后平滑25_4k",  6, 0.10, 4000, 25, 0.09),
    ("G_重预平滑_5k", 40, 0.05, 5000, 25, 0.09),
]


def to_vtk_polydata(mesh):
    import vtk
    from vtk.util import numpy_support as nps
    pd = vtk.vtkPolyData()
    pts = vtk.vtkPoints()
    pts.SetData(nps.numpy_to_vtk(
        np.ascontiguousarray(mesh.vertices, dtype=np.float64), deep=True))
    pd.SetPoints(pts)
    f = np.asarray(mesh.faces, dtype=np.int64)
    arr = np.hstack([np.full((len(f), 1), 3, dtype=np.int64), f]).ravel()
    cells = vtk.vtkCellArray()
    cells.SetCells(len(f), nps.numpy_to_vtkIdTypeArray(arr, deep=True))
    pd.SetPolys(cells)
    return pd


def render(mesh, path, flat=False, size=(720, 720), zoom=1.0, color=(0.82, 0.82, 0.84)):
    import vtk
    from vtk.util import numpy_support as nps

    pd = to_vtk_polydata(mesh)
    # 点法线：SplittingOff 让法线跨越相邻三角形做平均 = 平滑着色
    pn = vtk.vtkPolyDataNormals()
    pn.SetInputData(pd)
    pn.SetComputePointNormals(True)
    pn.SetComputeCellNormals(False)
    pn.SetSplitting(False)
    pn.SetConsistency(True)
    pn.Update()
    pd = pn.GetOutput()

    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputData(pd)
    mapper.SetScalarVisibility(0)

    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    pr = actor.GetProperty()
    pr.SetColor(*color)
    pr.SetAmbient(0.18)
    pr.SetDiffuse(0.78)
    pr.SetSpecular(0.22)
    pr.SetSpecularPower(28)
    if flat:
        pr.SetInterpolationToFlat()
    else:
        pr.SetInterpolationToPhong()

    ren = vtk.vtkRenderer()
    ren.AddActor(actor)
    ren.SetBackground(0.97, 0.97, 0.975)
    for pos, inten in (((0.5, 0.9, 0.9), 1.0), ((-0.8, 0.3, 0.2), 0.45),
                       ((0.1, -0.8, 0.6), 0.35)):
        lt = vtk.vtkLight()
        lt.SetPosition(*pos)
        lt.SetFocalPoint(0, 0, 0)
        lt.SetIntensity(inten)
        ren.AddLight(lt)

    win = vtk.vtkRenderWindow()
    win.SetOffScreenRendering(1)
    win.AddRenderer(ren)
    win.SetSize(*size)
    win.SetMultiSamples(0)
    ren.ResetCamera()
    ren.GetActiveCamera().Zoom(zoom)
    win.Render()

    w2i = vtk.vtkWindowToImageFilter()
    w2i.SetInput(win)
    w2i.SetScale(1)
    w2i.ReadFrontBufferOff()
    w2i.Update()
    wr = vtk.vtkPNGWriter()
    wr.SetFileName(path)
    wr.SetInputConnection(w2i.GetOutputPort())
    wr.Write()
    win.Finalize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg", type=int, default=4)
    ap.add_argument("--zoom", type=float, default=1.9, help="放大倍率，>1 看细节")
    a = ap.parse_args()

    im = nib.load(CACHE)
    vol = np.asarray(im.dataobj).astype(np.uint8)
    aff = im.affine
    os.makedirs(OUT, exist_ok=True)

    from scipy import ndimage as ndi
    m = (vol == a.seg)
    lab, nl = ndi.label(m)
    if nl > 1:
        sizes = np.bincount(lab.ravel())[1:]
        m = (lab == int(np.argmax(sizes)) + 1)

    old_pb = os.environ.get(mv.ENV_PASSBAND)
    old_fb = os.environ.get(mv.ENV_FACE_BUDGET)
    shots = []
    try:
        for name, sm, pb, budget, post, postpb in VARIANTS:
            os.environ[mv.ENV_FACE_BUDGET] = "segment:%d" % budget
            os.environ[mv.ENV_PASSBAND] = str(pb)
            mesh = mv.mask_to_trimesh(m, aff, ds_factor=1, smooth=sm,
                                      key="segment", role="segment",
                                      post_smooth=post, post_passband=postpb)
            ang = np.degrees(np.abs(mesh.face_adjacency_angles))
            for flat in (True, False):
                tag = "%s_%s" % (name, "flat" if flat else "phong")
                p = os.path.join(OUT, "seg%02d_%s.png" % (a.seg, tag))
                render(mesh, p, flat=flat, zoom=a.zoom)
                shots.append((tag, p))
                print("  %-18s %5d面 二面角中位%5.1f° -> %s"
                      % (tag, len(mesh.faces), np.median(ang), os.path.basename(p)))
    finally:
        for k, v in ((mv.ENV_PASSBAND, old_pb), (mv.ENV_FACE_BUDGET, old_fb)):
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    # 拼图：行 = 几何参数，列 = flat / phong
    from PIL import Image, ImageDraw, ImageFont
    rows = len(VARIANTS)
    ims = [Image.open(p) for _, p in shots]
    w, h = ims[0].size
    sheet = Image.new("RGB", (w * 2, h * rows), "white")
    for i, (tag, _) in enumerate(shots):
        sheet.paste(ims[i], ((i % 2) * w, (i // 2) * h))
    d = ImageDraw.Draw(sheet)
    font = None
    for f in (r"C:\Windows\Fonts\msyhbd.ttc", r"C:\Windows\Fonts\msyh.ttc"):
        if os.path.exists(f):
            font = ImageFont.truetype(f, 22)
            break
    for r in range(rows):
        txt = "%s   left=flat(no normal)   right=phong(normal)" % VARIANTS[r][0]
        d.text((12, r * h + 8), txt, fill=(20, 20, 20), font=font)
    out = os.path.join(OUT, "对比_seg%02d.png" % a.seg)
    sheet.save(out)
    print("拼图:", out)


if __name__ == "__main__":
    main()
