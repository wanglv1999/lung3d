"""渲染相邻两段的嵌套情况：整体 + 剖切。

用法:
    python render_pair.py --a 1 --b 3
"""
import argparse
import os
import sys

import numpy as np
import trimesh

import torch  # noqa: F401
import nibabel as nib
from scipy import ndimage as ndi

sys.path.insert(0, r"C:\Users\USERNAME\AppData\Local\Programs\Lung3D")
import lung3d_mesh_vtk as mv  # noqa: E402
import lung3d_segments as lseg  # noqa: E402

OUT = r"E:\lung3D\03_模型\评估\渲染"
COLORS = {1: (0.85, 0.15, 0.30), 3: (0.95, 0.72, 0.15)}


def to_pd(mesh):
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


def normals(pd):
    import vtk
    pn = vtk.vtkPolyDataNormals()
    pn.SetInputData(pd)
    pn.SetComputePointNormals(True)
    pn.SetComputeCellNormals(False)
    pn.SetSplitting(False)
    pn.SetConsistency(True)
    pn.Update()
    return pn.GetOutput()


def shot(meshes, path, clip_x=None, size=(760, 760), zoom=1.0):
    import vtk

    ren = vtk.vtkRenderer()
    ren.SetBackground(0.97, 0.97, 0.975)
    for key, m in meshes.items():
        pd = normals(to_pd(m))
        if clip_x is not None:
            plane = vtk.vtkPlane()
            plane.SetOrigin(clip_x, 0, 0)
            plane.SetNormal(1, 0, 0)
            cl = vtk.vtkClipPolyData()
            cl.SetInputData(pd)
            cl.SetClipFunction(plane)
            cl.Update()
            pd = cl.GetOutput()
            # 剖面补盖，否则看进去是空壳
            cap = vtk.vtkContourLoopExtraction()
            cap.SetInputData(pd)
            cap.Update()
        mp = vtk.vtkPolyDataMapper()
        mp.SetInputData(pd)
        mp.SetScalarVisibility(0)
        ac = vtk.vtkActor()
        ac.SetMapper(mp)
        pr = ac.GetProperty()
        pr.SetColor(*COLORS.get(key, (0.7, 0.7, 0.7)))
        pr.SetAmbient(0.2)
        pr.SetDiffuse(0.75)
        pr.SetSpecular(0.2)
        pr.SetSpecularPower(25)
        pr.SetInterpolationToPhong()
        if clip_x is not None:
            pr.SetOpacity(0.95)
        ren.AddActor(ac)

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


def build(vol, aff, seg):
    m = (vol == seg)
    lab, n = ndi.label(m)
    if n > 1:
        sz = np.bincount(lab.ravel())[1:]
        m = (lab == int(np.argmax(sz)) + 1)
    return mv.mask_to_trimesh(m, aff, ds_factor=2, smooth=6, key="segment",
                              role="segment", post_smooth=28,
                              post_passband=0.09)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vol", default=r"E:\lung3D\03_模型\评估\segvol_14090000.nii.gz")
    ap.add_argument("--a", type=int, default=1)
    ap.add_argument("--b", type=int, default=3)
    ap.add_argument("--tag", default="before")
    a = ap.parse_args()

    im = nib.load(a.vol)
    vol = np.asarray(im.dataobj).astype(np.uint8)
    aff = im.affine
    meshes = {a.a: build(vol, aff, a.a), a.b: build(vol, aff, a.b)}
    v = np.concatenate([np.asarray(m.vertices) for m in meshes.values()])
    lo, hi = v.min(0), v.max(0)
    ctr = (lo + hi) / 2

    os.makedirs(OUT, exist_ok=True)
    p1 = os.path.join(OUT, "pair_%s_view.png" % a.tag)
    shot(meshes, p1, zoom=1.5)
    p2 = os.path.join(OUT, "pair_%s_cut.png" % a.tag)
    shot(meshes, p2, clip_x=ctr[0], zoom=1.5)
    print("整体:", p1)
    print("剖切:", p2)


if __name__ == "__main__":
    main()
