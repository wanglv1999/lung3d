#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Lung3D 本地病例查看器（Web 版，替代 Qt 的 viewer3d.py）

用法：
    python lung3d_local_view.py "E:\\lung3d_publish\\out_xxx\\case_001_xxx"
    python lung3d_local_view.py 某病例.nii.gz
    python lung3d_local_view.py            # 不带参数则弹目录选择（拖到 bat 上亦可）

做的事：
  1. 读源病例的 combined.nii.gz / labels.json / report.json / ct.nii.gz
  2. 在本地缓存目录里重建成本前端认识的 GLB 病例（只读源目录，绝不写入）
  3. 起一个只监听 127.0.0.1 的 FastAPI（复用 lung3d_api 的全部接口与 web/ 前端）
  4. 自动打开浏览器到该病例

缓存：%LOCALAPPDATA%\\Lung3D\\local_view\\<case_id>
源文件的 mtime/大小变了才重建；--rebuild 强制重建。
"""
import argparse
import hashlib
import json
import os
import socket
import sys
import threading
import time
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# 环境变量必须在 import lung3d_api 之前设好（CASE_ROOT 在模块导入时解析）
ENV_CASE_ROOT = "CASE_ROOT"


def log(msg):
    print(msg, flush=True)


def default_cache_root():
    """缓存根：Windows 放 %LOCALAPPDATA%，Linux 放 XDG cache（绝不落进工程目录）。"""
    if os.environ.get("LOCALAPPDATA"):
        base = Path(os.environ["LOCALAPPDATA"])
    elif sys.platform.startswith("linux"):
        base = Path(os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"))
    else:
        base = Path.home()
    return base / "Lung3D" / "local_view"


def case_id_for(src: Path):
    """稳定的病例编号：同一路径永远是同一个 id，便于复用缓存。"""
    h = hashlib.sha1(str(src).lower().encode("utf-8")).hexdigest()[:10]
    return "local-" + h


def source_stamp(src: Path):
    """源病例指纹：文件名 + 大小 + mtime。变了就重建。"""
    files = []
    if src.is_dir():
        for name in ("combined.nii.gz", "ct.nii.gz", "labels.json", "report.json"):
            f = src / name
            if f.exists():
                st = f.stat()
                files.append([name, st.st_size, int(st.st_mtime)])
    else:
        st = src.stat()
        files.append([src.name, st.st_size, int(st.st_mtime)])
    return {"src": str(src), "files": files}


def _cache_is_fresh(cache_dir: Path, stamp):
    rp = cache_dir / "report.json"
    sp = cache_dir / "_source.json"
    if not rp.exists() or not sp.exists():
        return False
    try:
        old = json.loads(sp.read_text(encoding="utf-8"))
    except Exception:
        return False
    return old == stamp


def collect_masks(src: Path, api):
    """只取 labels.json 里登记的结构。

    刻意不走 api.extract_from_case_dir：它会顺带读 seg_totalseg/ 下上百个
    器官掩膜，网格化时全部都要过一遍 marching cubes，几分钟都出不来。
    """
    label_cfg = api.load_label_config(src)
    if not label_cfg and (src / "report.json").exists():
        rep = api.load_report_json(src)
        if isinstance(rep.get("labels"), dict):
            label_cfg = rep["labels"]

    combined = src / "combined.nii.gz"
    if not combined.exists():
        raise SystemExit("源病例缺少 combined.nii.gz：%s\n"
                         "请先跑 lung3d_reconstruct.py，或用 --input 指向完整病例目录。" % src)
    masks = api.masks_from_nifti(combined, "combined.nii.gz", label_cfg) or {}
    if not masks:
        raise SystemExit("combined.nii.gz 里没有可用的标签体数据。")

    report = api.load_report_json(src)
    ct_data, ct_affine = None, None
    ct_path = src / "ct.nii.gz"
    if ct_path.exists():
        log("  读取 CT：%s" % ct_path.name)
        ct_data, ct_affine = api.load_ct(ct_path)
    return masks, ct_data, ct_affine, report, label_cfg


def resolve_case_dir(src: Path):
    """允许直接拖输出的父目录：自动下钻到 case_xxx（多个时取最新）。

    拖一个 out_2026xxxx 上去是人的直觉，但真正的病例在它下面的子目录里。
    """
    if not src.is_dir() or (src / "combined.nii.gz").exists():
        return src
    subs = [d for d in src.iterdir()
            if d.is_dir() and (d / "combined.nii.gz").exists()]
    if not subs:
        return src
    subs.sort(key=lambda d: (d / "combined.nii.gz").stat().st_mtime, reverse=True)
    if len(subs) > 1:
        log("该目录下有 %d 个病例，选用最新的：%s" % (len(subs), subs[0].name))
    return subs[0]


def prepare(src: Path, force=False):
    """把源病例转成本地缓存病例，返回 (缓存根目录, case_id)。"""
    src = src.expanduser()
    if not src.exists():
        raise SystemExit("路径不存在：%s" % src)
    if not (src.is_dir() or src.name.lower().endswith((".nii", ".nii.gz"))):
        raise SystemExit("只支持病例目录或 .nii/.nii.gz：%s" % src)

    src = resolve_case_dir(src)

    cache_root = default_cache_root()
    cid = case_id_for(src)
    cache_dir = cache_root / cid
    stamp = source_stamp(src)

    if not force and _cache_is_fresh(cache_dir, stamp):
        log("缓存已就绪：%s" % cache_dir)
        return cache_root, cid

    log("首次打开该病例，正在生成本地三维缓存（约 1 分钟，之后秒开）…")
    t0 = time.time()

    # 必须在设置 CASE_ROOT 之后导入，否则 lung3d_api 会把产物写进项目目录
    os.environ[ENV_CASE_ROOT] = str(cache_root)
    os.environ["CASE_EXPIRE_DAYS"] = "0"     # 本地缓存不自动清理
    import lung3d_api as api

    if cache_dir.exists():
        import shutil
        shutil.rmtree(cache_dir, ignore_errors=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    if src.is_dir():
        masks, ct_data, ct_affine, report, label_cfg = collect_masks(src, api)
    else:
        # 单个文件：能认成分割就当掩膜，否则当 CT
        img = api.load_nifti(src)
        if api.nifti_is_segmentation(img):
            masks = api.masks_from_nifti(src, src.name) or {}
            ct_data, ct_affine, report, label_cfg = None, None, {}, None
        else:
            masks, report, label_cfg = {}, {}, None
            ct_data, ct_affine = api.load_ct(src)

    # 病灶清单随病例走，网页端靠它打「淡磨玻璃」标记
    for nm in ("lesions.json", "centerlines.bin", "implicit.bin", "segments.json"):
        f = src / nm if src.is_dir() else None
        if f is not None and f.exists():
            import shutil
            shutil.copy2(str(f), str(cache_dir / nm))

    info = api.build_case(cache_dir, masks, ct_data, ct_affine, report, label_cfg)

    # 标题用目录名，比 DICOM 的 accession number 好认
    info["name"] = src.name if src.is_dir() else src.stem
    info["source_path"] = str(src)
    api.write_json_atomic(cache_dir / "report.json", info)
    (cache_dir / "_source.json").write_text(
        json.dumps(stamp, ensure_ascii=False, indent=2), encoding="utf-8")

    n = len(info.get("structures") or [])
    log("完成：%d 个结构，用时 %.1fs" % (n, time.time() - t0))
    if n == 0:
        raise SystemExit("没有生成任何结构网格，源数据可能不是分割结果。")
    return cache_root, cid


def free_port():
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _open_browser_when_ready(url, port, timeout=40.0):
    """等服务真的起来了再开浏览器，避免打开一个连接被拒的空白页。"""
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                break
        except OSError:
            time.sleep(0.25)
    try:
        webbrowser.open(url)
    except Exception:
        pass


def pick_path_gui():
    """没有拖拽参数时，用一个系统文件选择框问路径（tkinter，不依赖 Qt）。"""
    try:
        import tkinter as tk
        from tkinter import filedialog
        r = tk.Tk()
        r.withdraw()
        d = filedialog.askdirectory(title="选择病例目录（lung3d 输出里的 case_xxx）")
        if not d:
            f = filedialog.askopenfilename(
                title="或选择一个 .nii.gz",
                filetypes=[("NIfTI", "*.nii *.nii.gz"), ("全部", "*.*")])
            d = f
        r.destroy()
        return d
    except Exception as e:
        log("无法打开选择框（%s），请在命令行给出路径。" % e)
        return ""


def main():
    ap = argparse.ArgumentParser(description="Lung3D 本地病例查看器（Web 版）")
    ap.add_argument("path", nargs="?", help="病例目录或 .nii.gz")
    ap.add_argument("--port", type=int, default=0, help="端口，默认自动挑一个空闲的")
    ap.add_argument("--no-open", action="store_true", help="不自动开浏览器")
    ap.add_argument("--rebuild", action="store_true", help="强制重建缓存")
    ap.add_argument("--prepare-only", action="store_true", help="只生成缓存不起服务")
    args = ap.parse_args()

    raw = args.path or ""
    if not raw:
        raw = pick_path_gui()
        if not raw:
            raise SystemExit("未选择病例，退出。")
    src = Path(raw).resolve()

    cache_root, cid = prepare(src, force=args.rebuild)
    if args.prepare_only:
        log("缓存目录：%s" % (cache_root / cid))
        return

    port = args.port or free_port()
    url = "http://127.0.0.1:%d/?case=%s" % (port, cid)

    os.environ[ENV_CASE_ROOT] = str(cache_root)
    os.environ["CASE_EXPIRE_DAYS"] = "0"

    log("")
    log("@@URL %s" % url)          # 供控制台解析（机器可读）
    log("  本地查看地址：%s" % url)
    log("  只监听 127.0.0.1，局域网内其他机器访问不到；关掉本窗口即停止。")
    log("")

    if not args.no_open:
        threading.Thread(target=_open_browser_when_ready, args=(url, port),
                         daemon=True).start()

    import lung3d_api
    sys.argv = ["lung3d_api", "--host", "127.0.0.1", "--port", str(port),
                "--web", str(ROOT / "web")]
    lung3d_api.main()


if __name__ == "__main__":
    main()
