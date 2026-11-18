"""批量重建：多张 GPU 并行，每例独占一张卡。

用法：
    python run_batch_parallel.py <输入> [<输入> ...] [--output 输出根] [选项]

    <输入> 可以是：含 DICOM 序列的病例目录、单个 .nii/.nii.gz、
                  或一个父目录（自动把每个含影像的子目录当一个病例）

    --gpus 0,1          参与并行的显卡（默认 0,1）
    --jobs 2            同时跑几个（默认等于显卡数）
    --lobes             做肺叶分割（配合 --lobe-fine 用 1.5mm 模型）
    --lobe-fine         肺叶用 1.5mm 精细模型（默认 3mm，快 3~5 倍）
    --vessel-refine     血管细径化
    --upload-pack       生成小程序上传包
    --segments          肺段 18 段（需要 --lobes）
    --fast              TotalSegmentator 快速模式（血管/气管用 3mm 模型）
    --no-gpu-split      不把肺叶分割与血管分割并行（默认并行，同一张卡即可）
    --no-nodules        跳过肺结节检测
    --nodule-model DIR  结节模型目录
    --dry-run           只列出将要处理的病例，不执行

每例的输出在 <输出根>/<病例名>/，日志在同目录 <病例名>.log。
"""
from __future__ import annotations

import argparse
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

APP = Path(__file__).resolve().parent
RECON = APP / "lung3d_reconstruct.py"

IMG_SUFFIX = (".nii", ".nii.gz")
DCM_SUFFIX = (".dcm", ".ima", ".dicom")


def has_images(d: Path) -> bool:
    try:
        for p in d.iterdir():
            if p.is_file():
                low = p.name.lower()
                if low.endswith(IMG_SUFFIX) or low.endswith(DCM_SUFFIX):
                    return True
    except (OSError, PermissionError):
        return False
    return False


def count_dicom(d: Path) -> int:
    n = 0
    try:
        for p in d.iterdir():
            if p.is_file() and p.name.lower().endswith(DCM_SUFFIX):
                n += 1
    except (OSError, PermissionError):
        pass
    return n


def find_cases(root: Path) -> list[tuple[str, Path]]:
    """返回 [(病例名, 输入路径)]。"""
    root = root.resolve()
    if root.is_file():
        name = root.name
        for suf in IMG_SUFFIX:
            if name.lower().endswith(suf):
                return [(name[: -len(suf)], root)]
        return [(root.stem, root)]
    if not root.is_dir():
        raise SystemExit(f"输入不存在: {root}")

    # 自己就是病例（含影像文件）
    if has_images(root):
        return [(root.name, root)]

    cases = []
    for sub in sorted(p for p in root.iterdir() if p.is_dir()):
        if has_images(sub):
            cases.append((sub.name, sub))
        else:
            # 再深一层：DICOM 常见于 <病例>/<序列>/ 结构
            inner = [p for p in sub.iterdir() if p.is_dir() and has_images(p)]
            if inner:
                cases.append((sub.name, sub))
    return cases


def build_cmd(inp: Path, out: Path, a: argparse.Namespace) -> list[str]:
    cmd = [sys.executable, str(RECON), "--input", str(inp), "--output", str(out)]
    if a.fast:
        cmd.append("--fast")
    if a.no_nodules:
        cmd.append("--no-nodules")
    if a.lobes:
        cmd.append("--lobes")
        if not a.lobe_fine:
            cmd.append("--lobes-fast")
    if a.segments:
        cmd.append("--segments")
    if a.vessel_refine:
        cmd.append("--vessel-refine")
    if a.upload_pack:
        cmd.append("--upload-pack")
    if a.nodule_model:
        cmd += ["--nodule-model", a.nodule_model]
    if a.device:
        cmd += ["--device", a.device]
    if a.no_gpu_split:
        cmd.append("--no-gpu-split")
    return cmd


def main():
    ap = argparse.ArgumentParser(description="批量重建，多卡并行")
    ap.add_argument("inputs", nargs="+", help="病例目录 / nii 文件 / 父目录")
    ap.add_argument("--output", default="", help="输出根目录（默认在当前目录下 lung3d_output）")
    ap.add_argument("--gpus", default="0,1", help="参与并行的显卡，如 0,1")
    ap.add_argument("--jobs", type=int, default=0, help="并发数（默认=显卡数）")
    ap.add_argument("--lobes", action="store_true", help="做肺叶分割")
    ap.add_argument("--lobe-fine", action="store_true", help="肺叶用 1.5mm 精细模型")
    ap.add_argument("--segments", action="store_true", help="肺段 18 段（需 --lobes）")
    ap.add_argument("--vessel-refine", action="store_true", help="血管细径化")
    ap.add_argument("--upload-pack", action="store_true", help="生成小程序上传包")
    ap.add_argument("--fast", action="store_true", help="TotalSegmentator 快速模式")
    ap.add_argument("--no-nodules", action="store_true", help="跳过肺结节检测")
    ap.add_argument("--device", default="", choices=["", "cuda", "cpu"])
    ap.add_argument("--no-gpu-split", action="store_true",
                    help="关闭「肺叶与血管并行」（默认开启：肺叶在子进程里跑，"
                         "两张卡时用第二张，单卡时同卡并行）")
    ap.add_argument("--nodule-model", default="")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    cases = []
    for raw in a.inputs:
        cases.extend(find_cases(Path(raw)))
    if not cases:
        raise SystemExit("没有找到可处理的病例（目录里没有 .dcm/.nii/.nii.gz）")

    seen = set()
    uniq = []
    for name, path in cases:
        if name in seen:
            name = f"{name}_{len(uniq)}"
        seen.add(name)
        uniq.append((name, path))
    cases = uniq

    out_root = Path(a.output).resolve() if a.output else (Path.cwd() / "lung3d_output")
    gpus = [g.strip() for g in a.gpus.split(",") if g.strip()] or ["0"]
    jobs = a.jobs or len(gpus)
    jobs = max(1, min(jobs, len(cases)))

    print(f"病例 {len(cases)} 个，显卡 {gpus}，并发 {jobs}")
    for i, (name, path) in enumerate(cases, 1):
        print(f"  {i}. {name}  <- {path}")
    print(f"输出根目录: {out_root}")
    if a.dry_run:
        return

    out_root.mkdir(parents=True, exist_ok=True)
    q: queue.Queue = queue.Queue()
    for c in cases:
        q.put(c)

    results: list[dict] = []
    lock = threading.Lock()
    t_all = time.time()

    def worker(gpu: str):
        while True:
            try:
                name, path = q.get_nowait()
            except queue.Empty:
                return
            out_dir = out_root / name
            out_dir.mkdir(parents=True, exist_ok=True)
            log_path = out_root / f"{name}.log"
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = gpu
            env["PYTHONIOENCODING"] = "utf-8"
            cmd = build_cmd(path, out_dir, a)
            t0 = time.time()
            print(f"[GPU{gpu}] 开始 {name}", flush=True)
            with open(log_path, "w", encoding="utf-8", errors="replace") as lf:
                rc = subprocess.call(cmd, cwd=str(APP), env=env, stdout=lf, stderr=subprocess.STDOUT)
            dt = time.time() - t0
            with lock:
                results.append({"case": name, "gpu": gpu, "rc": rc, "seconds": round(dt, 1)})
            print(f"[GPU{gpu}] {'完成' if rc == 0 else '失败'} {name}  {dt:.0f}s  日志 {log_path}",
                  flush=True)
            q.task_done()

    threads = [threading.Thread(target=worker, args=(gpus[i % len(gpus)],), daemon=True)
               for i in range(jobs)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    wall = time.time() - t_all
    ok = sum(1 for r in results if r["rc"] == 0)
    print("\n===== 汇总 =====")
    for r in sorted(results, key=lambda x: x["case"]):
        print(f"  {r['case']:<28} GPU{r['gpu']}  {r['seconds']:>7.0f}s  "
              f"{'成功' if r['rc'] == 0 else '失败(rc=%d)' % r['rc']}")
    print(f"  合计 {len(results)} 例，成功 {ok}，墙钟 {wall:.0f}s")


if __name__ == "__main__":
    main()
