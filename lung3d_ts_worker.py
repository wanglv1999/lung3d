"""TotalSegmentator 单段推理的子进程入口。

主流程把「肺叶分割」从原来的串行位置挪到另一张显卡上、与血管分割同时跑，
这一层必须放在独立子进程里：CUDA_VISIBLE_DEVICES 是在 CUDA 初始化时读取的，
父进程已经初始化过 CUDA，改环境变量对父进程无效；只有新起一个进程、
在启动前设好环境变量，才能真正落到第二张卡上。

结果不靠 stdout（pythonw 下可能是 None），统一写一个 JSON 文件。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

# 与主流程一致：先 import torch 让 c10.dll 早于 ITK 系 DLL 加载
import torch  # noqa: F401


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)      # lung_vessels / total
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--result", required=True)    # 结果 JSON 路径
    ap.add_argument("--code-dir", default="")
    a = ap.parse_args()

    if a.code_dir and a.code_dir not in sys.path:
        sys.path.insert(0, a.code_dir)

    # nnU-Net 后台预处理进程数：与主流程同一个环境变量，默认 2
    n = int(os.environ.get("LUNG3D_NNUNET_PROC", "2"))
    os.environ["nnUNet_def_n_proc"] = str(max(1, n))
    os.environ.setdefault("nnUNet_def_n_proc_export", str(max(1, n)))

    out = {"ok": False, "task": a.task, "fast": bool(a.fast),
           "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
    t0 = time.time()
    try:
        from totalsegmentator.python_api import totalsegmentator

        os.makedirs(a.output, exist_ok=True)
        totalsegmentator(
            a.input,
            a.output,
            task=a.task,
            device="gpu",
            fast=bool(a.fast),
            nora_tag=True,
            quiet=True,
            nr_thr_resamp=int(os.environ.get("LUNG3D_NR_THR_RESAMP", "1")),
            nr_thr_saving=int(os.environ.get("LUNG3D_NR_THR_SAVING", "1")),
        )
        out["ok"] = True
    except Exception as e:                      # 失败也要落盘，父进程据此决定回退
        out["error"] = "%s: %s" % (type(e).__name__, e)
    out["seconds"] = round(time.time() - t0, 1)
    out["files"] = [f for f in sorted(os.listdir(a.output))
                    if f.endswith(".nii.gz")] if os.path.isdir(a.output) else []
    with open(a.result, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False)
    sys.exit(0 if out["ok"] else 1)


if __name__ == "__main__":
    main()
