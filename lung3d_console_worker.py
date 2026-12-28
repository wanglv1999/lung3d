#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Lung3D 重建控制台的执行端（替代 Qt 的 ReconstructWorker 线程）

由 lung3d_console.py 以子进程方式拉起：

    python -u lung3d_console_worker.py <config.json>

约定输出（控制台按行解析，不依赖 Qt 信号）：
    @@CASE i total 名称     开始处理第 i 个病例
    @@PROGRESS i total      第 i 个病例处理完（无论成败）
    @@DONE ok failed        全部结束

停止：控制台写 stop_file，本进程在当前病例完成后退出（不硬杀，避免
GPU 上下文被打断导致显存残留）。force 才由控制台 kill 进程。
"""
import argparse
import json
import sys
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))


def emit(s):
    sys.stdout.write(s if s.endswith("\n") else s + "\n")
    sys.stdout.flush()


def main():
    if len(sys.argv) < 2:
        emit("用法: python lung3d_console_worker.py <config.json>")
        return 2
    cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))

    stop_file = Path(cfg["stop_file"]) if cfg.get("stop_file") else None

    def stopped():
        return bool(stop_file and stop_file.exists())

    try:
        import lung3d_reconstruct as lr
    except Exception as e:
        emit("无法导入分割引擎 lung3d_reconstruct: %s" % e)
        emit("@@DONE 0 1")
        return 1

    args = argparse.Namespace(
        device=cfg.get("device", "cuda"),
        fast=bool(cfg.get("fast")),
        no_nodules=bool(cfg.get("no_nodules")),
        nodule_score=float(cfg.get("nodule_score", 0.3)),
        nodule_model=cfg.get("nodule_model") or str(HERE / "monai_nodule"),
        lobes=bool(cfg.get("lobes")),
        lobes_fast=bool(cfg.get("lobes_fast", True)),
        vessel_refine=bool(cfg.get("vessel_refine")),
        # 界面按直径填，算法按半径用；rmin/rmax 必须一起给，
        # 否则外周门槛会停在默认值、与近端判据倒挂（见 lung3d_gui 注释）
        vessel_rmin=(float(cfg["vessel_min_d"]) / 2.0) if cfg.get("vessel_min_d") else None,
        vessel_rmax=(float(cfg["vessel_min_d"]) / 2.0) if cfg.get("vessel_min_d") else None,
        upload_pack=bool(cfg.get("upload_pack")),
        ggo_faint=bool(cfg.get("ggo_faint", True)),
        lesion_min_mm=(float(cfg["lesion_min_mm"]) if cfg.get("lesion_min_mm") else None),
        lesion_min_mm_faint=float(cfg.get("lesion_min_mm_faint", 6.0)),
    )

    root = Path(cfg["input"]).expanduser().resolve()
    out_root = Path(cfg["output"]).expanduser().resolve()

    emit("========== Lung3D 分割重建 ==========")
    emit("输入: %s" % root)
    emit("输出: %s" % out_root)
    emit("设备: %s   快速模式: %s   结节检测: %s   分数阈值: %.2f"
         % (args.device, args.fast, "跳过" if args.no_nodules else "开启", args.nodule_score))
    emit("肺叶: %s   血管细径化: %s   上传包: %s"
         % (("开启" if args.lobes else "关闭")
            + ("（3mm）" if args.lobes and args.lobes_fast else
               ("（1.5mm）" if args.lobes else "")),
            ("开启" if args.vessel_refine else "关闭"),
            ("生成" if args.upload_pack else "不生成")))
    emit("结节模型: %s" % args.nodule_model)

    if not root.exists():
        emit("输入不存在: %s" % root)
        emit("@@DONE 0 1")
        return 1

    cases = lr.find_dicom_cases(root)
    if not cases and root.is_file() and root.name.lower().endswith((".nii", ".nii.gz")):
        cases = [root]
    if not cases:
        emit("未找到可处理的病例（DICOM目录或NIfTI）。")
        emit("@@DONE 0 1")
        return 1

    total = len(cases)
    emit("共 %d 个病例，开始处理…" % total)
    ok = failed = 0
    for i, case in enumerate(cases, 1):
        if stopped():
            emit("[停止] 已跳过剩余 %d 个病例。" % (total - i + 1))
            break
        emit("@@CASE %d %d %s" % (i, total, case.name))
        case_dir = out_root / ("case_%03d_%s" % (i, case.name))
        try:
            lr.process_case(case, case_dir, args)
            ok += 1
            emit("--- 病例 %d/%d 完成：%s" % (i, total, case_dir.name))
        except Exception as e:
            # 方位闸门这类「输入不合格」的错误，堆栈没有信息量
            if "拒绝重建" in str(e):
                emit("!!! 病例 %s 已拒绝: %s" % (case, e))
            else:
                emit("!!! 病例 %s 处理失败: %s" % (case, e))
                emit(traceback.format_exc())
            failed += 1
        emit("@@PROGRESS %d %d" % (i, total))

    emit("全部完成。" if ok and not failed else ("未完成任何病例。" if not ok else "部分完成。"))
    emit("@@DONE %d %d" % (ok, failed))
    return 0


if __name__ == "__main__":
    sys.exit(main())
