#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从现成的 centerlines.bin 重出 implicit.bin（不动分割结果、不重跑训练）

用途：算法升级后（例如分叉平滑、末梢处理）让**存量病例**也吃到新几何，
不必重新上传 CT / 重跑分割。整个过程只读 centerlines.bin、只写 implicit.bin，
输入文件与掩膜都不动。

安全约定：
  * 默认先备份成 implicit.bin.bak_<时间戳>，再原子替换（临时文件 + os.replace）；
  * 没有 centerlines.bin 的病例直接跳过，不做任何推测性处理；
  * --dry-run 只算不写，先看体积/面数/连通性变化再决定。

用法：
    # 单例
    python lung3d_rebuild_implicit.py /data/lung3d/cases/20261106_130518_a1dd5d

    # 全部病例（目录下每个子目录）
    python lung3d_rebuild_implicit.py /data/lung3d/cases --all

    # 先演练
    python lung3d_rebuild_implicit.py /data/lung3d/cases --all --dry-run
"""
import argparse
import os
import shutil
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import lung3d_vessels as lv  # noqa: E402

LIMITS = {"lung_arteries": 40000, "lung_veins": 40000, "lung_airways": 24000}


def mesh_stats(verts, faces):
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1).sum()
    vol = np.einsum('ij,ij->i', v0, np.cross(v1, v2)) / 6.0
    return float(area), float(vol.sum())


def find_cases(paths):
    out = []
    for p in paths:
        if os.path.isfile(os.path.join(p, "centerlines.bin")):
            out.append(p)
        elif os.path.isdir(p):
            for name in sorted(os.listdir(p)):
                sub = os.path.join(p, name)
                if os.path.isdir(sub) and os.path.isfile(
                        os.path.join(sub, "centerlines.bin")):
                    out.append(sub)
    return out


def rebuild(case_dir, dry_run=False, keep_backup=True, log=print):
    cl_path = os.path.join(case_dir, "centerlines.bin")
    im_path = os.path.join(case_dir, "implicit.bin")
    src = lv.read_centerlines_bin(cl_path)
    payloads, lines = {}, []
    for key, d in src.items():
        pl = lv.implicit_mesh_payload(d['pos'], d['rad'], d['offs'],
                                      max_faces=LIMITS.get(key, 60000),
                                      log=lines.append)
        payloads[key] = pl
        v = pl['lo'][None, :] + pl['verts'].astype(np.float64) / 65535.0 * pl['ext'][None, :]
        area, vol = mesh_stats(v, np.asarray(pl['tris'], np.int64))
        conn = pl.get('connectivity') or {}
        log("    %-14s %6d 三角  体积 %7.2f cm3  面积 %6.1f cm2  连通分量 %d %s"
            % (key, pl['ntris'], vol / 1000.0, area / 100.0,
               conn.get('n_components', -1),
               '（不连通）' if conn.get('fragmented') else ''))

    old = None
    if os.path.isfile(im_path):
        old = os.path.getsize(im_path)
    if dry_run:
        log("    [dry-run] 未写入 %s" % im_path)
        return dict(n=len(payloads), bytes=old, dry_run=True)

    tmp = im_path + ".tmp%d" % os.getpid()
    n = lv.write_implicit_bin(payloads, tmp)
    if not n:
        if os.path.isfile(tmp):
            os.remove(tmp)
        raise RuntimeError("生成失败（结构数为 0）")
    if old is not None and keep_backup:
        bak = im_path + time.strftime(".bak_%Y%m%d_%H%M%S")
        shutil.copy2(im_path, bak)
        log("    备份 %s" % os.path.basename(bak))
    os.replace(tmp, im_path)          # 原子替换，前端不会读到半个文件
    log("    已写入 implicit.bin：%d 结构，%.0f KB -> %.0f KB"
         % (n, (old or 0) / 1024.0, os.path.getsize(im_path) / 1024.0))
    return dict(n=n, bytes=os.path.getsize(im_path), dry_run=False)


def main():
    ap = argparse.ArgumentParser(description="从 centerlines.bin 重出 implicit.bin")
    ap.add_argument('paths', nargs='+')
    ap.add_argument('--all', action='store_true', help='目录下每个子病例都处理')
    ap.add_argument('--dry-run', action='store_true', help='只算不写')
    ap.add_argument('--no-backup', action='store_true', help='不保留旧 implicit.bin')
    args = ap.parse_args()

    paths = args.paths
    if args.all and len(paths) == 1:
        paths = [os.path.join(paths[0], x) for x in sorted(os.listdir(paths[0]))]
    cases = find_cases(paths)
    if not cases:
        print('没找到含 centerlines.bin 的病例目录')
        return 2

    ok = bad = 0
    for c in cases:
        print("\n%s" % os.path.basename(c.rstrip('/\\')))
        try:
            t0 = time.time()
            rebuild(c, dry_run=args.dry_run, keep_backup=not args.no_backup)
            print("    完成 %.1fs" % (time.time() - t0))
            ok += 1
        except Exception as e:
            print("    [ERROR] %s" % e)
            bad += 1
    print("\n共 %d 例：成功 %d，失败 %d%s"
          % (len(cases), ok, bad, '（dry-run）' if args.dry_run else ''))
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
