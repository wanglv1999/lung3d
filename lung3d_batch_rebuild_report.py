#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""批量重出存量病例 implicit.bin，并输出前后统计（供上线归档用）

只读 centerlines.bin，只写 implicit.bin；每例先备份再原子替换。
每例统计：三角数、体积、连通分量数、最大块顶点数、显著碎块数（>=40 顶点）。
结果写 JSONL（每例一行）+ 屏幕表格。

用法：
    python lung3d_batch_rebuild_report.py /data/lung3d/cases \
        --out /data/lung3d/rebuild_20261112.jsonl [--skip CASE ...] [--dry-run]
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import lung3d_vessels as lv  # noqa: E402

LIMITS = {"lung_arteries": 40000, "lung_veins": 40000, "lung_airways": 24000}
KEYS = ("lung_arteries", "lung_veins", "lung_airways")


def mesh_stats(verts, faces, min_verts=40):
    """三角数 / 体积(cm3) / 顶点连通分量 / 最大块顶点数 / 显著碎块数"""
    n = len(verts)
    if n == 0 or len(faces) == 0:
        return dict(n_tris=0, vol_cm3=0.0, n_parts=0, max_part=0, parts_ge_min=0)
    f = np.asarray(faces, np.int64)
    e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    g = coo_matrix((np.ones(len(e), np.int8), (e[:, 0], e[:, 1])), shape=(n, n))
    _, lab = connected_components(g, directed=False)
    cnt = np.bincount(lab)
    v0, v1, v2 = verts[f[:, 0]], verts[f[:, 1]], verts[f[:, 2]]
    vol = float(np.einsum('ij,ij->i', v0, np.cross(v1, v2)).sum() / 6.0)
    return dict(n_tris=int(len(f)), vol_cm3=round(vol / 1000.0, 2),
                n_parts=int(cnt.size), max_part=int(cnt.max()),
                parts_ge_min=int((cnt >= min_verts).sum()))


def read_old(path):
    if not os.path.isfile(path):
        return {}
    try:
        data = lv.read_implicit_bin(path)
    except Exception:
        return {}
    out = {}
    for k, d in data.items():
        out[k] = mesh_stats(d["verts"], d["tris"])
        if os.path.getsize(path):
            out[k]["file_kb"] = round(os.path.getsize(path) / 1024.0, 0)
    return out


def new_payload(case_dir):
    src = lv.read_centerlines_bin(os.path.join(case_dir, "centerlines.bin"))
    payloads, stats = {}, {}
    for key, d in src.items():
        pl = lv.implicit_mesh_payload(d["pos"], d["rad"], d["offs"],
                                      max_faces=LIMITS.get(key, 60000),
                                      log=lambda s: None)
        payloads[key] = pl
        v = pl["lo"][None, :] + pl["verts"].astype(np.float64) / 65535.0 * pl["ext"][None, :]
        st = mesh_stats(v, pl["tris"])
        conn = pl.get("connectivity") or {}
        st["conn_parts"] = conn.get("n_components", -1)
        stats[key] = st
    return payloads, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out", default="/tmp/rebuild_report.jsonl")
    ap.add_argument("--skip", nargs="*", default=[])
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if os.path.isfile(os.path.join(args.root, "centerlines.bin")):
        cases = [args.root]
    else:
        cases = [os.path.join(args.root, x) for x in sorted(os.listdir(args.root))]
        cases = [c for c in cases if os.path.isdir(c)
                 and os.path.isfile(os.path.join(c, "centerlines.bin"))]
    cases = [c for c in cases if os.path.basename(c) not in set(args.skip)]

    print("待处理 %d 例%s" % (len(cases), "（dry-run）" if args.dry_run else ""), flush=True)
    t_all = time.time()
    with open(args.out, "a", encoding="utf-8") as fp:
        for i, c in enumerate(cases, 1):
            name = os.path.basename(c)
            im = os.path.join(c, "implicit.bin")
            rec = dict(case=name, ts=time.strftime("%Y-%m-%d %H:%M:%S"))
            t0 = time.time()
            try:
                rec["before"] = read_old(im)
                rec["before_kb"] = round(os.path.getsize(im) / 1024.0, 0) if os.path.isfile(im) else 0
                payloads, stats = new_payload(c)
                rec["after"] = stats
                if not args.dry_run:
                    tmp = im + ".tmp%d" % os.getpid()
                    n = lv.write_implicit_bin(payloads, tmp)
                    if not n:
                        os.remove(tmp)
                        raise RuntimeError("生成失败（结构数为 0）")
                    if os.path.isfile(im):
                        bak = im + time.strftime(".bak_%Y%m%d_%H%M%S")
                        import shutil
                        shutil.copy2(im, bak)
                    os.replace(tmp, im)
                    rec["after_kb"] = round(os.path.getsize(im) / 1024.0, 0)
                rec["ok"] = True
            except Exception as e:
                rec["ok"] = False
                rec["error"] = "%s: %s" % (type(e).__name__, e)
            rec["sec"] = round(time.time() - t0, 1)
            fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fp.flush()

            parts = []
            for k in KEYS:
                b = rec.get("before", {}).get(k) or {}
                a = rec.get("after", {}).get(k) or {}
                if not a:
                    continue
                parts.append("%s %d块/%d→%d %s" % (
                    k.replace("lung_", ""), a.get("n_tris", 0),
                    b.get("n_parts", -1), a.get("n_parts", -1),
                    "%.1fcm3" % a.get("vol_cm3", 0)))
            print("[%2d/%d] %-24s %5.1fs %s %s" % (
                i, len(cases), name, rec["sec"], "OK " if rec["ok"] else "ERR",
                " | ".join(parts) if rec["ok"] else rec.get("error", "")), flush=True)

    print("\n总耗时 %.1f 分钟，报告 %s" % ((time.time() - t_all) / 60.0, args.out), flush=True)


if __name__ == "__main__":
    main()
