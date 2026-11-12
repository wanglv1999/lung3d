#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""骨架连通性体检工具

血管与气管在人体内是**连续的树**，最终 centerlines.bin 若被切成若干互不相接的
分量，说明上游（掩膜分割 / 剪枝 / 骨架提取）出了问题，网页端会表现为「碎块」。

本工具只读、不改任何数据，把每根结构的连通分量数、最大块占比、断口间隙列出来，
方便在重建机上批量体检，或在换算法前后做对比。

用法：
    # 单例
    python lung3d_check_centerlines.py /data/lung3d/cases/20261106_130518_a1dd5d

    # 批量（目录下的每个病例目录，或直接给 centerlines.bin）
    python lung3d_check_centerlines.py /data/lung3d/cases --all

    # 只要结论，退出码非 0 表示存在显著不连通（可接 CI / 巡检脚本）
    python lung3d_check_centerlines.py /data/lung3d/cases --all --quiet

注意：本工具不输出患者姓名等身份信息，只打印病例目录名与几何统计。
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from lung3d_vessels import (  # noqa: E402
    centerline_connectivity, format_connectivity, read_centerlines_bin)

LABELS = {'lung_arteries': '动脉', 'lung_veins': '静脉', 'lung_airways': '气管'}


def find_files(paths):
    out = []
    for p in paths:
        if os.path.isfile(p):
            out.append(p)
        elif os.path.isdir(p):
            direct = os.path.join(p, "centerlines.bin")
            if os.path.isfile(direct):
                out.append(direct)
            else:
                for name in sorted(os.listdir(p)):
                    sub = os.path.join(p, name, "centerlines.bin")
                    if os.path.isfile(sub):
                        out.append(sub)
    return out


def check_one(path, quiet=False):
    case = os.path.basename(os.path.dirname(path)) or os.path.basename(path)
    try:
        data = read_centerlines_bin(path)
    except Exception as e:
        print("  %s  读取失败: %s" % (case, e))
        return dict(case=case, error=str(e), fragmented=False)
    res = dict(case=case, structures={})
    bad = []
    if not quiet:
        print("\n%s  （%s）" % (case, path))
    for key in sorted(data):
        d = data[key]
        conn = centerline_connectivity(d['pos'], d['rad'], d['offs'])
        res['structures'][key] = conn
        name = LABELS.get(key, key)
        if quiet:
            if conn['n_components'] > 1:
                bad.append('%s %d 分量' % (name, conn['n_components']))
        else:
            print("  %-4s %s" % (name, format_connectivity(conn)))
            if conn['n_components'] > 1:
                for c in conn['components'][1:7]:
                    print("        碎块 %5d 点（%.2f%%） 断口 %s mm  从 %s 到 %s"
                          % (c['points'], c['share'] * 100.0,
                             '—' if c['gap_mm'] is None else '%.2f' % c['gap_mm'],
                             c['gap_from'], c['gap_to']))
                if conn['fragmented']:
                    bad.append(name)
    res['fragmented'] = bool(bad)
    if quiet:
        print("%s %s" % (case, "OK" if not bad else "不连通: " + "、".join(bad)))
    elif bad:
        print("  -> 存在显著不连通结构：%s" % "、".join(bad))
    return res


def main():
    ap = argparse.ArgumentParser(description="centerlines.bin 连通性体检")
    ap.add_argument('paths', nargs='+', help='centerlines.bin 或病例目录 / 病例根目录')
    ap.add_argument('--all', action='store_true', help='目录递归一层找病例')
    ap.add_argument('--quiet', action='store_true', help='每个病例只打一行结论')
    ap.add_argument('--json', default='', help='把结果写到 json（含每个断口坐标）')
    args = ap.parse_args()

    files = find_files(args.paths)
    if not files:
        print('没有找到 centerlines.bin')
        return 2
    if not args.all and len(args.paths) == 1 and os.path.isdir(args.paths[0]) \
            and not os.path.isfile(os.path.join(args.paths[0], 'centerlines.bin')):
        print('目录下没有 centerlines.bin；批量体检请加 --all')
        return 2

    results = [check_one(f, args.quiet) for f in files]
    n_bad = sum(1 for r in results if r.get('fragmented'))
    print('\n共 %d 例，显著不连通 %d 例' % (len(results), n_bad))
    if args.json:
        with open(args.json, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print('结果已写入 %s' % args.json)
    return 1 if n_bad else 0


if __name__ == '__main__':
    sys.exit(main())
