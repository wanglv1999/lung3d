#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把分卷的 weights.pth.partNN 拼回完整权重，并校验 MD5。

用法：
    python merge_weights.py                 # 合并到同目录 weights.pth
    python merge_weights.py --out D:\\x\\w.pth   # 指定输出
    python merge_weights.py --check-only    # 只校验已有 weights.pth

分卷是无奈之举：Gitee 社区版单文件上限 50MB，原始权重 308MB。
"""
import argparse
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MANIFEST = os.path.join(HERE, "weights.parts.json")


def md5_of(path, chunk=8 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "weights.pth"))
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args()

    if not os.path.exists(MANIFEST):
        sys.exit("找不到 weights.parts.json，请在模型目录下运行")
    with open(MANIFEST, encoding="utf-8") as f:
        info = json.load(f)

    if a.check_only:
        if not os.path.exists(a.out):
            sys.exit("没有 %s 可校验" % a.out)
        got = md5_of(a.out)
        ok = got == info["md5"]
        print("文件 %s\n  大小 %d 字节\n  MD5  %s\n  期望 %s\n  %s"
              % (a.out, os.path.getsize(a.out), got, info["md5"],
                 "OK" if ok else "不一致！"))
        sys.exit(0 if ok else 1)

    parts = info["parts"]
    missing = [p["file"] for p in parts if not os.path.exists(os.path.join(HERE, p["file"]))]
    if missing:
        sys.exit("缺少分卷：" + ", ".join(missing))

    h = hashlib.md5()
    n = 0
    tmp = a.out + ".tmp"
    with open(tmp, "wb") as out:
        for p in parts:
            fp = os.path.join(HERE, p["file"])
            with open(fp, "rb") as f:
                while True:
                    b = f.read(8 << 20)
                    if not b:
                        break
                    out.write(b)
                    h.update(b)
            n += p["size"]
            print("  + %-22s %8.2f MB" % (p["file"], p["size"] / 1048576.0))

    if n != info["total_bytes"]:
        os.remove(tmp)
        sys.exit("合并后大小 %d 与清单 %d 不符" % (n, info["total_bytes"]))
    if h.hexdigest() != info["md5"]:
        os.remove(tmp)
        sys.exit("MD5 不一致（%s != %s），某个分卷可能损坏，请重新拉取"
                 % (h.hexdigest(), info["md5"]))
    os.replace(tmp, a.out)
    print("\n合并完成：%s\n  %.2f MB\n  MD5 %s  (校验通过)"
          % (a.out, n / 1048576.0, h.hexdigest()))


if __name__ == "__main__":
    main()
