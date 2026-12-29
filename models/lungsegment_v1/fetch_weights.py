#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""下载 lungsegment_v1 的权重分卷（GitHub 镜像专用）。

GitHub 镜像仓库不保存 308MB 的权重，7 个分卷放在 Release 附件里：
    https://github.com/wanglv1999/lung3d/releases/tag/models-lungsegment-v1

用法（任意目录执行均可，文件会落到本脚本所在目录）：
    python models/lungsegment_v1/fetch_weights.py           # 下载 7 卷并校验 MD5
    python models/lungsegment_v1/fetch_weights.py --merge   # 下载后顺便合并出 weights.pth
    python models/lungsegment_v1/fetch_weights.py --force   # 忽略已存在的文件，全部重下

已存在且 MD5 正确的分卷会自动跳过，可重复执行；下载中断后重跑会续传式重下该卷。

许可：下载得到的权重仅免费授权学术研究、教学与个人学习使用，商业使用需另行取得
授权，详见同目录 WEIGHTS_LICENSE.md。
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
MANIFEST = os.path.join(HERE, "weights.parts.json")
RELEASE_TAG = "models-lungsegment-v1"
BASE_URL = "https://github.com/wanglv1999/lung3d/releases/download/" + RELEASE_TAG


def md5_of(path, chunk=8 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def download(url, dst, expect_size):
    """下到 .tmp 再改名，带进度显示。"""
    tmp = dst + ".tmp"
    req = urllib.request.Request(url, headers={"User-Agent": "lung3d-fetch-weights"})
    t0 = time.time()
    got = 0
    with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or expect_size)
        while True:
            b = r.read(8 << 20)
            if not b:
                break
            f.write(b)
            got += len(b)
            el = max(time.time() - t0, 0.001)
            sys.stdout.write("\r    %5.1f / %5.1f MB  %5.1f MB/s"
                             % (got / 1048576.0, total / 1048576.0, got / 1048576.0 / el))
            sys.stdout.flush()
    sys.stdout.write("\n")
    if got != expect_size:
        os.remove(tmp)
        sys.exit("下载大小不符：%s 得到 %d 字节，期望 %d" % (url, got, expect_size))
    os.replace(tmp, dst)


def main():
    ap = argparse.ArgumentParser(description="下载 lungsegment_v1 权重分卷")
    ap.add_argument("--merge", action="store_true", help="下载后调用 merge_weights.py 合并成 weights.pth")
    ap.add_argument("--force", action="store_true", help="已存在的分卷也重新下载")
    a = ap.parse_args()

    if not os.path.exists(MANIFEST):
        sys.exit("找不到 %s，请在完整的仓库里运行本脚本" % MANIFEST)
    with open(MANIFEST, encoding="utf-8") as f:
        info = json.load(f)

    parts = info["parts"]
    print("从 %s 下载 %d 个分卷（共 %.1f MB）" % (BASE_URL, len(parts), info["total_bytes"] / 1048576.0))
    print("许可提示：本权重仅免费授权学术研究、教学与个人学习使用，商业使用需另行取得授权，")
    print("          详见 models/lungsegment_v1/WEIGHTS_LICENSE.md（代码为 MulanPSL-2.0，权重不适用）。")
    for p in parts:
        dst = os.path.join(HERE, p["file"])
        url = BASE_URL + "/" + p["file"]
        if not a.force and os.path.exists(dst) and os.path.getsize(dst) == p["size"] \
                and md5_of(dst) == p["md5"]:
            print("  = %-22s 已存在且 MD5 正确，跳过" % p["file"])
            continue
        print("  > %-22s %.2f MB" % (p["file"], p["size"] / 1048576.0))
        download(url, dst, p["size"])
        got = md5_of(dst)
        if got != p["md5"]:
            os.remove(dst)
            sys.exit("MD5 校验失败：%s 得到 %s，期望 %s（已删除，请重跑）" % (p["file"], got, p["md5"]))
        print("    OK  md5 %s" % got)

    print("\n全部 %d 卷就绪（%s）" % (len(parts), HERE))
    if a.merge:
        print("合并权重 ...")
        subprocess.check_call([sys.executable, os.path.join(HERE, "merge_weights.py")])
    else:
        print("下一步：python models/lungsegment_v1/merge_weights.py   （或加 --merge 重跑本脚本）")


if __name__ == "__main__":
    main()
