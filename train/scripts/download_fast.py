"""Lung3D 多线程分块下载器。

Zenodo 单连接约 25KB/s，但多连接可叠加到 100KB/s 左右。
按 4MB 分块并发拉取，块级断点续传，全部完成后合并并校验 md5。
"""
import hashlib, os, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

BASE = "https://zenodo.org/api/records/20114109/files"
DEST = "E:/lung3d_train/data"
CHUNK = 4 * 1024 * 1024
THREADS = 12

FILES = [
    ("lung3d_00002_00333.zip", "fdd2f2c9033a4dd6a3a964c5a075cfc3"),
    ("lung3d_00334_00841.zip", "a8ae808d588a10ed990bc0b1d9433278"),
    ("lung3d_00844_01292.zip", "9476b9cc327267be3ab4ac7ef3137043"),
    ("lung3d_01295_01637.zip", "25373989ae763c3f66f8f3f8856f7def"),
    ("lung3d_01638_01994.zip", "0fc21309f5541dad6ff9f73a2ae1ae0a"),
]


def total_size(fname):
    r = requests.head(f"{BASE}/{fname}/content", allow_redirects=True, timeout=60)
    return int(r.headers["content-length"])


def get_chunk(url, idx, start, end, path):
    if os.path.exists(path) and os.path.getsize(path) == end - start + 1:
        return idx, 0
    for attempt in range(8):
        try:
            r = requests.get(url, headers={"Range": f"bytes={start}-{end}"},
                             stream=True, timeout=120)
            if r.status_code not in (206, 200):
                raise IOError(f"HTTP {r.status_code}")
            got = 0
            with open(path, "wb") as f:
                for blk in r.iter_content(262144):
                    f.write(blk)
                    got += len(blk)
            if got == end - start + 1:
                return idx, got
        except Exception:
            time.sleep(2 + attempt * 2)
    raise IOError(f"块 {idx} 下载失败")


def fetch(fname, md5_want):
    url = f"{BASE}/{fname}/content"
    final = os.path.join(DEST, fname)
    if os.path.exists(final):
        h = hashlib.md5()
        with open(final, "rb") as f:
            for b in iter(lambda: f.read(1 << 20), b""):
                h.update(b)
        if h.hexdigest() == md5_want:
            print(f"[跳过] {fname} 已完整")
            return True
        os.remove(final)

    size = total_size(fname)
    n = (size + CHUNK - 1) // CHUNK
    cdir = os.path.join(DEST, fname + ".parts")
    os.makedirs(cdir, exist_ok=True)
    print(f"[开始] {fname}  {size/1048576:.0f} MB  {n} 块  {THREADS} 线程")

    t0 = time.time()
    done = 0
    with ThreadPoolExecutor(max_workers=THREADS) as ex:
        futs = []
        for i in range(n):
            s = i * CHUNK
            e = min(s + CHUNK - 1, size - 1)
            futs.append(ex.submit(get_chunk, url, i, s, e,
                                  os.path.join(cdir, f"{i:05d}.part")))
        for k, f in enumerate(as_completed(futs), 1):
            done += f.result()[1]
            if k % 10 == 0 or k == n:
                el = time.time() - t0
                rate = done / el / 1024 if el > 0 else 0
                eta = (size - done) / (done / el) if done > 0 else 0
                print(f"   {k}/{n}  {done/1048576:.0f}/{size/1048576:.0f} MB  "
                      f"{rate:.0f} KB/s  剩余 {eta/60:.0f} 分钟", flush=True)

    with open(final, "wb") as out:
        for i in range(n):
            with open(os.path.join(cdir, f"{i:05d}.part"), "rb") as f:
                for b in iter(lambda: f.read(1 << 20), b""):
                    out.write(b)
    h = hashlib.md5()
    with open(final, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    ok = h.hexdigest() == md5_want
    print(f"[{'OK' if ok else 'MD5失败'}] {fname}  {os.path.getsize(final)/1048576:.0f} MB  "
          f"耗时 {(time.time()-t0)/60:.1f} 分钟")
    if ok:
        pass  # 保留 parts 目录：批量删除会触发主机的文件删除保护，空间充足无需清理
    return ok


if __name__ == "__main__":
    os.makedirs(DEST, exist_ok=True)
    only = sys.argv[1] if len(sys.argv) > 1 else None
    for fname, md5 in FILES:
        if only and only not in fname:
            continue
        try:
            fetch(fname, md5)
        except Exception as e:
            print(f"[失败] {fname}: {e}")
    print("=== 全部结束 ===")
    for fname, _ in FILES:
        p = os.path.join(DEST, fname)
        if os.path.exists(p):
            print(f"  {fname}  {os.path.getsize(p)/1048576:.0f} MB")
