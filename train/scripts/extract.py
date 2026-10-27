"""解压 Lung3D 分卷到 cases/，自动跳过 macOS 元数据。"""
import os, sys, time, zipfile
from concurrent.futures import ThreadPoolExecutor

DATA = "E:/lung3d_train/data"
CASES = "E:/lung3d_train/cases"


def extract_one(zp):
    n = 0
    with zipfile.ZipFile(zp) as z:
        members = [m for m in z.infolist()
                   if not m.filename.startswith("__MACOSX")
                   and not os.path.basename(m.filename).startswith("._")
                   and not m.is_dir()]
        for m in members:
            dst = os.path.join(CASES, m.filename)
            if os.path.exists(dst) and os.path.getsize(dst) == m.file_size:
                continue
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with z.open(m) as src, open(dst, "wb") as out:
                out.write(src.read())
            n += 1
    return os.path.basename(zp), n


def main():
    os.makedirs(CASES, exist_ok=True)
    zips = sorted(os.path.join(DATA, f) for f in os.listdir(DATA) if f.endswith(".zip"))
    if not zips:
        sys.exit("没有找到 zip，请先下载")
    print(f"发现 {len(zips)} 个分卷")
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=3) as ex:
        for name, n in ex.map(extract_one, zips):
            print(f"  {name}: 解压 {n} 个文件  ({time.time()-t0:.0f}s)")
    pids = [d for d in os.listdir(CASES) if os.path.isdir(os.path.join(CASES, d))]
    print(f"共 {len(pids)} 例，目录 {CASES}")
    mis = [p for p in pids
           if len([f for f in os.listdir(os.path.join(CASES, p)) if f.endswith(".nii.gz")]) < 6]
    if mis:
        print(f"[WARN] {len(mis)} 例文件不全: {mis[:5]}")
    else:
        print("全部病例 6 个 nii.gz 齐备")


if __name__ == "__main__":
    main()
