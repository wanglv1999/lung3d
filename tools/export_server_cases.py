#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把服务器上现存病例的「网页渲染几何」导出成 STL/OBJ，写回各自的本地归档目录。

背景
----
网页端肺动脉/肺静脉/气管渲染的不是 `mesh/*.glb`，而是 `implicit.bin` 里的
SDF 等值面（中心线胶囊并集 → smooth-min → marching cubes → 减面 → uint16 量化）。
`lung3d_export_implicit.py` 能把它导成 Slicer 直接打开的 STL/OBJ，但那是本地
跑重建时才有的东西；服务器上那些老病例本地没留 implicit.bin，只能从 API 拉。

做三件事
--------
1. GET /api/cases 拿病例列表（需要写凭据：X-API-Token）
2. 逐例 GET /api/implicit/<id> 下 implicit.bin，GET /api/case/<id> 拿结构名
3. 调 lung3d_export_implicit.py 导出到 archive/<患者姓名>/三维模型_SDF等值面/

注意
----
* 服务器不保留 combined.nii.gz / ct.nii.gz，没有参考网格 → 一律 `--no-mask`，
  只出 STL/OBJ + manifest（体积来自网格自身积分，不需要体数据）。
* 同名病例（同一患者重跑过）默认只导最新那一例；要全导加 --all-dups。
* 目标目录已有 manifest.json 就跳过，除非 --force —— 避免把 XX 那种
  手工写过 说明.txt、带全套 Dice 对比的归档冲掉。

用法
----
    python tools/export_server_cases.py --dry-run          # 只看会导哪些
    python tools/export_server_cases.py                    # 全量补齐
    python tools/export_server_cases.py --only "XX"   # 只导一例
    python tools/export_server_cases.py --force --only "XX"
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HOME = Path(os.path.expanduser("~"))
DEFAULT_BASE = os.environ.get("LUNG3D_API", "https://your-domain.example.com")
DEFAULT_TOKEN_FILE = HOME / ".lung3d" / "upload_token"
DEFAULT_LUNG3D = Path(os.environ.get("LUNG3D_HOME")
                      or (Path(os.environ.get("LOCALAPPDATA", HOME / "AppData" / "Local"))
                          / "Programs" / "Lung3D"))
DEFAULT_ARCHIVE = Path(r"E:\lung3d_publish\archive")
DEFAULT_TMP = Path(r"E:\lung3d_publish\_tmp_export")

EXPORT_DIRNAME = "三维模型_SDF等值面"
# 测试病例：名字里带这些词的不往归档里塞模型
DEFAULT_EXCLUDE = r"测试|终测|发布检查|selftest|test"


def safe_name(s):
    s = (s or "").replace("\u3000", " ").replace("\u00a0", " ")
    s = re.sub(r'[\\/:*?"<>|\r\n\t]', "_", s)
    s = re.sub(r"\s+", " ", s).strip(" .")
    return s or "未命名病例"


def human(n):
    n = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return "%.1f %s" % (n, unit)
        n /= 1024


def read_token(explicit=""):
    if explicit:
        return explicit.strip()
    env = (os.environ.get("LUNG3D_WRITE_TOKEN") or "").strip()
    if env:
        return env
    if DEFAULT_TOKEN_FILE.exists():
        return DEFAULT_TOKEN_FILE.read_text(encoding="utf-8").strip()
    return ""


def http_get(url, token="", retries=2, timeout=60):
    last = None
    for i in range(retries + 1):
        req = urllib.request.Request(url)
        if token:
            req.add_header("X-API-Token", token)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (404, 400, 403, 401):
                raise
            last = e
        except Exception as e:                 # 网络抖动重试一次
            last = e
        if i < retries:
            time.sleep(2)
    raise last


def fetch_json(base, path, token):
    return json.loads(http_get(base + path, token).decode("utf-8"))


def download(base, path, dst, token):
    data = http_get(base + path, token, timeout=180)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(data)
    return len(data)


def run_export(py, tool, case_dir, out_dir, formats):
    cmd = [str(py), str(tool), str(case_dir), "-o", str(out_dir),
           "--formats", formats, "--no-mask"]
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    if p.returncode != 0:
        tail = (p.stderr or p.stdout or "").strip().splitlines()[-4:]
        return False, time.time() - t0, "；".join(tail)
    man = out_dir / "manifest.json"
    if not man.exists():
        return False, time.time() - t0, "没有生成 manifest.json"
    return True, time.time() - t0, ""


def main():
    ap = argparse.ArgumentParser(description="把服务器病例的 implicit 等值面导回本地归档")
    ap.add_argument("--base", default=DEFAULT_BASE, help="后端地址")
    ap.add_argument("--token", default="", help="写凭据（默认读 ~/.lung3d/upload_token）")
    ap.add_argument("--archive", default=str(DEFAULT_ARCHIVE), help="归档根目录")
    ap.add_argument("--tmp", default=str(DEFAULT_TMP), help="临时下载目录")
    ap.add_argument("--lung3d", default=str(DEFAULT_LUNG3D), help="Lung3D 安装目录")
    ap.add_argument("--formats", default="stl,obj", help="导出格式，默认 stl,obj")
    ap.add_argument("--only", default="", help="只处理名字里含这个子串的病例")
    ap.add_argument("--exclude", default=DEFAULT_EXCLUDE, help="名字命中这个正则就跳过")
    ap.add_argument("--all-dups", action="store_true", help="同名病例每一例都导（默认只导最新）")
    ap.add_argument("--force", action="store_true", help="目标已有 manifest 也重导")
    ap.add_argument("--keep-temp", action="store_true", help="保留下载的 implicit.bin")
    ap.add_argument("--dry-run", action="store_true", help="只打印计划，不下载不导出")
    a = ap.parse_args()

    base = a.base.rstrip("/")
    token = read_token(a.token)
    if not token:
        sys.exit("没有写凭据：--token、环境变量 LUNG3D_WRITE_TOKEN、%s 三选一"
                 % DEFAULT_TOKEN_FILE)

    arch_root = Path(a.archive)
    tmp_root = Path(a.tmp)
    lung3d = Path(a.lung3d)
    tool = lung3d / "lung3d_export_implicit.py"
    py = lung3d / ".venv" / "Scripts" / "python.exe"
    if not tool.is_file():
        sys.exit("找不到导出脚本：%s" % tool)
    if not py.is_file():
        py = Path(sys.executable)

    print("后端：%s" % base)
    print("归档：%s" % arch_root)
    cases = fetch_json(base, "/api/cases", token)
    print("服务器病例：%d 例" % len(cases))
    if not cases:
        return 0

    excl = re.compile(a.exclude) if a.exclude else None
    # 同名只留最新（created 是 report.json 的 mtime）
    by_name = {}
    for c in cases:
        name = (c.get("name") or "").strip() or c.get("case_id")
        by_name.setdefault(name, []).append(c)
    picked = []
    for name, group in by_name.items():
        group.sort(key=lambda x: x.get("created") or 0, reverse=True)
        picked.append((name, group[0], group[1:]))

    rows, ok_n, skip_n, fail_n = [], 0, 0, 0
    for name, case, dups in sorted(picked):
        cid = case["case_id"]
        if a.only and a.only.lower() not in name.lower() and a.only not in cid:
            continue
        if excl and excl.search(name):
            print("跳过（测试病例）：%s" % name)
            skip_n += 1
            continue
        arch = arch_root / safe_name(name)
        out = arch / EXPORT_DIRNAME
        if (out / "manifest.json").exists() and not a.force:
            print("跳过（已导出）：%-16s %s" % (name, out))
            skip_n += 1
            continue
        note = ""
        if not arch.exists():
            note = "（新建归档目录）"
        print("\n=== %s  [%s]%s" % (name, cid, note))
        for d in dups:
            print("    同名旧例 %s 不导（created %s）"
                  % (d["case_id"], time.strftime("%Y-%m-%d %H:%M",
                                                 time.localtime(d.get("created") or 0))))
        if a.dry_run:
            print("    --dry-run：将导出到 %s" % out)
            rows.append((name, cid, "计划", 0, 0))
            continue

        work = tmp_root / cid
        try:
            info = fetch_json(base, "/api/case/%s" % cid, token)
            imp_path = work / "upload" / "refined" / "implicit.bin"
            nbytes = download(base, "/api/implicit/%s" % cid, imp_path, token)
            # 让导出脚本拿到中文结构名（它读 refined/labels.json 或上一级的）
            labels = {"structures": [
                {"key": s.get("key"), "name": s.get("name"), "role": s.get("role")}
                for s in (info.get("structures") or []) if s.get("key")]}
            (imp_path.parent / "labels.json").write_text(
                json.dumps(labels, ensure_ascii=False, indent=2), encoding="utf-8")
            print("    implicit.bin %s，结构 %d 个"
                  % (human(nbytes), len(labels["structures"])))
            ok, secs, err = run_export(py, tool, work, out, a.formats)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                print("    跳过：服务器上没有 implicit.bin（老病例或非血管结构）")
                skip_n += 1
                rows.append((name, cid, "无 implicit", 0, 0))
                continue
            ok, secs, err = False, 0, "HTTP %s" % e.code
        except Exception as e:
            ok, secs, err = False, 0, "%s: %s" % (type(e).__name__, e)
        finally:
            if not a.keep_temp:
                shutil.rmtree(work, ignore_errors=True)

        if ok:
            man = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
            tris = sum(int(s.get("n_tris") or 0) for s in man.get("structures") or [])
            vol = sum(float(s.get("volume_cm3") or 0) for s in man.get("structures") or [])
            print("    完成 %d 个结构 / %d 三角 / %.2f cm³（%.1fs）→ %s"
                  % (len(man.get("structures") or []), tris, vol, secs, out))
            ok_n += 1
            rows.append((name, cid, "OK", len(man.get("structures") or []), secs))
        else:
            print("    失败：%s" % err)
            fail_n += 1
            rows.append((name, cid, "失败", 0, secs))

    if not a.keep_temp:
        shutil.rmtree(tmp_root, ignore_errors=True)

    print("\n=== 汇总 ===")
    for name, cid, state, n, secs in rows:
        print("  %-16s %-32s %-10s %s" % (name, cid, state,
                                          ("%d 结构 %.0fs" % (n, secs)) if n else ""))
    print("成功 %d，跳过 %d，失败 %d" % (ok_n, skip_n, fail_n))
    return 1 if fail_n else 0


if __name__ == "__main__":
    sys.exit(main())
