# -*- coding: utf-8 -*-
"""给历史归档病例补存 DICOM 里的 CT 扫描参数 → archive/<姓名>/CT扫描参数.json

DICOM 原目录大多已从桌面删掉，能自动配上的只有：
  * archive/<姓名>/<姓名>.report.json 里的 input 目录仍然存在且含 DICOM
  * 命令行 --pair "姓名=DICOM目录" 手工指定（病例的 DICOM 被挪了位置时用）

用法（带 pydicom 的解释器直接跑，或让脚本自己退回 Lung3D 的 .venv）：
  python backfill_ct_params.py --dry-run
  python backfill_ct_params.py
  python backfill_ct_params.py --pair "Zhang Cheng Wen=E:\\lung3d_testdata\\DICOM\\26111804\\36330000"
  python backfill_ct_params.py --force     # 已有 CT扫描参数.json 也重写
"""
import argparse
import importlib.util
import json
import os
import re
import sys
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

DEFAULT_PUBLISH_DIR = r"C:\Users\38171\Desktop\lung3d_publish"


def _norm_name(s):
    """比对姓名用：去空白（含全角空格）、转小写。"""
    return re.sub(r"[\s\u3000]+", "", s or "").casefold()


def _name_match(dcm_name, arch_name):
    """DICOM 姓名与归档目录名是否对得上。

    严格相等，或 DICOM 姓名是归档名的一部分（如归档名「XI ZHEN XING(席振兴)」
    ↔ DICOM「席振兴」）。对不上就不能自动配对 —— 桌面上的 S40 这类通用目录名
    被几十个病例共用过，按路径直接配对会把别人的扫描参数挂到错误病例上。
    """
    a, b = _norm_name(dcm_name), _norm_name(arch_name)
    if not a or not b:
        return False
    return a == b or a in b


def load_publish(publish_dir):
    p = Path(publish_dir) / "lung3d_publish.py"
    if not p.is_file():
        sys.exit("找不到发布脚本：%s" % p)
    spec = importlib.util.spec_from_file_location("lung3d_publish", str(p))
    m = importlib.util.module_from_spec(spec)
    sys.modules["lung3d_publish"] = m
    spec.loader.exec_module(m)
    return m


def main():
    ap = argparse.ArgumentParser(description="历史归档病例补存 CT 扫描参数")
    ap.add_argument("--work", default=os.environ.get("LUNG3D_WORK") or r"E:\lung3d_publish",
                    help="工作根目录（含 archive/）")
    ap.add_argument("--publish-dir", default="",
                    help="lung3d_publish.py 所在目录（默认桌面安装目录，找不到则用仓库 publish/）")
    ap.add_argument("--pair", action="append", default=[],
                    help="姓名=DICOM目录，可多次；覆盖 report.json 里的 input")
    ap.add_argument("--force", action="store_true", help="已有 CT扫描参数.json 也重写")
    ap.add_argument("--dry-run", action="store_true", help="只列出能补哪些，不写文件")
    ap.add_argument("--py", default="", help="带 pydicom 的 python（默认 Lung3D 的 .venv）")
    a = ap.parse_args()

    pairs = {}
    for s in a.pair:
        if "=" not in s:
            sys.exit("--pair 格式应为 姓名=DICOM目录：%s" % s)
        k, v = s.split("=", 1)
        pairs[k.strip()] = v.strip()

    pdir = Path(a.publish_dir or DEFAULT_PUBLISH_DIR)
    if not (pdir / "lung3d_publish.py").is_file():
        alt = Path(__file__).resolve().parent.parent / "publish"
        if (alt / "lung3d_publish.py").is_file():
            pdir = alt
    m = load_publish(pdir)
    py = a.py or m.venv_python(m.DEFAULT_LUNG3D)

    work = Path(a.work)
    if not work.is_dir():
        # 仓库布局（<root>/lung3d_git/tools 与 <root>/lung3d_publish 并列）
        alt = Path(__file__).resolve().parent.parent.parent / "lung3d_publish"
        if (alt / "archive").is_dir():
            work = alt
    arch_root = work / "archive"
    if not arch_root.is_dir():
        sys.exit("没有 archive 目录：%s" % arch_root)

    done = skipped = nodcm = failed = 0
    for d in sorted(arch_root.iterdir()):
        if not d.is_dir() or not (d / "发布记录.json").is_file():
            continue
        name = d.name
        out = d / m.CT_PARAMS_FILENAME
        if out.exists() and not a.force:
            skipped += 1
            continue

        cand = pairs.get(name)
        manual = bool(cand)
        if not cand:
            rj = sorted(d.glob("*.report.json"))
            if rj:
                try:
                    cand = json.loads(rj[0].read_text(encoding="utf-8")).get("input", "")
                except Exception:
                    cand = ""
        sd, n = None, 0
        if cand and Path(cand).is_dir():
            sd, n = m.series_dir(cand)
            if not sd or n < 10:
                sd, n = None, 0
        if not sd:
            nodcm += 1
            print("无 DICOM   %-28s | %s" % (name, cand or "(无输入路径)"))
            continue

        # 自动配对必须核对 DICOM 里的患者姓名，防止通用目录名（S40 等）张冠李戴
        info = m.read_patient_info(sd, py) or {}
        dcm_name = (info.get("patient_name") or "").strip()
        if not manual and not _name_match(dcm_name, name):
            nodcm += 1
            print("姓名不符   %-28s | DICOM 里是「%s」，不自动配对（确需配对用 --pair）"
                  % (name, dcm_name or "?"))
            continue
        if manual and dcm_name and not _name_match(dcm_name, name):
            print("注意       %-28s | DICOM 姓名「%s」与归档名不同（按 --pair 强制配对）"
                  % (name, dcm_name))

        if a.dry_run:
            print("将补       %-28s <- %s（%d 个文件）" % (name, sd, n))
            done += 1
            continue

        got = m.save_ct_params(sd, d, py)
        if not got:
            failed += 1
            print("失败       %s" % name)
            continue
        recp = d / "发布记录.json"
        try:
            rec = json.loads(recp.read_text(encoding="utf-8"))
            if rec.get("ct_params") != str(got):
                rec["ct_params"] = str(got)
                recp.write_text(json.dumps(rec, ensure_ascii=False, indent=2),
                                encoding="utf-8")
        except Exception as e:
            print("更新发布记录失败 %s：%s" % (name, e))
        done += 1
        print("已补       %-28s -> %s" % (name, got.name))

    print("")
    print("完成：补 %d，跳过（已有）%d，无 DICOM 可配 %d，失败 %d" % (done, skipped, nodcm, failed))
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
