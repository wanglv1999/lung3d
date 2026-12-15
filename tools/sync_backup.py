#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把 Lung3D 工作目录的改动同步到 Gitee 备份仓库。

用法（双击桌面 bat，或命令行）：
    python sync_backup.py            # 同步 + 提交 + 推送
    python sync_backup.py --no-push  # 只同步 + 提交，先不推
    python sync_backup.py --force    # 忽略防回退检查（确知桌面副本更新时）

做三件事：
  1. 按白名单把源码/文档拷到备份仓库（排除 venv、权重、产物、备份文件）
  2. 对副本做脱敏（患者姓名、病案号、服务器 IP/域名、AppID、本机用户名）
  3. git add -A → 有变化就提交 → 推送到 Gitee

注意：只改备份仓库里的副本，工作目录的文件一个字节都不动。
"""
from __future__ import annotations

import ipaddress
import json
import os
import subprocess
import sys
import re
import shutil
from datetime import datetime
from pathlib import Path

# 路径一律从环境变量/用户目录推导，不写字面用户名：这份脚本自己也可能被
# 拷进仓库或交付包（2026-11-24 加）。
_HOME = Path(os.path.expanduser("~"))
_LOCALAPPDATA = Path(os.environ.get("LOCALAPPDATA") or (_HOME / "AppData" / "Local"))
SRC = _LOCALAPPDATA / "Programs" / "Lung3D"
PUBLISH_SRC = _HOME / "Desktop" / "lung3d_publish"
DST = Path(r"E:\lung3d_git")
# 归档目录：子目录名就是患者姓名，用来动态生成脱敏名单
ARCHIVE = Path(r"E:\lung3d_publish\archive")

# 根级直接拷贝的文件
ROOT_FILES = [
    "lung3d_api.py", "lung3d_mesh_vtk.py", "lung3d_ggo.py",
    "lung3d_lobes.py", "lung3d_pack_data.py", "lung3d_recolor.py",
    "lung3d_reconstruct.py", "lung3d_vessels.py", "lung3d_segments.py",
    # 2026-11-16 补：这三份一直在用但从没进白名单，导致仓库靠手工提交，
    # 也就绕过了脱敏（患者姓名就是这么漏出去的）
    "lung3d_lesions.py", "lung3d_mask_repair.py", "lung3d_platform.py",
    # 2026-12-14：Qt 程序（viewer3d.py / lung3d_gui.py）已移入 legacy/，
    # 不再作为根文件同步；legacy/ 走 TREE_DIRS 整目录备份。
    "make_label_desc.py",
    "requirements.txt", "requirements-web.txt", "Dockerfile", ".dockerignore",
    "wx_config.example.json", "README.md", "INSTALL.md",
    "run_lung3d.bat", "run_web.bat",
    # 2026-11-17：双卡批量并行入口
    "run_batch_parallel.py", "run_batch_parallel.bat",
    # 2026-11-18：多进程并行执行器 + 网格导出拆出（不再依赖 reconstruct 的 torch 导入）
    "lung3d_parallel.py", "lung3d_mesh_export.py",
    # 2026-11-18：肺叶分割丢到第二张卡并行时用的子进程入口
    "lung3d_ts_worker.py",
    # 2026-12-01：implicit.bin → STL/OBJ 导出（发布脚本上传成功后自动调）
    "lung3d_export_implicit.py",
    "view_in_slicer.bat", "fix_pyvenv.bat",
    # 2026-12-11：桌面端去 Qt（方案 C）—— Web 控制台 + 本地 Web 查看器
    "lung3d_console.py", "lung3d_console_worker.py", "lung3d_local_view.py",
    "run_console.bat", "run_viewer_web.bat", "MIGRATION_TO_WEB.md", "UBUNTU_REBUILD.md",
    # 2026-12-15：Linux 启动脚本 + 换行属性（编辑器/克隆不一致时不致 CRLF 弄坏 .sh）
    ".gitattributes", "run_console.sh", "run_viewer_web.sh", "run_lung3d.sh", "run_web.sh",
]
# 整目录拷贝
TREE_DIRS = ["web", "miniprogram", "localui", "legacy"]
# 以仓库为准、不从桌面拷的文件（桌面副本落后于仓库，拷过去就是回退）
NO_COPY_FROM_SRC = {
    "Dockerfile",        # 仓库版要把 vessels/mesh_vtk 一起 COPY 进镜像（审查 F10）
    "publish/README.md",  # 仓库版示例里的真实 case_id 已脱敏
}
# monai_nodule 只拷代码，跳过 models 权重
MONAI_SUB = ["configs", "docs", "scripts"]
MONAI_FILES = ["LICENSE", ".gitattributes"]
DEPLOY_FILES = ["README.md", "build_push.bat", "build_push.ps1",
                "package_code.ps1", "push_dockerhub.ps1"]
PUBLISH_FILES = ["lung3d_publish.py", "lung3d_publish.bat", "README.md",
                 "_make_fake_nii.py", "_selftest_viewkey.py"]
# 运维小工具：脚本在工作目录的 tools/ 下（发布脚本本身在桌面，工作目录在 E:）
TOOLS_SRC = ARCHIVE.parent / "tools"
TOOLS_FILES = ["sync_backup.py", "export_server_cases.py"]
# 胸廓重建独立软件：只同步源码与说明，产物目录（output/archive/seg_totalseg）一律不拷
CHEST_SRC = Path(r"E:\lung3d_chest")
CHEST_FILES = ["chest_reconstruct.py", "chest_publish.py", "chest_publish.bat",
               "README.md"]

TEXT_EXTS = {".py", ".md", ".js", ".json", ".html", ".css", ".bat", ".ps1",
             ".sh", ".txt", ".yml", ".yaml"}

# 脱敏规则（长串在前，避免子串残留）
#
# 2026-11-24 改：这份脚本会随交付包流动、也可能被拷进仓库，所以**不能**再在
# 源码里写真实姓名/病案号/域名/IP/AppID/用户名。真实词表放用户目录：
#     ~/.lung3d/mask_rules.json      {"rules": [["真实串", "替换串"], ...]}
# 这里只保留不含个人信息的通用规则；另外用正则兜底三类高确定性目标：
# 公网 IPv4、微信小程序 AppID、Windows 本机用户目录。患者姓名继续由
# collect_patient_names() 从归档目录名自动收集，新增患者无需改脚本。
_GENERIC_MASK_RULES = [
    ("肺结节患者CT数据", "CT数据"),
    ("id_ed25519_lighthouse", "id_ed25519"),
]

USER_RULES_PATH = _HOME / ".lung3d" / "mask_rules.json"

# 用户目录：只替换用户名、保留原有分隔符（C:\Users\USERNAME → C:\Users\USERNAME
# 早期版本整个前缀改写成 "X:/Users/USERNAME"，会把 C:\Users\USERNAME\AppData 变成
# C:/Users/USERNAME\AppData 这种混合分隔符，在 .bat/.ps1 里很别扭。
_RE_WIN_USER = re.compile(r"([A-Za-z]:[\\/]+Users[\\/]+)([^\\/\s\"'<>|%]+)")
_RE_WX_APPID = re.compile(r"\bwx[0-9a-f]{16}\b")
# IPv4：
#   * 左侧排除数字/点，避免从 a.b.c.d.e 里截一段；
#   * 左侧排除版本运算符 = < > ~ v，否则 pip 依赖里的 tensorboardx==2.6.2.2
#     会被当成公网 IP 打成 YOUR_SERVER_IP（2026-11-24 实际踩到）；
#   * 右侧排除数字/点，避免长串里截断。
# 真正的服务器 IP 由 ~/.lung3d/mask_rules.json 的显式规则兜底，不依赖这条正则。
_RE_IPV4 = re.compile(r"(?<![\d.=<>~vV])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])")


def load_user_rules():
    """读用户目录里的真实脱敏词表。缺失不算失败：姓名靠归档自动收集、
    IP/AppID/用户目录靠正则兜底，但会提示一声，免得病案号这类只靠词表的项漏掉。"""
    if not USER_RULES_PATH.is_file():
        print("  ! 未找到 %s" % USER_RULES_PATH)
        print("    姓名由归档目录自动收集、公网 IP/AppID/用户目录由正则兜底；")
        print("    病案号等只靠词表的项会漏。建法见 tools/mask_rules.example.json")
        return []
    try:
        obj = json.loads(USER_RULES_PATH.read_text(encoding="utf-8"))
    except Exception as e:
        print("  ! 读取 %s 失败：%s（本次跳过该词表）" % (USER_RULES_PATH, e))
        return []
    out = []
    for it in (obj.get("rules") or []):
        if isinstance(it, (list, tuple)) and len(it) == 2 and str(it[0]).strip():
            out.append((str(it[0]), str(it[1])))
    return out


def _mask_ip(m):
    ip = m.group(0)
    try:
        # 只动公网地址：127.0.0.1 / 0.0.0.0 / 192.168.x.x 是代码里的本地地址，
        # 替换掉会直接把配置写坏。
        if ipaddress.ip_address(ip).is_global:
            return "YOUR_SERVER_IP"
    except ValueError:
        pass
    return ip


def regex_mask(s):
    """正则兜底：词表再全也可能漏条目，这三类特征足够确定。"""
    s = _RE_IPV4.sub(_mask_ip, s)
    s = _RE_WX_APPID.sub("wxYOUR_APPID_HERE", s)
    # C:\Users\USERNAME / C:/Users/USERNAME -> 同分隔符的 C:\Users\USERNAME / C:/Users/USERNAME
    s = _RE_WIN_USER.sub(lambda m: m.group(1) + "USERNAME", s)
    return s

# 归档目录里不该当成患者姓名的子目录
_NON_NAME_DIRS = {"_shots", "_selftest", "tools", "out", "tmp"}


def collect_patient_names():
    """从 archive/<患者姓名>/ 收集姓名，供自动脱敏。

    目录名形如「张三　12345678」「ZHANG San」「李四.bak_20261025」，
    统一裁剪成纯姓名。任何一个姓名字段变化（新增患者）都会自动纳入，
    不需要回来改脚本。
    """
    names = set()
    if not ARCHIVE.is_dir():
        return names
    for d in ARCHIVE.iterdir():
        if not d.is_dir():
            continue
        n = re.sub(r"\.bak_\d.*$", "", d.name)      # 去掉备份后缀
        # 目录名形如「张三　12345678」或「ZHANG San」：
        # 只丢掉末尾的纯数字编号，名字本身（含英文名的空格）整段保留
        parts = [x for x in re.split(r"[\u3000\s]+", n.strip()) if x]
        if len(parts) > 1 and parts[-1].isdigit():
            parts = parts[:-1]
        n = " ".join(parts).strip(" _-")
        if len(n) < 2 or n in _NON_NAME_DIRS:
            continue
        if n.isdigit():                              # 纯数字多半是编号不是姓名
            continue
        names.add(n)
    return names


def build_mask_rules():
    """通用规则 + 用户词表 + 动态患者姓名（长串优先，避免「张三」把「张三丰」截断）。"""
    rules = list(_GENERIC_MASK_RULES) + load_user_rules()
    known = {a for a, _ in rules}
    for n in collect_patient_names():
        if n not in known:
            rules.append((n, "XX"))
            known.add(n)
    rules.sort(key=lambda kv: -len(kv[0]))
    return rules


# 防回退标记（2026-11-16 加）
# 桌面安装目录里的部分文件是**更早的快照**：11-13 的安全加固、F06 滑窗共用实现、
# 逐病灶结节等都直接改在服务器/仓库侧，没有回灌到桌面副本。若按白名单无脑覆盖，
# 一次同步就会把这些改动全部冲掉（api.py 少 346 行、web/app.js 少 81 行）。
# 规则：仓库副本里出现了桌面副本没有的功能标记 → 判定桌面副本更旧，保留仓库版本。
STALE_MARKERS = [
    "require_write",          # 写接口鉴权（2026-11-13）
    "require_admin",          # 病例清单/存储鉴权（2026-11-13）
    "resolve_write_token",    # 发布脚本带写凭据
    "caseVersion",            # 前端按病例版本重建，释放旧资源
    "window_weights_3d",      # 滑窗/重采样共用 grid_utils（F06）
    "vessel_rmax",            # 界面直径门槛与 rmax 联动
    "lesion_masks",           # 逐病灶结节：每病灶一个标签（2026-11-16）
    "EXTRA_STRUCTURE_LABELS", # 动态结构名登记
    "CASE_ID",                # 文档示例里真实 case_id 已脱敏
    # 前端 2026-11-24 起的限流重试/繁忙文案。桌面 web/ 从来没跟过这次改动，
    # 2026-12-01 同步就把这段冲掉过一次 —— 有它就别让桌面覆盖整目录。
    "fetchRetry",
]


def _read_text(p):
    try:
        return p.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def stale_markers(src, dst):
    """返回「仓库副本有、桌面副本没有」的功能标记；非空表示桌面副本更旧。"""
    if not dst.is_file():
        return []
    a, b = _read_text(src), _read_text(dst)
    return [m for m in STALE_MARKERS if m in b and m not in a]


ABOUT_BLOCK = """> **关于本仓库**：这是一个**已脱敏的备份副本**。所有患者姓名、病案号、生产服务器
> IP 与域名、微信 AppID、本机用户目录路径均已替换为占位符（`XX` / `Patient A` /
> `YOUR_SERVER_IP` / `your-domain.example.com` / `wxYOUR_APPID_HERE` / `USERNAME`）。
> 仓库中**不包含**任何 DICOM 影像、重建产物与 `.env` 密钥文件。
> 18 肺段模型权重包含在内，但受 Gitee 单文件 50MB 限制做成了 **7 个分卷**，
> 位于 `models/lungsegment_v1/`，拼回方法见该目录的 `README.md`（附 MD5 校验）。
> 训练与推理代码在 `train/`。
> 直接克隆后需自行填写配置才能真正跑起来，见 `server/.env.example`。
> **新电脑部署请先读 [`INSTALL.md`](INSTALL.md)**——只 clone 代码缺 8.5 GB 依赖与权重，跑不起来。

## 目录结构
"""

TREE_PATCH = (
    "├── deploy/                   # 云托管/镜像部署脚本\n"
    "├── publish/                  # 一键发布工具（重建 → 改名 → 上传 → 出二维码）\n"
    "└── server/                   # 服务器部署：docker-compose / .env 模板 / 病例备份脚本\n"
)


def patch_readme():
    """给备份仓库的 README 打两处补丁（幂等）。

    源目录的 README 是给"本地程序"写的，不了解备份仓库多出来的 publish/ 与
    server/，也不该写"这是脱敏副本"这种只对备份成立的话。每次同步后由这里补上，
    这样源 README 保持原样，不会被反复覆盖搞乱。
    """
    p = DST / "README.md"
    if not p.is_file():
        return False
    s = p.read_text(encoding="utf-8")
    o = s

    # 1) 顶部加"关于本仓库"说明
    if "关于本仓库" not in s:
        anchor = "## 目录结构\n"
        if anchor in s:
            s = s.replace(anchor, ABOUT_BLOCK, 1)

    # 2) 目录树补上 publish/ 与 server/（源 README 里最后一行是 web_output/）
    if "├── publish/" not in s:
        for old in ("└── web_output/               # Web 后端运行时病例输出（示例）\n",
                    "└── web_output/\n"):
            if old in s:
                s = s.replace(old, TREE_PATCH, 1)
                break

    if s != o:
        p.write_text(s, encoding="utf-8")
        return True
    return False


def copy_tree(force=False):
    if not SRC.is_dir():
        sys.exit("源目录不存在：%s" % SRC)
    missing = []
    for name in ROOT_FILES:
        p, t = SRC / name, DST / name
        if not p.is_file():
            missing.append(name)
            continue
        if name in NO_COPY_FROM_SRC and not force:
            print("  ! 跳过 %s：该文件以仓库版本为准，不从桌面覆盖" % name)
            continue
        # 防回退：桌面副本没有仓库已具备的功能标记时，保留仓库版本
        hit = stale_markers(p, t)
        if hit and not force:
            print("  ! 跳过 %s：桌面副本更旧（仓库独有标记 %s），保留仓库版本；"
                  "确需覆盖请加 --force" % (name, "/".join(hit)))
            continue
        shutil.copy2(p, t)

    for d in TREE_DIRS:
        s, t = SRC / d, DST / d
        if s.is_dir():
            if d == "web":
                hit = []
                for f in sorted(s.glob("*")):
                    if f.suffix in (".js", ".html", ".css"):
                        hit += stale_markers(f, t / f.name)
                if hit and not force:
                    print("  ! 跳过 web/：桌面副本更旧（仓库独有标记 %s），保留仓库版本；"
                          "确需覆盖请加 --force" % "/".join(sorted(set(hit))))
                    continue
            if t.exists():
                shutil.rmtree(t)
            shutil.copytree(s, t,
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".git"))

    mdir = DST / "monai_nodule"
    mdir.mkdir(parents=True, exist_ok=True)
    for d in MONAI_SUB:
        s, t = SRC / "monai_nodule" / d, mdir / d
        if s.is_dir():
            if t.exists():
                shutil.rmtree(t)
            shutil.copytree(s, t, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pt", "*.ts"))
    for f in MONAI_FILES:
        p = SRC / "monai_nodule" / f
        if p.is_file():
            shutil.copy2(p, mdir / f)

    ddir = DST / "deploy"
    ddir.mkdir(parents=True, exist_ok=True)
    for f in DEPLOY_FILES:
        p = SRC / "deploy" / f
        if p.is_file():
            shutil.copy2(p, ddir / f)

    tdir = DST / "tools"
    tdir.mkdir(parents=True, exist_ok=True)
    for f in TOOLS_FILES:
        p = TOOLS_SRC / f
        if p.is_file():
            shutil.copy2(p, tdir / f)

    pdir = DST / "publish"
    pdir.mkdir(parents=True, exist_ok=True)
    for f in PUBLISH_FILES:
        p = PUBLISH_SRC / f
        if p.is_file():
            if ("publish/" + f) in NO_COPY_FROM_SRC and not force:
                print("  ! 跳过 publish/%s：该文件以仓库版本为准，不从桌面覆盖" % f)
                continue
            # 防回退：桌面副本有可能比仓库旧（例如仓库已做跨平台适配、
            # 桌面还是 Windows 写死版）。若目标文件含源文件没有的新特征，
            # 就跳过覆盖，避免一次同步把仓库里的新功能冲掉。
            tgt = pdir / f
            if f.endswith(".py") and tgt.is_file():
                try:
                    src_s = p.read_text(encoding="utf-8")
                    dst_s = tgt.read_text(encoding="utf-8")
                    if "def _default_lung3d_home(" in dst_s and \
                            "def _default_lung3d_home(" not in src_s:
                        print("  ! 跳过 %s：桌面副本比仓库旧（无跨平台适配），"
                              "已保留仓库版本" % f)
                        continue
                except (OSError, UnicodeDecodeError):
                    pass
            shutil.copy2(p, tgt)

    # 胸廓重建独立软件：白名单拷贝，绝不整目录拷（那边有 output/ 与 archive/ 大产物）
    if CHEST_SRC.is_dir():
        cdir = DST / "chest"
        cdir.mkdir(parents=True, exist_ok=True)
        for f in CHEST_FILES:
            p = CHEST_SRC / f
            if p.is_file():
                shutil.copy2(p, cdir / f)
    else:
        print("  ! 胸廓软件目录不存在，跳过：%s" % CHEST_SRC)

    if missing:
        print("  ! 源目录缺少：%s" % ", ".join(missing))
    return missing


def desensitize():
    rules = build_mask_rules()
    touched = 0
    for p in DST.rglob("*"):
        if not p.is_file() or p.suffix.lower() not in TEXT_EXTS:
            continue
        try:
            s = p.read_text(encoding="utf-8")
        except (UnicodeDecodeError, PermissionError):
            continue
        o = s
        s = regex_mask(s)
        for a, b in rules:
            s = s.replace(a, b)
        if s != o:
            p.write_text(s, encoding="utf-8")
            touched += 1
    return touched, len(rules)


def git(*args, check=True):
    return subprocess.run(["git", "-C", str(DST)] + list(args),
                          capture_output=True, text=True, encoding="utf-8",
                          errors="replace", check=False)


def main():
    push = "--no-push" not in sys.argv
    force = "--force" in sys.argv
    if not DST.is_dir():
        sys.exit("备份仓库不存在：%s（请先从 Gitee 克隆）" % DST)

    print("[1/4] 拷贝源码…")
    copy_tree(force=force)
    patch_readme()
    print("[2/4] 脱敏…")
    n, nrules = desensitize()
    print("      命中 %d 个文件（规则 %d 条，含归档里自动收集的患者姓名）" % (n, nrules))

    print("[3/4] 提交…")
    git("add", "-A")
    staged = git("diff", "--cached", "--name-only").stdout.strip()
    if not staged:
        print("      没有变化，跳过提交")
    else:
        msg = "sync: %s 自动同步" % datetime.now().strftime("%Y-%m-%d %H:%M")
        r = git("commit", "-q", "-m", msg)
        if r.returncode != 0:
            sys.exit("提交失败：%s" % (r.stderr or r.stdout))
        cnt = len(staged.splitlines())
        print("      已提交 %d 个文件的改动" % cnt)

    if not push:
        print("[4/4] 按要求跳过推送（--no-push）")
        return

    print("[4/4] 推送到 Gitee…")
    r = git("push", "origin", "HEAD", check=False)
    out = (r.stdout or "") + (r.stderr or "")
    print("      " + out.strip().replace("\n", "\n      "))
    if r.returncode != 0:
        sys.exit("推送失败，见上方输出")

    print("\n完成。")


if __name__ == "__main__":
    main()
