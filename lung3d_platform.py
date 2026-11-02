#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
跨平台适配层
============
把原先散落在各处的 Windows 专属调用收拢到一处，让同一份代码在
Windows / Linux / macOS 上都能跑。Windows 下的行为与改造前完全一致，
其他平台走各自的原生方式。

  open_path()          在系统文件管理器里打开目录或文件
  show_error()         弹错误框（有 Qt 用 Qt，无 Qt 的 Windows 退回 MessageBox）
  venv_python()        取虚拟环境里的 Python 可执行文件
  find_cjk_font()      找一个能显示中文的字体文件
  project_root()       项目根目录，用于推导兄弟目录，替代硬编码盘符

用法：
    from lung3d_platform import open_path, show_error, IS_WINDOWS
"""
import os
import subprocess
import sys
from pathlib import Path

IS_WINDOWS = sys.platform == "win32"
IS_MACOS = sys.platform == "darwin"
IS_LINUX = sys.platform.startswith("linux")


# ---------------------------------------------------------------------------
# 打开目录 / 文件
# ---------------------------------------------------------------------------
def open_path(path):
    """用系统默认程序打开目录或文件。成功返回 True。"""
    p = str(path)
    if not os.path.exists(p):
        return False
    try:
        if IS_WINDOWS:
            os.startfile(p)
        elif IS_MACOS:
            subprocess.Popen(["open", p],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            subprocess.Popen(["xdg-open", p],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return True
    except Exception:
        return False


# ---------------------------------------------------------------------------
# 错误弹窗
# ---------------------------------------------------------------------------
def show_error(text, title="Lung3D 错误"):
    """跨平台错误提示。

    优先用 Qt（GUI 程序里一定能成功）；Windows 上若 Qt 不可用则退回系统
    MessageBox；都失败时打到 stderr，保证信息不丢。
    """
    text = str(text)

    try:
        from PySide6.QtWidgets import QApplication, QMessageBox
        app = QApplication.instance()
        if app is None:
            app = QApplication(sys.argv)
        QMessageBox.critical(None, title, text)
        return True
    except Exception:
        pass

    if IS_WINDOWS:
        try:
            import ctypes
            ctypes.windll.user32.MessageBoxW(0, text, title, 0x10)
            return True
        except Exception:
            pass

    print(text, file=sys.stderr)
    return False


# ---------------------------------------------------------------------------
# 虚拟环境
# ---------------------------------------------------------------------------
def venv_python(venv_root):
    """返回虚拟环境里的 Python 可执行文件路径，找不到返回 None。

    Windows:  <venv>\\Scripts\\python.exe
    Linux/mac: <venv>/bin/python
    """
    root = Path(venv_root)
    for rel in (("Scripts", "python.exe"), ("bin", "python"), ("bin", "python3")):
        p = root.joinpath(*rel)
        if p.exists():
            return p
    return None


# ---------------------------------------------------------------------------
# 中文字体
# ---------------------------------------------------------------------------
_WIN_FONTS = ("msyhbd.ttc", "msyh.ttc", "simhei.ttf", "simsun.ttc",
              "msyhbd.ttf", "simhei.ttc", "simsun.ttf")
_LINUX_FONTS = ("NotoSansCJK-Regular.ttc", "NotoSansCJKsc-Regular.otf",
                "NotoSansCJK-Medium.ttc", "NotoSerifCJK-Regular.ttc",
                "wqy-zenhei.ttc", "wqy-microhei.ttc",
                "SourceHanSansSC-Regular.otf", "SimHei.ttf")


def font_search_dirs():
    """返回可能存放字体的目录列表（按优先级）。"""
    if IS_WINDOWS:
        windir = os.environ.get("WINDIR") or r"C:\Windows"
        return [Path(windir) / "Fonts"]
    if IS_MACOS:
        return [Path("/System/Library/Fonts"), Path("/Library/Fonts"),
                Path.home() / "Library" / "Fonts"]
    return [Path("/usr/share/fonts"), Path("/usr/local/share/fonts"),
            Path.home() / ".local" / "share" / "fonts", Path.home() / ".fonts"]


def find_cjk_font(extra_candidates=()):
    """找一个能显示中文的字体文件，返回 Path 或 None。

    先按文件名在常规目录里直接找，找不到再在字体目录里递归找
    （Linux 的字体通常散在多级子目录下）。
    """
    names = tuple(extra_candidates) + (_WIN_FONTS if IS_WINDOWS else _LINUX_FONTS) \
        + (_LINUX_FONTS if not IS_WINDOWS else ())
    if not IS_WINDOWS:
        names = names + _WIN_FONTS          # 装了 Windows 字体的 Linux 也能用

    dirs = [d for d in font_search_dirs() if d.is_dir()]

    for d in dirs:
        for n in names:
            p = d / n
            if p.is_file():
                return p

    wanted = set(names)
    for d in dirs:
        try:
            for p in d.rglob("*"):
                if p.name in wanted and p.is_file():
                    return p
        except Exception:
            continue
    return None


# ---------------------------------------------------------------------------
# 路径
# ---------------------------------------------------------------------------
def project_root():
    """项目根目录：本文件所在目录的上一级。

    仓库结构约定（Windows 与 Linux 一致）：
        <root>/lung3d_git/      ← 本文件在这里
        <root>/lung3d_train/
        <root>/lung3D/
    """
    return Path(__file__).resolve().parent.parent


def here():
    """本文件所在目录（即源码目录）。"""
    return Path(__file__).resolve().parent


def first_existing_dir(candidates, marker=None):
    """按顺序返回第一个存在的目录；marker 存在时要求目录内含该文件/子目录。"""
    for c in candidates:
        try:
            p = Path(c)
        except Exception:
            continue
        if marker and not (p / marker).exists():
            continue
        if p.is_dir():
            return p
    return None
