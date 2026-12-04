#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Lung3D 分割重建图形界面（PySide6）
==================================
对 lung3d_reconstruct.py 命令行批处理脚本的图形化封装：
  - 用目录/文件对话框选择输入（DICOM 目录、NIfTI 文件或含多病例的父目录）
  - 图形化设置：推理设备、快速模式、结节检测阈值、模型目录、输出目录
  - 后台线程批处理，实时日志与进度显示，支持中途停止

用法：
  run_lung3d_gui.bat
  或: python lung3d_gui.py
"""
import argparse
import os
import sys
import tempfile
import threading
import traceback
from pathlib import Path

from PySide6.QtCore import Qt, QThread, Signal, QSettings, QLockFile
from PySide6.QtGui import QTextCursor
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
    QLabel, QLineEdit, QPushButton, QComboBox, QCheckBox, QDoubleSpinBox,
    QProgressBar, QTextEdit, QFileDialog, QMessageBox, QGroupBox, QFrame,
)

# ---------------------------------------------------------------------------
# 部署引导（打包版生效）：若安装目录存在内置权重目录，则使用内置权重与用户级配置；
# 开发版（无该目录）行为不变，仍使用 ~/.totalsegmentator。
# ---------------------------------------------------------------------------
INSTALL_DIR = os.path.dirname(os.path.abspath(__file__))
_BUNDLED_WEIGHTS = os.path.join(INSTALL_DIR, "totalseg_weights")
if os.path.isdir(_BUNDLED_WEIGHTS):
    os.environ.setdefault("TOTALSEG_WEIGHTS_PATH", _BUNDLED_WEIGHTS)
    _ts_home = os.path.join(os.environ.get("LOCALAPPDATA", os.path.expanduser("~")),
                            "Lung3D", "totalseg")
    os.environ.setdefault("TOTALSEG_HOME_DIR", _ts_home)
    try:
        os.makedirs(_ts_home, exist_ok=True)
        cfg = os.path.join(_ts_home, "config.json")
        if not os.path.exists(cfg):
            import json
            json.dump({
                "totalseg_id": "totalseg_" + os.urandom(4).hex().upper(),
                "send_usage_stats": False,
                "prediction_counter": 0,
            }, open(cfg, "w", encoding="utf-8"), indent=4)
    except Exception:
        pass
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def _cuda_available():
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


class StdoutPipe:
    """把 print() 输出转发为 Qt 信号。PySide6 中 Signal 需用 .emit() 发送。"""

    def __init__(self, emit):
        self._emit = emit

    def write(self, s):
        if s:
            if callable(self._emit):
                self._emit(s)
            else:
                self._emit.emit(s)

    def flush(self):
        pass

    def isatty(self):
        return False

    def writelines(self, lines):
        for line in lines:
            self.write(line)

    @property
    def encoding(self):
        return "utf-8"


class ReconstructWorker(QThread):
    log = Signal(str)
    progress = Signal(int, int)          # (已完成, 总数)
    done = Signal(int, int, str)         # (成功, 失败, 消息)

    def __init__(self, input_path, output_path, device, fast,
                 no_nodules, nodule_score, nodule_model,
                 lobes=False, vessel_refine=False, upload_pack=False,
                 vessel_min_d=3.0, lobes_fast=None, ggo_faint=False,
                 lesion_min_mm=4.0, lesion_min_mm_faint=6.0, parent=None):
        super().__init__(parent)
        self._input = input_path
        self._output = output_path
        self._device = device
        self._fast = fast
        self._no_nodules = no_nodules
        self._nodule_score = nodule_score
        self._nodule_model = nodule_model
        self._lobes = lobes
        self._vessel_refine = vessel_refine
        self._upload_pack = upload_pack
        self._vessel_min_d = float(vessel_min_d or 0.0)
        self._ggo_faint = bool(ggo_faint)
        self._lesion_min_mm = float(lesion_min_mm or 0.0)
        self._lesion_min_mm_faint = float(lesion_min_mm_faint or 6.0)
        # 肺叶模型粒度原先跟「快速模式」绑在一起，但快速模式同时会把
        # 血管分割换成 3mm，改肺叶就顺带降了血管精度。这里允许单独指定，
        # 不传时保持旧行为（跟 fast 走）。
        self._lobes_fast = bool(fast) if lobes_fast is None else bool(lobes_fast)
        self._stop = False

    def request_stop(self):
        self._stop = True

    def run(self):
        old_out, old_err = sys.stdout, sys.stderr

        out_root = Path(self._output).resolve()
        log_path = out_root / "gui_run.log"
        try:
            out_root.mkdir(parents=True, exist_ok=True)
        except Exception:
            log_path = Path(os.environ.get("TEMP", ".")) / "lung3d_gui.log"
            try:
                log_path.parent.mkdir(parents=True, exist_ok=True)
            except Exception:
                pass

        logf = None
        try:
            logf = open(log_path, "a", encoding="utf-8")
        except Exception:
            pass

        def emit(s):
            if threading.current_thread() is threading.main_thread():
                if logf is not None:
                    try:
                        logf.write(s)
                        logf.flush()
                    except Exception:
                        pass
                return
            self.log.emit(s)
            if logf is not None:
                try:
                    logf.write(s)
                    logf.flush()
                except Exception:
                    pass

        sys.stdout = StdoutPipe(emit)
        sys.stderr = StdoutPipe(emit)
        try:
            try:
                import lung3d_reconstruct as lr
            except Exception as e:
                raise RuntimeError(f"无法导入分割引擎 lung3d_reconstruct: {e}") from e

            args = argparse.Namespace(
                device=self._device,
                fast=self._fast,
                no_nodules=self._no_nodules,
                nodule_score=self._nodule_score,
                nodule_model=self._nodule_model,
                lobes=self._lobes,
                lobes_fast=self._lobes_fast,
                vessel_refine=self._vessel_refine,
                # 界面按「直径」填，算法按「半径」用
                # 界面按「直径」填，算法按「半径」用；外周门槛必须一起传，
                # 否则 rmax 停在默认 1.0 < rmin，判据倒挂会把近端过渡段切掉
                vessel_rmin=(self._vessel_min_d / 2.0) if self._vessel_min_d else None,
                vessel_rmax=(self._vessel_min_d / 2.0) if self._vessel_min_d else None,
                upload_pack=self._upload_pack,
                # 敏感模式（淡磨玻璃补充通道）与进三维的最小结节直径
                ggo_faint=self._ggo_faint,
                lesion_min_mm=(self._lesion_min_mm or None),
                lesion_min_mm_faint=self._lesion_min_mm_faint,
            )
            root = Path(self._input).resolve()
            emit("========== Lung3D 分割重建 ==========\n")
            emit(f"输入: {root}\n")
            emit(f"输出: {out_root}\n")
            emit(f"设备: {self._device}   快速模式: {self._fast}   "
                 f"结节检测: {'跳过' if self._no_nodules else '开启'}   "
                 f"分数阈值: {self._nodule_score}\n")
            emit(f"肺叶: {'开启' if self._lobes else '关闭'}"
                 + (f"（{'3mm' if self._lobes_fast else '1.5mm'}）" if self._lobes else "")
                 + f"   血管细径化: {'开启' if self._vessel_refine else '关闭'}"
                 + (f"（最小直径 {self._vessel_min_d:.1f}mm）" if self._vessel_refine else "")
                 + f"   上传包: {'生成' if self._upload_pack else '不生成'}\n")
            emit(f"结节: 最小直径 {self._lesion_min_mm:.1f}mm   "
                 f"淡磨玻璃: 环形通道常开"
                 + (f"，大而淡软通道开启（≥%.0fmm）" % self._lesion_min_mm_faint
                    if self._ggo_faint else "，大而淡软通道关闭") + "\n")
            emit(f"结节模型: {self._nodule_model}\n")
            if logf is not None:
                emit(f"日志文件: {log_path}\n")

            if not root.exists():
                raise RuntimeError(f"输入不存在: {root}")

            cases = lr.find_dicom_cases(root)
            if not cases and (root.is_file() and root.name.lower().endswith((".nii", ".nii.gz"))):
                cases = [root]
            if not cases:
                raise RuntimeError("未找到可处理的病例（DICOM目录或NIfTI）。")

            total = len(cases)
            emit(f"共 {total} 个病例，开始处理…\n")
            ok = failed = 0
            for i, case in enumerate(cases, 1):
                if self._stop:
                    emit("\n[停止] 用户请求停止，已跳过剩余病例。\n")
                    break
                case_dir = out_root / f"case_{i:03d}_{case.name}"
                try:
                    lr.process_case(case, case_dir, args)
                    ok += 1
                except Exception as e:
                    # 方位闸门这类「输入不合格」的错误，堆栈没有信息量，
                    # 打出来只会把关键提示（该用哪套序列）淹掉
                    if "拒绝重建" in str(e):
                        emit(f"!!! 病例 {case} 已拒绝: {e}\n")
                    else:
                        emit(f"!!! 病例 {case} 处理失败: {e}\n{traceback.format_exc()}\n")
                    failed += 1
                self.progress.emit(i, total)
            msg = "全部完成。" if ok else "未完成任何病例。"
            emit(msg + "\n")
            self.done.emit(ok, failed, msg)
        except Exception:
            tb = traceback.format_exc()
            emit("处理失败:\n" + tb)
            self.done.emit(0, 1, "处理失败，详见日志。")
        finally:
            sys.stdout, sys.stderr = old_out, old_err
            if logf is not None:
                try:
                    logf.close()
                except Exception:
                    pass


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Lung3D 分割重建 v1.4.0")
        self.resize(920, 640)

        self.settings = QSettings("Lung3D", "ReconstructGUI")
        self.worker = None

        self._build_ui()
        self._load_settings()

    # ---------------- UI ----------------
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        lay = QVBoxLayout(central)
        lay.setContentsMargins(10, 10, 10, 10)

        g1 = QGroupBox("输入 / 输出")
        g1l = QGridLayout(g1)

        g1l.addWidget(QLabel("输入路径"), 0, 0)
        self.in_edit = QLineEdit()
        self.in_edit.setPlaceholderText("DICOM目录 / NIfTI文件 / 含多个病例的父目录")
        g1l.addWidget(self.in_edit, 0, 1)
        self.btn_in_dir = QPushButton("浏览目录…")
        self.btn_in_dir.clicked.connect(self.pick_input_dir)
        g1l.addWidget(self.btn_in_dir, 0, 2)
        self.btn_in_file = QPushButton("选择NIfTI…")
        self.btn_in_file.clicked.connect(self.pick_input_file)
        g1l.addWidget(self.btn_in_file, 0, 3)

        g1l.addWidget(QLabel("输出目录"), 1, 0)
        self.out_edit = QLineEdit()
        self.out_edit.setPlaceholderText("留空则自动设为输入目录下的 lung3d_output")
        g1l.addWidget(self.out_edit, 1, 1, 1, 2)
        self.btn_out = QPushButton("浏览…")
        self.btn_out.clicked.connect(self.pick_output_dir)
        g1l.addWidget(self.btn_out, 1, 3)
        lay.addWidget(g1)

        g2 = QGroupBox("参数设置")
        g2l = QGridLayout(g2)

        g2l.addWidget(QLabel("推理设备"), 0, 0)
        self.device_combo = QComboBox()
        self.device_combo.addItems(["cuda", "cpu"])
        g2l.addWidget(self.device_combo, 0, 1)

        self.fast_cb = QCheckBox("快速模式（省显存）")
        g2l.addWidget(self.fast_cb, 0, 2)
        self.no_nodule_cb = QCheckBox("跳过肺结节检测")
        g2l.addWidget(self.no_nodule_cb, 0, 3)

        g2l.addWidget(QLabel("结节分数阈值"), 1, 0)
        self.score_spin = QDoubleSpinBox()
        self.score_spin.setRange(0.01, 1.0)
        self.score_spin.setSingleStep(0.05)
        self.score_spin.setValue(0.3)
        g2l.addWidget(self.score_spin, 1, 1)

        self.lobes_cb = QCheckBox("肺叶分割")
        self.lobes_cb.setToolTip(
            "在 combined.nii.gz 中追加 6~10 号标签：左肺上/下叶、右肺上/中/下叶。\n"
            "这一步走 TotalSegmentator 的 total 任务，会算全身 117 个器官、只取其中 5 个肺叶，\n"
            "是整条流程里最慢的一段。"
        )
        self.lobe_fine_cb = QCheckBox("1.5mm")
        self.lobe_fine_cb.setToolTip(
            "勾选＝1.5mm 精细模型（约 5~10 分钟，叶间裂更贴合）\n"
            "不勾＝3mm 模型（约 2 分钟，边界略粗），默认不勾\n"
            "与上面的「快速模式」相互独立：快速模式只影响血管/气管分割。"
        )
        lobes_box = QWidget()
        lobes_lay = QHBoxLayout(lobes_box)
        lobes_lay.setContentsMargins(0, 0, 0, 0)
        lobes_lay.setSpacing(6)
        lobes_lay.addWidget(self.lobes_cb)
        lobes_lay.addWidget(self.lobe_fine_cb)
        g2l.addWidget(lobes_box, 1, 2)

        self.vessel_cb = QCheckBox("血管细径化（骨架重建）")
        self.vessel_cb.setToolTip(
            "对动脉/静脉做骨架重建：先建骨架与分支、再沿分支算直径，\n"
            "末端自然渐细、分叉处不留缝，外周过细的分支整条省略。\n"
            "额外输出 combined_refined.nii.gz（原 combined.nii.gz 不受影响，两版并存）。\n"
            "每例约增加 1 分钟。"
        )
        g2l.addWidget(self.vessel_cb, 1, 3)

        self.upload_cb = QCheckBox("生成小程序上传包")
        self.upload_cb.setToolTip(
            "输出 upload/ 目录，只含 1 动脉 / 2 静脉 / 3 气管 / 5 结节，\n"
            "不含肺叶轮廓与气管壁，附 labels.json 标签结构名称表。\n"
            "勾选「血管细径化」时会同时给出 original 与 refined 两版。"
        )
        g2l.addWidget(self.upload_cb, 2, 0, 1, 2)

        g2l.addWidget(QLabel("最小血管直径"), 2, 2)
        self.vessel_d_spin = QDoubleSpinBox()
        self.vessel_d_spin.setRange(0.8, 6.0)
        self.vessel_d_spin.setSingleStep(0.2)
        self.vessel_d_spin.setDecimals(1)
        self.vessel_d_spin.setValue(3.0)
        self.vessel_d_spin.setSuffix(" mm")
        self.vessel_d_spin.setToolTip(
            "细于此直径的分支整条省略。\n"
            "小程序/网页端出网格时会先做 2 倍降采样，0.7mm 体素下直径 1.5mm\n"
            "的血管会被切成十几段，实测 3.0mm 以上才完整，所以默认 3.0mm。\n"
            "只在本机看 STL、不上传时可调到 1.5mm，血管更细。"
        )
        g2l.addWidget(self.vessel_d_spin, 2, 3)

        g2l.addWidget(QLabel("结节模型目录"), 3, 0)
        self.model_edit = QLineEdit()
        self.model_edit.setPlaceholderText("默认: 本目录下 monai_nodule")
        g2l.addWidget(self.model_edit, 3, 1, 1, 2)
        self.btn_model = QPushButton("浏览…")
        self.btn_model.clicked.connect(self.pick_model_dir)
        g2l.addWidget(self.btn_model, 3, 3)

        g2l.addWidget(QLabel("最小结节直径"), 4, 0)
        self.lesion_d_spin = QDoubleSpinBox()
        self.lesion_d_spin.setRange(1.0, 20.0)
        self.lesion_d_spin.setSingleStep(0.5)
        self.lesion_d_spin.setDecimals(1)
        self.lesion_d_spin.setValue(4.0)
        self.lesion_d_spin.setSuffix(" mm")
        self.lesion_d_spin.setToolTip(
            "直径小于此值的结节不画进三维、不上侧栏，默认 4.0mm。\n"
            "2~4mm 的微小结节绝大多数没有临床意义，全画出来只会把侧栏塞满。\n"
            "被过滤的条目仍记录在 lesions.json（in_3d=false）里，随时可查。\n"
            "注意：这里的直径取检测框边长，淡磨玻璃的框普遍偏大 20~80%。\n"
            "补充通道（环形 / 大而淡）补出的淡磨玻璃另有 6mm 下限，不受此值影响。"
        )
        g2l.addWidget(self.lesion_d_spin, 4, 1)

        self.faint_cb = QCheckBox("补充大而淡的磨玻璃（≥8mm）")
        self.faint_cb.setToolTip(
            "「大而淡」软通道，默认关。\n"
            "常规通道要求 Hessian 球形度 ≥0.40，大而淡、边缘模糊的磨玻璃\n"
            "往往过不了；打开后放宽到 0.28，并对 ≥8mm、圆度 ≥0.55 的实体放行。\n"
            "实测（190827 例）：这条通道新增 8 枚候选，对 8 枚已标注纯磨玻璃\n"
            "的召回贡献为 0——它们本来就被主通道 8/8 命中。\n"
            "只在明确怀疑漏诊淡病灶时临时打开。\n"
            "环形磨玻璃（中心含气）走独立通道，已常开，不受此开关影响。"
        )
        g2l.addWidget(self.faint_cb, 4, 2, 1, 2)
        lay.addWidget(g2)

        btn_row = QHBoxLayout()
        self.btn_start = QPushButton("开始处理")
        self.btn_start.setMinimumHeight(34)
        self.btn_start.clicked.connect(self.start)
        btn_row.addWidget(self.btn_start)
        self.btn_stop = QPushButton("停止")
        self.btn_stop.setMinimumHeight(34)
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self.stop)
        btn_row.addWidget(self.btn_stop)
        self.btn_open_out = QPushButton("打开输出目录")
        self.btn_open_out.setEnabled(False)
        self.btn_open_out.clicked.connect(self.open_output)
        btn_row.addWidget(self.btn_open_out)
        btn_row.addStretch(1)
        lay.addLayout(btn_row)

        self.progress = QProgressBar()
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self.progress.setFormat("%v / %m 个病例")
        lay.addWidget(self.progress)

        self.log_area = QTextEdit()
        self.log_area.setReadOnly(True)
        self.log_area.setStyleSheet("font-family: Consolas; font-size: 12px;")
        lay.addWidget(self.log_area, 1)

    # ---------------- 文件选择 ----------------
    def pick_input_dir(self):
        d = QFileDialog.getExistingDirectory(self, "选择输入目录（病例或含多病例的父目录）")
        if d:
            self.in_edit.setText(d)

    def pick_input_file(self):
        f, _ = QFileDialog.getOpenFileName(self, "选择 NIfTI 文件", "", "NIfTI (*.nii.gz *.nii);;所有文件 (*)")
        if f:
            self.in_edit.setText(f)

    def pick_output_dir(self):
        d = QFileDialog.getExistingDirectory(self, "选择输出目录")
        if d:
            self.out_edit.setText(d)

    def pick_model_dir(self):
        d = QFileDialog.getExistingDirectory(self, "选择 MONAI 结节模型目录")
        if d:
            self.model_edit.setText(d)

    # ---------------- 配置持久化 ----------------
    def _load_settings(self):
        self.in_edit.setText(self.settings.value("input", ""))
        self.out_edit.setText(self.settings.value("output", ""))
        default_dev = "cuda" if _cuda_available() else "cpu"
        dev = self.settings.value("device", default_dev)
        self.device_combo.setCurrentText(dev if dev in ("cuda", "cpu") else default_dev)
        self.fast_cb.setChecked(self.settings.value("fast", "false") == "true")
        self.no_nodule_cb.setChecked(self.settings.value("no_nodules", "false") == "true")
        self.score_spin.setValue(float(self.settings.value("nodule_score", 0.3)))
        self.model_edit.setText(self.settings.value("nodule_model", ""))
        self.lobes_cb.setChecked(self.settings.value("lobes", "true") == "true")
        self.lobe_fine_cb.setChecked(self.settings.value("lobe_fine", "false") == "true")
        self.vessel_cb.setChecked(self.settings.value("vessel_refine", "true") == "true")
        self.upload_cb.setChecked(self.settings.value("upload_pack", "false") == "true")
        # 键名带 _v2：老的 2.4mm 默认值不该被继承
        self.vessel_d_spin.setValue(float(self.settings.value("vessel_min_d_v2", 3.0)))
        self.lesion_d_spin.setValue(float(self.settings.value("lesion_min_d", 4.0)))
        # 键名带 _v2：旧版默认开，用户当年勾选被记成 "true"；换新键后不再继承，
        # 大而淡软通道从这一版起默认关（2026-12-04 实测召回贡献为 0、候选翻倍）。
        self.faint_cb.setChecked(self.settings.value("ggo_soft_v2", "false") == "true")

    def _save_settings(self):
        self.settings.setValue("input", self.in_edit.text())
        self.settings.setValue("output", self.out_edit.text())
        self.settings.setValue("device", self.device_combo.currentText())
        self.settings.setValue("fast", "true" if self.fast_cb.isChecked() else "false")
        self.settings.setValue("no_nodules", "true" if self.no_nodule_cb.isChecked() else "false")
        self.settings.setValue("nodule_score", self.score_spin.value())
        self.settings.setValue("nodule_model", self.model_edit.text())
        self.settings.setValue("lobes", "true" if self.lobes_cb.isChecked() else "false")
        self.settings.setValue("lobe_fine", "true" if self.lobe_fine_cb.isChecked() else "false")
        self.settings.setValue("vessel_refine", "true" if self.vessel_cb.isChecked() else "false")
        self.settings.setValue("upload_pack", "true" if self.upload_cb.isChecked() else "false")
        self.settings.setValue("vessel_min_d_v2", self.vessel_d_spin.value())
        self.settings.setValue("lesion_min_d", self.lesion_d_spin.value())
        self.settings.setValue("ggo_soft_v2", "true" if self.faint_cb.isChecked() else "false")

    # ---------------- 控制 ----------------
    def start(self):
        inp = self.in_edit.text().strip()
        if not inp:
            QMessageBox.warning(self, "提示", "请选择输入目录或 NIfTI 文件。")
            return
        if not Path(inp).exists():
            QMessageBox.warning(self, "提示", f"输入路径不存在:\n{inp}")
            return

        out = self.out_edit.text().strip()
        if not out:
            p = Path(inp)
            out = str((p.parent if p.is_file() else p) / "lung3d_output")
            self.out_edit.setText(out)

        model = self.model_edit.text().strip()
        if not model:
            model = str(Path(__file__).resolve().parent / "monai_nodule")

        self._save_settings()
        self.log_area.clear()
        self.log_area.append("========== 开始处理 ==========")
        self.log_area.append(f"输入: {inp}")
        self.log_area.append(f"输出: {out}")
        self.log_area.append(f"设备: {self.device_combo.currentText()}   "
                             f"快速: {'是' if self.fast_cb.isChecked() else '否'}   "
                             f"结节: {'跳过' if self.no_nodule_cb.isChecked() else '开启'}   "
                             f"阈值: {self.score_spin.value():.2f}")
        self.log_area.append(f"模型: {model}")
        if self.lobes_cb.isChecked():
            self.log_area.append(
                "肺叶: 开启（1.5mm 精细模型）" if self.lobe_fine_cb.isChecked()
                else "肺叶: 开启（3mm 模型，快）")
        else:
            self.log_area.append("肺叶: 关闭")
        self.log_area.append(
            f"血管细径化: {'开启' if self.vessel_cb.isChecked() else '关闭'}"
            + (f"（最小直径 {self.vessel_d_spin.value():.1f}mm）"
               if self.vessel_cb.isChecked() else "")
            + f"   小程序上传包: {'生成' if self.upload_cb.isChecked() else '不生成'}")
        self.log_area.append(
            f"结节: 最小直径 {self.lesion_d_spin.value():.1f}mm（更小的不显示）   "
            f"淡磨玻璃: 环形通道常开；大而淡软通道"
            f"{'开启' if self.faint_cb.isChecked() else '关闭'}")
        self.log_area.append("")
        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.btn_open_out.setEnabled(False)
        self.progress.setRange(0, 1)
        self.progress.setValue(0)

        self.worker = ReconstructWorker(
            inp, out,
            device=self.device_combo.currentText(),
            fast=self.fast_cb.isChecked(),
            no_nodules=self.no_nodule_cb.isChecked(),
            nodule_score=float(self.score_spin.value()),
            nodule_model=model,
            lobes=self.lobes_cb.isChecked(),
            lobes_fast=not self.lobe_fine_cb.isChecked(),
            vessel_refine=self.vessel_cb.isChecked(),
            upload_pack=self.upload_cb.isChecked(),
            vessel_min_d=self.vessel_d_spin.value(),
            ggo_faint=self.faint_cb.isChecked(),
            lesion_min_mm=self.lesion_d_spin.value(),
            # 补充通道补出的淡磨玻璃固定卡 6mm（不做成控件：用户不需要调）
            lesion_min_mm_faint=6.0,
        )
        self.worker.log.connect(self._append_log, Qt.QueuedConnection)
        self.worker.progress.connect(self._on_progress, Qt.QueuedConnection)
        self.worker.done.connect(self._on_done, Qt.QueuedConnection)
        self.worker.start()
        self.statusBar().showMessage("处理中…")

    def stop(self):
        if self.worker is not None:
            self.worker.request_stop()
            self.btn_stop.setEnabled(False)
            self.statusBar().showMessage("正在停止（当前病例完成后生效）…")

    def _append_log(self, text):
        cursor = self.log_area.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        self.log_area.setTextCursor(cursor)
        self.log_area.insertPlainText(text)
        cursor = self.log_area.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        self.log_area.setTextCursor(cursor)

    def _on_progress(self, done, total):
        self.progress.setRange(0, total)
        self.progress.setValue(done)

    def _on_done(self, ok, failed, msg):
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.btn_open_out.setEnabled(bool(self.out_edit.text()) and Path(self.out_edit.text()).is_dir())
        self.statusBar().showMessage(msg)
        QMessageBox.information(
            self, "完成", f"{msg}\n成功: {ok} 例   失败: {failed} 例"
            + (f"\n输出目录: {self.out_edit.text()}" if ok else ""))

    def open_output(self):
        d = self.out_edit.text()
        if d and Path(d).is_dir():
            try:
                from lung3d_platform import open_path
                open_path(d)
            except Exception:
                import webbrowser
                webbrowser.open(Path(d).as_uri())

    def closeEvent(self, event):
        if self.worker is not None and self.worker.isRunning():
            self.worker.request_stop()
            self.worker.wait(3000)
        self._save_settings()
        event.accept()


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("Lung3D 分割重建")

    lock = QLockFile(os.path.join(tempfile.gettempdir(), "lung3d_gui.lock"))
    if not lock.tryLock(100):
        QMessageBox.warning(None, "Lung3D 分割重建",
                            "已有 Lung3D 分割重建 实例在运行。\n\n"
                            "请先关闭之前的窗口（或检查任务管理器中的 pythonw 进程）再重新打开，"
                            "避免多个实例同时占用 GPU 导致崩溃。")
        sys.exit(0)

    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    try:
        main()
    except Exception:
        tb = traceback.format_exc()
        try:
            from lung3d_platform import show_error
            show_error("Lung3D 分割重建发生错误:\n\n" + tb)
        except Exception:
            pass
        print(tb)