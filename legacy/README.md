# legacy/ —— 已退役的 Qt 程序

2026-12-14 起，Lung3D 的桌面端全部走浏览器，本目录的三个程序**不再属于产品**，
只是保留作回退用。它们是仓库里唯一 import PySide6 的代码。

| 文件 | 原来的角色 | 现在用什么替代 |
|---|---|---|
| `viewer3d.py` | VTK + Qt 桌面三维查看器 | `..\run_viewer_web.bat`（`lung3d_local_view.py`） |
| `lung3d_gui.py` | PySide6 重建图形界面 | `..\run_console.bat`（`lung3d_console.py`） |
| `view_3d.bat` | 查看器启动（拖放） | 同上 |
| `run_lung3d_gui.bat` | 界面启动 | 同上 |
| `run_viewer.bat` | 查看器启动（控制台版） | 同上 |

## 为什么移走

PySide6 是 LGPL-3.0，闭源分发要满足「可替换 Qt 库 + 附许可文本」；同时它让安装包
多 640 MB。浏览器方案把这块彻底去掉，`requirements.txt` 里也已删除 PySide6。

## 怎么临时跑起来

程序本身没删，但依赖需要自己装回来：

```bat
cd /d C:\Users\USERNAME\AppData\Local\Programs\Lung3D
.venv\Scripts\python.exe -m pip install "PySide6>=6.5"
```

然后双击本目录的 `view_3d.bat`（拖病例目录上去）或 `run_lung3d_gui.bat`。
这些 bat 已经把 `.venv` 的路径改成了上一级目录，可以直接运行。

## 回退成正式版

把本目录的 5 个文件挪回上一级，并把 `PySide6>=6.5` 加回 `requirements.txt` 即可。
建议只作为排障手段，不要再用它对外分发。

## 注意

- `lung3d_gui.py` 顶部那段 TotalSegmentator 权重引导（内置权重 + 关闭使用统计）
  已于 2026-12-14 迁入 `lung3d_reconstruct.py`，所以现在不依赖这个文件也能生效。
- 本目录不参与 Gitee 同步白名单的根文件列表，但 `legacy/` 本身会整目录备份。
