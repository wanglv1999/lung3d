"""网格采样与滑窗融合的公共工具（2026-11-11 代码审查修复 F06 / F07）。

F07 · 端点对齐的重采样间距
    旧写法 ``old_shape[i] / new_shape[i]`` 把体素当成"格子"而不是"采样点"，
    放大时（如 128³ -> 512³）末端会多出一圈全背景体素，边界小物体因此被吃掉。
    改用 ``(old-1)/(new-1)`` 后首尾采样点严格对齐；任一侧长度为 1 时退化为 1.0。
    prepare_cache.py 与 predict_case.py 共用本实现，避免两处公式再次分叉。

F06 · 严格为正的滑窗权重
    旧写法 ``sin(linspace(0, pi, win))**2`` 的首尾两个采样点恒为 0，
    边界体素永远拿不到任何窗口的贡献，被 ``acc / max(wgt, 1e-6)`` 压成背景；
    ``win=1`` 还会让 ``range(..., step=0)`` 抛 ValueError。
    现在取 ``(0, pi)`` 的内部点并加正地板，所有位置权重 > 0，win < 2 直接 fail-fast。
"""
import numpy as np

MIN_WINDOW_WEIGHT = 0.05


def endpoint_spacing(old_shape, new_shape):
    """返回与输入数组同序 (z, y, x) 的采样间距；SimpleITK 用前需 reversed()。"""
    old = tuple(int(v) for v in old_shape)
    new = tuple(int(v) for v in new_shape)
    if len(old) != 3 or len(new) != 3:
        raise ValueError("重采样只支持三维，收到 %r -> %r" % (old_shape, new_shape))
    if min(old) < 1 or min(new) < 1:
        raise ValueError("重采样尺寸必须 >= 1，收到 %r -> %r" % (old_shape, new_shape))
    return tuple(
        1.0 if (old[i] <= 1 or new[i] <= 1) else (old[i] - 1) / float(new[i] - 1)
        for i in range(3)
    )


def window_weights_1d(win):
    """长度 win 的一维融合权重，处处严格为正，中心最高、两端最低但不为 0。"""
    if not isinstance(win, (int, np.integer)) or int(win) < 2:
        raise ValueError("滑窗尺寸 win 必须 >= 2，实际 %r" % (win,))
    w = np.sin(np.linspace(0.0, np.pi, int(win) + 2)[1:-1]) ** 2
    return (MIN_WINDOW_WEIGHT + (1.0 - MIN_WINDOW_WEIGHT) * w).astype(np.float32)


def window_weights_3d(win):
    cw = window_weights_1d(win)
    return (cw[:, None, None] * cw[None, :, None] * cw[None, None, :]).astype(np.float32)


def window_starts(n, win, stride=None):
    """窗口起点列表；保证最后一个窗口贴住 n-win，且步长恒 >= 1。"""
    n, win = int(n), int(win)
    if win < 2 or win > n:
        raise ValueError("滑窗尺寸 win 必须落在 [2, %d]，实际 %d" % (n, win))
    s = int(stride) if stride else max(1, win // 2)
    s = max(1, s)
    r = list(range(0, n - win + 1, s))
    if not r or r[-1] != n - win:
        r.append(n - win)
    return r
