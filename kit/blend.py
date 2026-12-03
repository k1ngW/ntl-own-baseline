"""概率级融合（不是标签级）。

解决什么问题：标签级投票会丢掉置信度信息；概率级加权平均能保留。
什么假设：各成员概率已经过校准，否则权重会被过度自信的成员主导。
怎么验证：在 OOF 上搜权重，观察是否超过单个最好的成员；超过再上 LB。
"""
from __future__ import annotations

import numpy as np


def normalize_log(p: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    p = np.clip(p, eps, None)
    return p / p.sum(1, keepdims=True)


def blend_probs(probs: list[np.ndarray], weights=None) -> np.ndarray:
    assert probs, "empty"
    w = np.ones(len(probs)) / len(probs) if weights is None else np.asarray(weights, dtype=float)
    assert len(w) == len(probs)
    w = w / w.sum()
    out = sum(wi * normalize_log(p) for wi, p in zip(w, probs))
    return normalize_log(out)


def best_two_weights(p1, p2, y, classes, metric, grid=np.linspace(0, 1, 21)):
    """在 OOF 上搜单个权重；返回 (最优 w1, 最优分, 扫描表)。"""
    table = []
    for w1 in grid:
        pred = classes[blend_probs([p1, p2], [w1, 1 - w1]).argmax(1)]
        s = metric(y, pred)
        table.append((float(w1), float(s)))
    best = max(table, key=lambda t: t[1])
    return best[0], best[1], table
