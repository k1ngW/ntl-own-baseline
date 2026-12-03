"""利用测试集的结构：同组聚类 + 组内一对一分配。

解决什么问题：某些赛题的测试集是"成组"的（同一 prompt 下每个类别各一条），
  这种结构可以当约束用：组内每类最多选一次，等价于分配问题。
什么假设：组大小 >= 类别数，或至少"组内不重复"成立。
怎么验证：A/B——同一条管线，开/关组内约束，比 LB 或 holdout 分数。
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer


def infer_groups(texts, k: int, ngram=(4, 5), max_features: int = 120_000, seed: int = 0):
    """测试集没有 group 列时，用文本相似度反推分组。组错不致命，约束会退化为无约束。"""
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=ngram, min_df=2,
                          max_features=max_features, sublinear_tf=True, lowercase=False)
    Z = vec.fit_transform(list(texts))
    k = max(1, min(int(k), Z.shape[0]))
    km = KMeans(n_clusters=k, n_init=10, random_state=seed)
    return km.fit_predict(Z)


def balanced_assign(proba: np.ndarray, groups: np.ndarray, verbose: bool = False):
    """组内匈牙利分配：最大化总对数似然，且同一组内每类最多一次。"""
    pred = proba.argmax(1).astype(int).copy()
    hit = 0
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)
        if len(idx) < 2:
            continue
        cost = -np.log(np.clip(proba[idx], 1e-12, None))
        r, c = linear_sum_assignment(cost)
        if len(r) == len(idx):
            pred[idx] = c
            hit += 1
    if verbose:
        print(f"[assign] constrained groups {hit}/{len(np.unique(groups))}")
    return pred
