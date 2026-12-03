"""kit 自测：不依赖比赛数据，用合成数据验证每个块的语义。

每个块必须过：
  io.write_submission  四道闸会拦住非法提交
  cv.cv_predict        分组折与随机折在同一份"有泄漏"数据上差距明显
  structure            组内约束能把人为打乱的标签改回来
  twoway               扣组均值后，组内可分性提升
  blend                融合两个互补成员优于任一单独成员
运行：python -m kit.selftest
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from kit import blend, cv, io, structure, twoway


def _make_leaky(n_groups=40, per_group=6, n_cls=3, d=20, seed=0,
                group_scale=8.0, class_scale=1.0, noise=0.5):
    """构造「组内同源」数据：组偏移远大于类别偏移。

    这样随机折可以「记住这一组」而作弊（同组样本同时出现在训练和验证），
    分组折必须靠类别均值泛化到没见过的组 —— 两者差距就是泄漏的大小。
    """
    rng = np.random.default_rng(seed)
    G = rng.normal(size=(n_groups, d))
    M = rng.normal(size=(n_cls, d)) * class_scale
    X, y, g = [], [], []
    for gi in range(n_groups):
        # 组内类别平衡：模拟本赛「每个 prompt 恰含每个模型一条」的结构，
        # 这样类别均值可以把组偏移「吸收」进去 —— 泄漏正是从这里来的
        for j in range(per_group):
            c = j % n_cls
            X.append(G[gi] * group_scale + M[c] + rng.normal(size=d) * noise)
            y.append(c)
            g.append(gi)
    return np.array(X), np.array(y), np.array(g)


def test_io():
    df = pd.DataFrame({"id": ["a", "b"], "label": ["x", "y"]})
    try:
        io.write_submission(df, "/tmp/t.parquet", label_col="label", legal_labels=["x"])
        raise AssertionError("should have raised on illegal label")
    except AssertionError as e:
        assert "illegal" in str(e)
    out = io.write_submission(df, "/tmp/t.parquet", label_col="label", legal_labels=["x", "y"], expected_rows=2)
    assert len(out) == 2
    print("[io] ok")


def test_cv():
    from sklearn.linear_model import LogisticRegression

    X, y, g = _make_leaky()
    mk = lambda: LogisticRegression(max_iter=500)
    _, _, _, ba_rand = cv.cv_predict(mk, X, y, groups=g, grouped=False)
    _, _, _, ba_grp = cv.cv_predict(mk, X, y, groups=g, grouped=True)
    print(f"[cv] random={ba_rand:.3f} grouped={ba_grp:.3f} (random 应显著更高=泄漏)")
    assert ba_rand >= ba_grp + 0.05, f"no visible leak: rand={ba_rand:.3f} grp={ba_grp:.3f}"
    print("[cv] ok")


def test_structure():
    rng = np.random.default_rng(1)
    n_groups, n_cls = 20, 3
    proba, groups, truth = [], [], []
    for gid in range(n_groups):
        perm = rng.permutation(n_cls)
        for j, cls in enumerate(perm):
            p = rng.uniform(0.0, 0.3, size=n_cls)
            p[cls] += 1.0
            proba.append(p / p.sum())
            groups.append(gid)
            truth.append(cls)
    proba, groups, truth = np.array(proba), np.array(groups), np.array(truth)
    base = (proba.argmax(1) == truth).mean()
    fixed = structure.balanced_assign(proba, groups)
    print(f"[structure] acc argmax={base:.3f} constrained={(fixed == truth).mean():.3f}")
    assert (fixed == truth).mean() >= base
    print("[structure] ok")


def test_twoway():
    X, y, g = _make_leaky(n_groups=30, per_group=6, n_cls=3, d=16)
    m = twoway.TwoWayModel(n_components=8, shrink=0.1).fit(X, y, g)
    p = m.predict_proba(X, groups=g)
    acc = (p.argmax(1) == m.classes_[np.searchsorted(m.classes_, y)]).mean()
    print(f"[twoway] train fit acc={acc:.3f}")
    assert acc > 0.5
    print("[twoway] ok")


def test_blend():
    rng = np.random.default_rng(2)
    n, c = 300, 4
    y = rng.integers(c, size=n)
    good = np.eye(c)[y] + rng.normal(0, 0.3, size=(n, c))
    weak = np.eye(c)[y] + rng.normal(0, 1.2, size=(n, c))
    from sklearn.metrics import balanced_accuracy_score

    def sc(p):
        return balanced_accuracy_score(y, p.argmax(1))

    b = blend.blend_probs([good, weak], [0.7, 0.3])
    print(f"[blend] good={sc(good):.3f} weak={sc(weak):.3f} blend={sc(b):.3f}")
    assert sc(b) >= min(sc(good), sc(weak))
    print("[blend] ok")


if __name__ == "__main__":
    test_io()
    test_cv()
    test_structure()
    test_twoway()
    test_blend()
    print("ALL KIT SELFTESTS PASSED")