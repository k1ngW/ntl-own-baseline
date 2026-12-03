"""分组交叉验证。

解决什么问题：同一组（这里是同一 prompt）的样本高度同源，随机 K 折会把
  同源信息漏进验证集，使 CV 远高于真实水平。
什么假设：存在一个 group 列，组内相关、组间独立。
怎么验证：同一模型在随机折与分组折上的差距；差距大说明确实有泄漏。
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold, KFold


def cv_predict(make_model, X, y, groups=None, n_splits: int = 5, grouped: bool = True):
    """返回 (oof_proba, classes, 每折分数, OOF 分数)。"""
    classes = np.unique(y)
    oof = np.zeros((X.shape[0], len(classes)))
    splitter = GroupKFold(n_splits=n_splits) if grouped else KFold(n_splits=n_splits, shuffle=True, random_state=0)
    splits = splitter.split(X, y, groups) if grouped else splitter.split(X, y)
    folds = []
    for tr, va in splits:
        m = make_model()
        m.fit(X[tr], y[tr])
        oof[va] = m.predict_proba(X[va])
        folds.append(balanced_accuracy_score(y[va], classes[oof[va].argmax(1)]))
    overall = balanced_accuracy_score(y, classes[oof.argmax(1)])
    return oof, classes, np.array(folds), overall
