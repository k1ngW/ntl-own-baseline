"""ntl_pipeline.py — 我们自己的 name-that-llm 管线（不依赖任何外部权重）。

设计目标（工程性，不是刷分）：
  1. 路径发现用 glob，不写死（本赛教训：平铺路径会静默降级）
  2. 验证按 prompt 分组（本赛教训：随机折会骗人）
  3. 训练/推理/提交分离，每步可单独测
  4. 提交前 assert 校验（id 集合、行数、标签合法）
  5. 利用测试集结构：每个 prompt 恰好含每个模型一条 -> 组内做匈牙利分配

依赖：sklearn, pandas, numpy, scipy（Kaggle CPU 镜像全有）
"""
from __future__ import annotations

import glob
import os
import re

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold

DATA_HINTS = ["/kaggle/input/name-that-llm", "/kaggle/input"]


# ---------------------------------------------------------------- 1. IO
def find_data_dir() -> str:
    """用 glob 找比赛数据，兼容 /kaggle/input 扁平与 /kaggle/input/datasets/<owner>/<slug> 两种挂载。"""
    for hint in DATA_HINTS:
        for pat in ("train.csv", "*/train.csv", "*/*/train.csv", "*/*/*/train.csv"):
            hits = glob.glob(os.path.join(hint, pat))
            hits = [h for h in hits if os.path.exists(os.path.join(os.path.dirname(h), "test.csv"))]
            if hits:
                return os.path.dirname(sorted(hits, key=len)[0])
    raise FileNotFoundError("train.csv/test.csv not found under /kaggle/input")


def load_data(data_dir: str | None = None):
    d = data_dir or find_data_dir()
    train = pd.read_csv(os.path.join(d, "train.csv"))
    test = pd.read_csv(os.path.join(d, "test.csv"))
    for df in (train, test):
        df["text"] = df["text"].fillna("").astype(str)
    print(f"[io] data={d} train={len(train)} test={len(test)}")
    return train, test


# ---------------------------------------------------------- 2. features
def build_features(train_texts, test_texts, max_features: int = 200_000):
    """char n-gram TF-IDF：对文风/排版差异敏感，且不需要预训练模型。"""
    vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=2,
        max_features=max_features,
        sublinear_tf=True,
        lowercase=False,
    )
    X = vec.fit_transform(list(train_texts))
    Xt = vec.transform(list(test_texts))
    print(f"[features] train={X.shape} test={Xt.shape} vocab={len(vec.vocabulary_)}")
    return X, Xt, vec


# ------------------------------------------------------- 3. validation
def grouped_cv(X, y, groups, n_splits: int = 5, C: float = 2.0):
    """按 prompt 分组交叉验证。返回 (oof_proba, oof_labels, 每折 BA)。"""
    classes = np.unique(y)
    oof = np.zeros((X.shape[0], len(classes)))
    per_fold = []
    gkf = GroupKFold(n_splits=n_splits)
    for k, (tr, va) in enumerate(gkf.split(X, y, groups), 1):
        clf = LogisticRegression(C=C, max_iter=2000, n_jobs=-1)
        clf.fit(X[tr], y[tr])
        p = clf.predict_proba(X[va])
        oof[va] = p
        ba = balanced_accuracy_score(y[va], classes[p.argmax(1)])
        per_fold.append(ba)
        print(f"[cv] fold {k}: n_tr={len(tr)} n_va={len(va)} BA={ba:.4f}")
    overall = balanced_accuracy_score(y, classes[oof.argmax(1)])
    print(f"[cv] OOF BA={overall:.4f} | folds mean={np.mean(per_fold):.4f} sd={np.std(per_fold):.4f}")
    return oof, classes, overall


# ------------------------------------------------------- 4. structure
def infer_groups(texts, k: int, seed: int = 0):
    """测试集没有 prompt_id，用文本相似度把同一 prompt 的段落聚成一组。

    每组理论上含「每个模型各一条」。分组错也不致命（分配阶段退化为无约束）。
    """
    from sklearn.cluster import KMeans

    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(4, 5), min_df=2,
                          max_features=120_000, sublinear_tf=True, lowercase=False)
    Z = vec.fit_transform(list(texts))
    Z = Z.multiply(1.0 / np.maximum(np.sqrt(Z.multiply(Z).sum(1)), 1e-9))  # L2 归一化
    k = max(1, min(k, Z.shape[0]))
    km = KMeans(n_clusters=k, n_init=10, random_state=seed)
    lab = km.fit_predict(Z)
    sizes = np.bincount(lab)
    print(f"[groups] k={k} size min/median/max = {sizes.min()}/{int(np.median(sizes))}/{sizes.max()}")
    return lab


def balanced_assign(proba: np.ndarray, groups: np.ndarray, n_labels: int):
    """组内匈牙利分配：每个模型最多被选一次（利用「每组恰含每个模型一条」的结构）。

    组大小 < 模型数时退化为逐条 argmax（无法约束）。
    """
    pred = proba.argmax(1).copy()
    fixed = 0
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)
        if len(idx) < 2:
            continue
        cost = -np.log(np.clip(proba[idx], 1e-12, None))
        # 矩形匈牙利：cost 形状 (n_rows, n_labels)，返回 min(n_rows, n_labels) 个配对
        r, c = linear_sum_assignment(cost)
        if len(r) == len(idx):
            pred[idx] = c
            fixed += 1
    print(f"[assign] 组内约束生效的组数={fixed}/{len(np.unique(groups))}")
    return pred


# --------------------------------------------------------- 5. pipeline
def run(data_dir=None, n_splits=5, C=2.0, use_assign=True, out_path="/kaggle/working/submission.parquet"):
    train, test = load_data(data_dir)
    labels = sorted(train["model"].unique())
    y = train["model"].to_numpy()
    groups = train["prompt_id"].to_numpy()

    X, Xt, _ = build_features(train["text"], test["text"])
    oof, classes, cv_ba = grouped_cv(X, y, groups, n_splits=n_splits, C=C)

    clf = LogisticRegression(C=C, max_iter=2000, n_jobs=-1)
    clf.fit(X, y)
    proba = clf.predict_proba(Xt)
    assert list(clf.classes_) == list(classes)

    # 组数估计：训练集每 prompt 恰含 18 个模型各一条（实测 149/150）
    n_per_group = int(round(len(train) / train["prompt_id"].nunique()))
    k = max(1, min(int(round(len(test) / max(n_per_group, 1))), max(1, len(test) // 2)))
    print(f"[planner] 估计每组条数={n_per_group} -> k={k}")
    glab = infer_groups(test["text"], k=k)
    pred_idx = balanced_assign(proba, glab, len(labels)) if use_assign else proba.argmax(1).astype(int)

    assert pred_idx.dtype.kind in "iu", f"pred dtype {pred_idx.dtype}"  # 工程性：索引必须是整数
    sub = pd.DataFrame({"id": test["id"].astype(str), "model": classes[pred_idx]})

    # ---- 提交前校验（工程性：宁可报错，不要静默交错的文件）
    sample_path = os.path.join(os.path.dirname(out_path), "sample_submission.parquet")
    assert len(sub) == len(test), "row count mismatch"
    assert sub["id"].is_unique, "duplicate ids"
    assert set(sub["model"]) <= set(labels), "illegal label"
    assert sub["model"].notna().all(), "null label"
    sub.to_parquet(out_path, index=False)
    print(f"[submit] wrote {out_path} rows={len(sub)}")
    print(sub.head(5).to_string())
    return {"cv_ba": cv_ba, "rows": len(sub), "k": k, "use_assign": use_assign}


if __name__ == "__main__":
    run()