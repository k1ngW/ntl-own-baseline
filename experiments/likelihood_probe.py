"""实验：生成式证据（每类字符 n-gram 语言模型）是否提供额外判别力。

假设（来自 why-030-vs-073.md）：0.30 的天花板是因为证据只有「表面形式」；
换成「生成式似然」应当带来增量。大模型权重拿不到，所以用一个可复现的代理：
**为每个类别单独训练一个字符 4-gram 语言模型**，用 log p(text | class) 当特征。

三组对照（同一分组 CV，同一 prompt 不跨折）：
  A 判别式证据：char TF-IDF + 逻辑回归
  B 生成式证据：18 个类语言模型的平均对数似然，argmax 直接分类
  C 合并：TF-IDF 拼上 18 维似然特征，再训练逻辑回归
"""
from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold

N_ORDER = 4          # 字符 4-gram
ALPHA = 0.1          # add-alpha 平滑


def _grams(text: str, n: int = N_ORDER):
    """返回定长字符 n-gram 列表（无填充，边界用 \\x02\\x03 包裹）。"""
    t = chr(2) * (n - 1) + text + chr(3)
    return [t[i:i + n] for i in range(len(t) - n + 1)]


class ClassLM:
    """每类一个字符 n-gram 语言模型，add-alpha 平滑。"""

    def __init__(self, alpha: float = ALPHA, n: int = N_ORDER):
        self.alpha = alpha
        self.n = n
        self.vocab_: dict[str, int] = {}
        self.counts_: list[np.ndarray] = []
        self.totals_: np.ndarray | None = None

    def _index(self, grams):
        return [self.vocab_[g] for g in grams if g in self.vocab_]

    def fit(self, texts, y, classes):
        docs = [_grams(t, self.n) for t in texts]
        for gs in docs:
            for g in gs:
                if g not in self.vocab_:
                    self.vocab_[g] = len(self.vocab_)
        V = len(self.vocab_)
        self.counts_ = [np.zeros(V) for _ in classes]
        for gs, yi in zip(docs, y):
            ci = int(np.searchsorted(classes, yi))
            for g in gs:
                self.counts_[ci][self.vocab_[g]] += 1.0
        self.totals_ = np.array([c.sum() for c in self.counts_])
        return self

    def loglik(self, texts):
        """返回 (n, n_classes) 的平均每字符对数似然。"""
        V = len(self.vocab_)
        logp = []
        # 分母是「该类的总字符数 + alpha*V」，是标量；不能拿逐 gram 计数当分母
        logden = [float(np.log(t + self.alpha * V)) for t in self.totals_]
        lognum = [np.log(c + self.alpha) for c in self.counts_]
        for t in texts:
            idx = self._index(_grams(t, self.n))
            row = np.zeros(len(self.counts_))
            if not idx:
                logp.append(row)
                continue
            for ci in range(len(self.counts_)):
                row[ci] = (lognum[ci][idx] - logden[ci]).mean()
            logp.append(row)
        return np.array(logp)


def _tfidf(train_texts, test_texts):
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2,
                          max_features=200_000, sublinear_tf=True, lowercase=False)
    return vec.fit_transform(train_texts), vec.transform(test_texts)


def run(train, test, n_splits: int = 5):
    y = train["model"].to_numpy()
    groups = train["prompt_id"].to_numpy()
    classes = np.unique(y)
    texts = train["text"].tolist()
    print(f"[data] train={len(train)} classes={len(classes)} groups={len(np.unique(groups))}")

    res = {"A_disc": [], "B_gen": [], "C_both": []}
    for k, (tr, va) in enumerate(GroupKFold(n_splits=n_splits).split(texts, y, groups), 1):
        Xtr_txt = [texts[i] for i in tr]
        Xva_txt = [texts[i] for i in va]
        A_tr, A_va = _tfidf(Xtr_txt, Xva_txt)

        lm = ClassLM().fit(Xtr_txt, y[tr], classes)
        B_tr, B_va = lm.loglik(Xtr_txt), lm.loglik(Xva_txt)

        clf_a = LogisticRegression(C=2.0, max_iter=2000, n_jobs=-1).fit(A_tr, y[tr])
        ba_a = balanced_accuracy_score(y[va], clf_a.predict(A_va))

        ba_b = balanced_accuracy_score(y[va], classes[B_va.argmax(1)])

        import scipy.sparse as sp
        C_tr = sp.hstack([A_tr, sp.csr_matrix(B_tr)]).tocsr()
        C_va = sp.hstack([A_va, sp.csr_matrix(B_va)]).tocsr()
        clf_c = LogisticRegression(C=2.0, max_iter=2000, n_jobs=-1).fit(C_tr, y[tr])
        ba_c = balanced_accuracy_score(y[va], clf_c.predict(C_va))

        res["A_disc"].append(ba_a)
        res["B_gen"].append(ba_b)
        res["C_both"].append(ba_c)
        print(f"[fold {k}] A_disc={ba_a:.4f}  B_gen={ba_b:.4f}  C_both={ba_c:.4f}")

    print("=== 汇总 ===")
    for name, v in res.items():
        arr = np.array(v)
        print(f"{name}: mean={arr.mean():.4f} sd={arr.std():.4f}")
    d = np.array(res["C_both"]) - np.array(res["A_disc"])
    print(f"[delta] C - A = {d.mean():+.4f} (每折: {np.round(d,4).tolist()})")
    return res


if __name__ == "__main__":
    from kit.io import load_pair
    train, test = load_pair()
    run(train, test)