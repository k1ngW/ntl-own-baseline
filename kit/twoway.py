"""双向效应模型（类别 + 组）：把干扰因素显式建模。

解决什么问题：文本同时带"谁写的"（类别）和"在回答什么"（组/prompt）两种变异，
  后者是干扰。直接做 PCA 或分类，主成分会被干扰方向占满。
什么假设：两种效应近似可加（mu[class] + P[group]），噪声近似高斯。
怎么验证：与"降维前不扣组均值"的版本比分组 CV；组内一致性是否提升。
"""
from __future__ import annotations

import numpy as np


def log_softmax(L: np.ndarray) -> np.ndarray:
    m = L.max(axis=1, keepdims=True)
    return L - (m + np.log(np.exp(L - m).sum(axis=1, keepdims=True)))


def shrink_cov(S: np.ndarray, alpha: float) -> np.ndarray:
    """Ledoit-Wolf 式各向同性收缩：高维小样本下协方差病态，必须收缩。"""
    d = S.shape[0]
    return (1.0 - alpha) * S + alpha * (np.trace(S) / d) * np.eye(d)


def two_way(Z: np.ndarray, y_codes: np.ndarray, ginv: np.ndarray, n_groups: int, iters: int = 4):
    """交替估计 mu[class] 与 P[group]。返回 (mu, P)。"""
    n_cls = int(y_codes.max()) + 1
    mu = np.zeros((n_cls, Z.shape[1]))
    P = np.zeros((n_groups, Z.shape[1]))
    cnt = np.maximum(np.bincount(ginv, minlength=n_groups).astype(float), 1.0)
    for _ in range(iters):
        R = Z - P[ginv]                       # 扣组效应后估类别均值
        for c in range(n_cls):
            m = y_codes == c
            if m.any():
                mu[c] = R[m].mean(axis=0)
        R = Z - mu[y_codes]                   # 扣类别效应后估组均值
        P = np.zeros_like(P)
        np.add.at(P, ginv, R)
        P /= cnt[:, None]
    return mu, P


class TwoWayModel:
    """去组均值 PCA + 双向效应 + 收缩协方差的判别模型（LDA 形式）。"""

    def __init__(self, n_components: int = 256, shrink: float = 0.1):
        self.d = n_components
        self.shrink = shrink

    # -- 内部：标准化 + 可选扣组均值 + 投影
    def _transform(self, X, groups=None):
        Xs = (np.asarray(X, dtype=np.float64) - self.mx_) / self.sx_
        Z = Xs @ self.V_
        if groups is not None:
            gu, ginv = np.unique(np.asarray(groups), return_inverse=True)
            Pm = np.zeros((len(gu), Z.shape[1]))
            np.add.at(Pm, ginv, Z)
            Pm /= np.maximum(np.bincount(ginv, minlength=len(gu)), 1)[:, None]
            Z = Z - Pm[ginv]
        return Z

    def fit(self, X, y, groups):
        X = np.asarray(X, dtype=np.float64)
        self.mx_ = X.mean(axis=0)
        sx = X.std(axis=0)
        self.sx_ = np.where(sx > 1e-8, sx, 1.0)
        Xs = (X - self.mx_) / self.sx_

        gu, ginv = np.unique(np.asarray(groups), return_inverse=True)
        Pm = np.zeros((len(gu), Xs.shape[1]))
        np.add.at(Pm, ginv, Xs)
        Pm /= np.maximum(np.bincount(ginv, minlength=len(gu)), 1)[:, None]
        R = Xs - Pm[ginv]                     # 关键：降维前先扣组均值

        n_comp = int(min(self.d, max(1, R.shape[0] - len(gu) - 1), R.shape[1]))
        _, _, Vt = np.linalg.svd(R, full_matrices=False)
        self.V_ = Vt[:n_comp].T

        self.classes_ = np.unique(y)
        codes = np.searchsorted(self.classes_, y)
        self.ginv_ = ginv
        Z = Xs @ self.V_
        self.mu_, self.P_ = two_way(Z, codes, ginv, len(gu))

        E = Z - self.mu_[codes] - self.P_[ginv]
        S = np.atleast_2d(np.cov(E, rowvar=False))
        self.Sinv_ = np.linalg.pinv(shrink_cov(S, self.shrink))
        return self

    def decision_function(self, X, groups=None):
        Z = self._transform(X, groups)
        MU = self.mu_
        return Z @ self.Sinv_ @ MU.T - 0.5 * np.einsum("cj,jk,ck->c", MU, self.Sinv_, MU)[None, :]

    def predict_proba(self, X, groups=None):
        return np.exp(log_softmax(self.decision_function(X, groups)))

    def predict(self, X, groups=None):
        return self.classes_[self.decision_function(X, groups).argmax(axis=1)]
