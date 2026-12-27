"""Independent reimplementation for E001 practice task T2.

Reference to compare against (read-only): ref/unpacked/0814-four-wcal-glm060/prompt_dp.py
Scope: exact posterior over injective assignments of n rows to C labels, with an
optional terminal score that depends on the unordered label set of the final
n-subset. This version uses a plain dictionary DP over bitmasks; it is written
for study clarity, not for the C=18 production-scale runtime.
"""

from __future__ import annotations

import math
from typing import Callable

import numpy as np


def _validate(unary):
    scores = np.asarray(unary, dtype=np.float64)
    if scores.ndim != 2:
        raise ValueError("unary must be a 2-D array")
    n, classes = scores.shape
    if not (1 <= n <= classes <= 18) or not np.isfinite(scores).all():
        raise ValueError("Expected 1 to 18 rows, at least as many labels, and finite scores")
    return scores


def distinct_marginals(unary, terminal: Callable[[np.ndarray], np.ndarray] | None = None):
    """Return row probabilities for injective assignments.

    unary: (n, C) scores for assigning row r to label j.
    terminal: optional callable on a (num_subsets, n) int array of used labels
              (labels sorted ascending in each row); returns one adjustment per
              subset. Mirrors the reference API so gaussian_log_marginals can be
              checked against the same implementation.
    """
    scores = _validate(unary)
    n, classes = scores.shape

    # layer[r] maps subset mask of size r -> log total weight of all injective
    # assignments of rows 0..r-1 onto that subset.
    layers = [{0: 0.0}]
    for row in range(n):
        prev = layers[-1]
        cur: dict[int, float] = {}
        for mask, logz in prev.items():
            for label in range(classes):
                bit = 1 << label
                if mask & bit:
                    continue
                new_mask = mask | bit
                candidate = logz + scores[row, label]
                if new_mask in cur:
                    cur[new_mask] = float(np.logaddexp(cur[new_mask], candidate))
                else:
                    cur[new_mask] = candidate
        layers.append(cur)

    final_masks = sorted(layers[n])
    if not final_masks:
        raise ValueError("no injective assignment over the requested labels")

    final_log = np.array([layers[n][m] for m in final_masks], dtype=np.float64)
    if terminal is not None:
        used = np.array(
            [[label for label in range(classes) if (m >> label) & 1] for m in final_masks],
            dtype=np.int32,
        )
        adjustment = np.asarray(terminal(used), dtype=np.float64)
        if adjustment.shape != (len(final_masks),):
            raise ValueError("terminal must return one value per final subset")
        final_log = final_log + adjustment

    final_log -= final_log.max()
    post = np.exp(final_log)
    post /= post.sum()

    # Backward flow: split each subset's posterior mass among its last label.
    flow = {m: float(post[i]) for i, m in enumerate(final_masks)}
    result = np.zeros_like(scores, dtype=np.float64)
    for row in range(n - 1, -1, -1):
        prev_layer = layers[row]
        cur_layer = layers[row + 1]
        next_flow: dict[int, float] = {}
        for mask, mass in flow.items():
            for label in range(classes):
                bit = 1 << label
                if not (mask & bit):
                    continue
                prev_mask = mask ^ bit
                # Log ratio for the edge (prev_mask --label--> mask).
                edge_log = prev_layer[prev_mask] + scores[row, label] - cur_layer[mask]
                weight = mass * math.exp(edge_log)
                result[row, label] += weight
                next_flow[prev_mask] = next_flow.get(prev_mask, 0.0) + weight
        flow = next_flow
    return result


def gaussian_log_marginals(U, centers, lam, temperature=1.0):
    """Integrate a shared diagonal Gaussian prompt effect (exercise parity)."""
    if temperature <= 0:
        raise ValueError("Temperature must be positive")
    u = np.asarray(U, dtype=np.float64)
    m = np.asarray(centers, dtype=np.float64)
    n = len(u)
    gamma = lam / (1 + n * lam)
    linear = m @ (gamma * u.sum(axis=0))
    unary = (u @ m.T - 0.5 * (m * m).sum(axis=1) - linear) / temperature
    gram = (m * gamma) @ m.T

    def terminal(used):
        if n == len(m):
            return np.zeros(len(used), dtype=np.float64)
        bonus = np.zeros(len(used), dtype=np.float64)
        for cls in used.T:
            bonus += gram[cls[:, None], used].sum(axis=1)
        return 0.5 * bonus / temperature

    return np.log(np.maximum(distinct_marginals(unary, terminal), 1e-300))
