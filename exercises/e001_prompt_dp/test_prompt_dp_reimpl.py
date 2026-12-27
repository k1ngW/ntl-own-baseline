"""Unit tests for E001 T2 reimplementation (small synthetic arrays only)."""

from __future__ import annotations

import itertools
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
REF = REPO / "ref" / "unpacked" / "0814-four-wcal-glm060"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REF))

import prompt_dp_reimpl as reimpl  # noqa: E402
import prompt_dp as reference  # noqa: E402


def brute_force(unary, terminal=None):
    scores = np.asarray(unary, dtype=np.float64)
    n, classes = scores.shape
    entries = []
    for perm in itertools.permutations(range(classes), n):
        value = sum(scores[r, perm[r]] for r in range(n))
        if terminal is not None:
            used = np.array([sorted(perm)], dtype=np.int32)
            value += float(np.asarray(terminal(used))[0])
        entries.append((perm, value))
    peak = max(v for _, v in entries)
    weights = np.array([np.exp(v - peak) for _, v in entries])
    weights /= weights.sum()
    result = np.zeros_like(scores)
    for (perm, _), weight in zip(entries, weights):
        for row, label in enumerate(perm):
            result[row, label] += weight
    return result


class PromptDpReimplTests(unittest.TestCase):
    def test_matches_bruteforce_small(self):
        rng = np.random.default_rng(7)
        for n, classes in ((2, 3), (3, 5), (4, 4)):
            unary = rng.normal(size=(n, classes))
            np.testing.assert_allclose(reimpl.distinct_marginals(unary), brute_force(unary), atol=1e-12)
            weights = rng.normal(size=classes)

            def terminal(used):
                return weights[used].sum(axis=1)

            np.testing.assert_allclose(
                reimpl.distinct_marginals(unary, terminal),
                brute_force(unary, terminal),
                atol=1e-12,
            )

    def test_matches_reference_with_and_without_terminal(self):
        rng = np.random.default_rng(11)
        for n, classes in ((4, 6), (5, 8), (6, 9)):
            unary = rng.normal(size=(n, classes))
            np.testing.assert_allclose(
                reimpl.distinct_marginals(unary),
                reference.distinct_marginals(unary),
                atol=1e-12,
            )
            weights = rng.normal(size=classes)

            def terminal(used):
                return weights[used].sum(axis=1)

            np.testing.assert_allclose(
                reimpl.distinct_marginals(unary, terminal),
                reference.distinct_marginals(unary, terminal),
                atol=1e-12,
            )

    def test_gaussian_parity(self):
        rng = np.random.default_rng(19)
        for n, classes, dim in ((3, 5, 4), (4, 6, 7)):
            U = rng.normal(size=(n, dim))
            centers = rng.normal(size=(classes, dim))
            lam = 0.2
            np.testing.assert_allclose(
                reimpl.gaussian_log_marginals(U, centers, lam),
                reference.gaussian_log_marginals(U, centers, lam),
                atol=1e-11,
            )

    def test_rows_sum_to_one(self):
        rng = np.random.default_rng(23)
        result = reimpl.distinct_marginals(rng.normal(size=(5, 8)))
        np.testing.assert_allclose(result.sum(axis=1), np.ones(5), atol=1e-12)
        self.assertAlmostEqual(float(result.sum()), 5.0, places=12)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            reimpl.distinct_marginals(np.zeros((3, 2)))
        bad = np.zeros((2, 3))
        bad[0, 0] = np.nan
        with self.assertRaises(ValueError):
            reimpl.distinct_marginals(bad)
        with self.assertRaises(ValueError):
            reimpl.gaussian_log_marginals(np.zeros((1, 2)), np.zeros((2, 2)), 0.1, temperature=0)


if __name__ == "__main__":
    unittest.main()
