"""Paired statistics for per-item correctness vectors.

All functions are pure. Correctness vectors are boolean arrays of shape
``(n_items,)`` aligned on the same items; bootstrap statistics receive
arrays of shape ``(n_resamples, n_items)`` and reduce over the last axis.
"""

from collections.abc import Callable
from dataclasses import dataclass
from math import comb, sqrt
from statistics import NormalDist

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
Statistic = Callable[..., FloatArray]


@dataclass(frozen=True)
class Interval:
    """Lower and upper bound of a confidence interval."""

    low: float
    high: float


@dataclass(frozen=True)
class McNemarResult:
    """Discordant counts and two-sided p-values of McNemar's test.

    ``first_only`` counts items correct only under the first condition,
    ``second_only`` items correct only under the second.
    """

    first_only: int
    second_only: int
    p_exact: float
    p_mid: float


def mean_over_items(values: FloatArray) -> FloatArray:
    """Mean over the last axis; accuracy when ``values`` holds 0/1."""
    return np.asarray(values.mean(axis=-1), dtype=np.float64)


def difference_of_means(first: FloatArray, second: FloatArray) -> FloatArray:
    """Paired difference of accuracies, ``mean(first) - mean(second)``."""
    return mean_over_items(first) - mean_over_items(second)


def difference_of_differences(
    first_a: FloatArray, first_b: FloatArray, second_a: FloatArray, second_b: FloatArray
) -> FloatArray:
    """Change of a paired gap: ``(first_a - first_b) - (second_a - second_b)`` in accuracy."""
    return difference_of_means(first_a, first_b) - difference_of_means(second_a, second_b)


def paired_bootstrap_ci(
    samples: tuple[BoolArray, ...],
    statistic: Statistic,
    rng: np.random.Generator,
    n_resamples: int,
    confidence: float,
) -> Interval:
    """Percentile bootstrap CI that resamples items jointly across ``samples``.

    Every resample draws ``n_items`` item indices with replacement and applies
    them to all arrays, so pairing across languages or quantisation levels is
    kept. Matches ``scipy.stats.bootstrap(..., paired=True,
    method="percentile")`` up to Monte Carlo error.

    Raises
    ------
    ValueError
        If the arrays are empty or differ in length.
    """
    lengths = {len(sample) for sample in samples}
    if len(lengths) != 1 or 0 in lengths:
        raise ValueError(f"samples must be non-empty and aligned, got lengths {sorted(lengths)}")
    n_items = lengths.pop()
    indices = rng.integers(0, n_items, size=(n_resamples, n_items))
    replicates = statistic(*(sample.astype(np.float64)[indices] for sample in samples))
    tail = (1.0 - confidence) / 2.0
    low, high = np.quantile(replicates, [tail, 1.0 - tail])
    return Interval(float(low), float(high))


def mcnemar(first: BoolArray, second: BoolArray) -> McNemarResult:
    """McNemar's test on paired correctness, exact binomial and mid-p versions.

    With ``b`` and ``c`` the discordant counts, ``n = b + c`` and
    ``k = min(b, c)``, the exact two-sided p-value is
    ``min(1, 2 P(X <= k))`` for ``X ~ Binomial(n, 1/2)`` and the mid-p value
    is ``2 P(X <= k) - P(X = k)``, capped at 1 (Fagerland, Lydersen and
    Laake, 2013). With no discordant pairs both are 1.
    """
    b = int(np.sum(first & ~second))
    c = int(np.sum(~first & second))
    n, k = b + c, min(b, c)
    if n == 0:
        return McNemarResult(b, c, 1.0, 1.0)
    point = comb(n, k) / 2**n
    lower_tail = sum(comb(n, i) for i in range(k + 1)) / 2**n
    return McNemarResult(b, c, min(1.0, 2 * lower_tail), min(1.0, 2 * lower_tail - point))


def paired_minimum_detectable_effect(
    n_items: int, discordant_rate: float, alpha: float, power: float
) -> float:
    """Smallest paired accuracy difference detectable by McNemar's test.

    Normal approximation ``(z_{1-alpha/2} + z_{power}) * sqrt(p_d / n)``,
    where ``p_d`` is the share of items on which the two conditions
    disagree; the second-order term in the effect is dropped. Returned as a
    proportion (0.05 is five accuracy points).

    Raises
    ------
    ValueError
        If ``discordant_rate`` is outside (0, 1] or ``n_items`` is not positive.
    """
    if not 0.0 < discordant_rate <= 1.0 or n_items <= 0:
        raise ValueError("need 0 < discordant_rate <= 1 and n_items > 0")
    normal = NormalDist()
    z_total = normal.inv_cdf(1.0 - alpha / 2.0) + normal.inv_cdf(power)
    return z_total * sqrt(discordant_rate / n_items)
