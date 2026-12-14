import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy import stats as scipy_stats
from statsmodels.stats.contingency_tables import mcnemar as statsmodels_mcnemar

from slm_es.stats import (
    difference_of_differences,
    difference_of_means,
    mcnemar,
    mean_over_items,
    paired_bootstrap_ci,
    paired_minimum_detectable_effect,
)

RESAMPLES = 20_000
TOLERANCE = 0.015


def bools(*values: int) -> np.ndarray:
    return np.array(values, dtype=bool)


def correctness(rng: np.random.Generator, n: int, accuracy: float) -> np.ndarray:
    return rng.random(n) < accuracy


def test_mcnemar_hand_computed() -> None:
    first = bools(1, 1, 1, 0, 1, 1)
    second = bools(0, 0, 0, 1, 1, 0)
    result = mcnemar(first, second)
    assert (result.first_only, result.second_only) == (4, 1)
    assert result.p_exact == pytest.approx(2 * 6 / 32)
    assert result.p_mid == pytest.approx(2 * 6 / 32 - 5 / 32)


def test_mcnemar_without_discordant_pairs() -> None:
    result = mcnemar(bools(1, 0), bools(1, 0))
    assert (result.p_exact, result.p_mid) == (1.0, 1.0)


def test_mcnemar_balanced_discordance_caps_at_one() -> None:
    result = mcnemar(bools(1, 0), bools(0, 1))
    assert result.p_exact == 1.0
    assert result.p_mid == 1.0


@settings(max_examples=60, deadline=None)
@given(
    pairs=st.lists(st.tuples(st.booleans(), st.booleans()), min_size=1, max_size=80),
)
def test_exact_mcnemar_matches_statsmodels(pairs: list[tuple[bool, bool]]) -> None:
    first = np.array([a for a, _ in pairs])
    second = np.array([b for _, b in pairs])
    result = mcnemar(first, second)
    table = [
        [int(np.sum(first & second)), result.first_only],
        [result.second_only, int(np.sum(~first & ~second))],
    ]
    expected = statsmodels_mcnemar(table, exact=True).pvalue
    assert result.p_exact == pytest.approx(min(1.0, expected))
    assert result.p_mid <= result.p_exact


def test_accuracy_ci_matches_scipy_percentile_bootstrap() -> None:
    sample = correctness(np.random.default_rng(1), 250, 0.6)
    ours = paired_bootstrap_ci(
        (sample,), mean_over_items, np.random.default_rng(2), RESAMPLES, 0.95
    )
    reference = scipy_stats.bootstrap(
        (sample.astype(float),),
        np.mean,
        n_resamples=RESAMPLES,
        confidence_level=0.95,
        method="percentile",
        rng=np.random.default_rng(3),
    ).confidence_interval
    assert ours.low == pytest.approx(reference.low, abs=TOLERANCE)
    assert ours.high == pytest.approx(reference.high, abs=TOLERANCE)


def test_paired_gap_ci_matches_scipy_paired_bootstrap() -> None:
    rng = np.random.default_rng(4)
    english = correctness(rng, 250, 0.6)
    spanish = english & (rng.random(250) < 0.85)
    ours = paired_bootstrap_ci(
        (spanish, english), difference_of_means, np.random.default_rng(5), RESAMPLES, 0.95
    )

    def gap(a: np.ndarray, b: np.ndarray, axis: int) -> np.ndarray:
        return np.mean(a, axis=axis) - np.mean(b, axis=axis)

    reference = scipy_stats.bootstrap(
        (spanish.astype(float), english.astype(float)),
        gap,
        paired=True,
        vectorized=True,
        n_resamples=RESAMPLES,
        confidence_level=0.95,
        method="percentile",
        rng=np.random.default_rng(6),
    ).confidence_interval
    assert ours.low == pytest.approx(reference.low, abs=TOLERANCE)
    assert ours.high == pytest.approx(reference.high, abs=TOLERANCE)
    assert ours.high < 0


def test_pairing_narrows_the_gap_interval() -> None:
    rng = np.random.default_rng(7)
    english = correctness(rng, 250, 0.6)
    spanish = english & (rng.random(250) < 0.9)
    paired = paired_bootstrap_ci(
        (spanish, english), difference_of_means, np.random.default_rng(8), 5000, 0.95
    )
    unpaired_half_width = 1.96 * np.sqrt(2 * 0.6 * 0.4 / 250)
    assert (paired.high - paired.low) / 2 < unpaired_half_width


def test_difference_of_differences_on_hand_values() -> None:
    a = np.array([[1.0, 1.0, 0.0, 0.0]])
    b = np.array([[1.0, 1.0, 1.0, 0.0]])
    c = np.array([[1.0, 0.0, 0.0, 0.0]])
    d = np.array([[1.0, 0.0, 0.0, 0.0]])
    assert difference_of_differences(a, b, c, d)[0] == pytest.approx(-0.25)
    assert difference_of_means(a, b)[0] == pytest.approx(-0.25)


def test_misaligned_samples_are_rejected() -> None:
    with pytest.raises(ValueError, match="aligned"):
        paired_bootstrap_ci(
            (bools(1, 0), bools(1)), difference_of_means, np.random.default_rng(0), 10, 0.95
        )


def test_minimum_detectable_effect_hand_computed() -> None:
    mde = paired_minimum_detectable_effect(250, 0.2, alpha=0.05, power=0.8)
    assert mde == pytest.approx((1.959964 + 0.841621) * np.sqrt(0.2 / 250), rel=1e-5)


def test_minimum_detectable_effect_rejects_zero_discordance() -> None:
    with pytest.raises(ValueError, match="discordant_rate"):
        paired_minimum_detectable_effect(250, 0.0, alpha=0.05, power=0.8)
