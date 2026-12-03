"""Tests for statistical utilities."""

from collections.abc import Callable, Sequence
from functools import partial

import pytest

from ds_prep.errors import (
    DegenerateTestError,
    DsPrepError,
    InvalidInputError,
)
from ds_prep.stats_utils import (
    Alternative,
    proportion_ci,
    two_prop_ztest,
    welch_ttest,
)

# Two-proportion z-test


def test_two_prop_ztest_result() -> None:
    res = two_prop_ztest(100, 1000, 120, 1000)

    # Reference: direct calculation from observed counts.
    assert res.p_control == pytest.approx(0.10)
    assert res.p_treatment == pytest.approx(0.12)
    assert res.diff == pytest.approx(0.02)

    # Reference: statsmodels.stats.proportion.proportions_ztest.
    assert res.z_statistic == pytest.approx(1.4293008498)
    assert res.p_value == pytest.approx(0.1529177819)

    # Reference: hand calculation using pooled and unpooled variance.
    assert res.test_standard_error == pytest.approx(0.0139928553)
    assert res.ci_standard_error == pytest.approx(0.0139857070)

    # Reference: statsmodels confint_proportions_2indep(method="wald").
    assert res.ci_low == pytest.approx(-0.0074114820)
    assert res.ci_high == pytest.approx(0.0474114820)

    assert res.confidence_level == pytest.approx(0.95)
    assert res.alternative == "two-sided"


@pytest.mark.parametrize(
    ("alternative", "expected_p"),
    [
        # Reference: statsmodels proportions_ztest.
        ("two-sided", 0.1529177819),
        ("greater", 0.0764588909),
        ("less", 0.9235411091),
    ],
)
def test_two_prop_ztest_alternatives(
    alternative: Alternative,
    expected_p: float,
) -> None:
    res = two_prop_ztest(
        100,
        1000,
        120,
        1000,
        alternative=alternative,
    )

    assert res.p_value == pytest.approx(expected_p)
    assert res.alternative == alternative

    # Confidence interval remains two-sided for every alternative.
    assert res.ci_low == pytest.approx(-0.0074114820)
    assert res.ci_high == pytest.approx(0.0474114820)


@pytest.mark.parametrize(
    ("x_c", "n_c", "x_t", "n_t"),
    [
        (-1, 100, 10, 100),
        (101, 100, 10, 100),
        (0, 0, 10, 100),
        (0, -1, 10, 100),
        (10, 100, -1, 100),
        (10, 100, 101, 100),
        (10, 100, 0, 0),
        (10, 100, 0, -1),
    ],
)
def test_two_prop_ztest_invalid_counts(
    x_c: int,
    n_c: int,
    x_t: int,
    n_t: int,
) -> None:
    with pytest.raises(InvalidInputError):
        two_prop_ztest(x_c, n_c, x_t, n_t)


@pytest.mark.parametrize(
    ("x_c", "n_c", "x_t", "n_t"),
    [
        pytest.param(0, 50, 0, 50, id="both-zero"),
        pytest.param(50, 50, 50, 50, id="both-one"),
        pytest.param(0, 50, 50, 50, id="zero-to-one"),
        pytest.param(50, 50, 0, 50, id="one-to-zero"),
    ],
)
def test_two_prop_ztest_degenerate(
    x_c: int,
    n_c: int,
    x_t: int,
    n_t: int,
) -> None:
    with pytest.raises(DegenerateTestError):
        two_prop_ztest(x_c, n_c, x_t, n_t)


# Welch's t-test


def test_welch_ttest_result() -> None:
    res = welch_ttest(
        [1, 2, 3, 4, 5],
        [2, 3, 4, 5, 6],
    )

    # Reference: direct calculation of sample means and difference.
    assert res.mean_control == pytest.approx(3.0)
    assert res.mean_treatment == pytest.approx(4.0)
    assert res.diff == pytest.approx(1.0)

    # Reference: scipy.stats.ttest_ind(equal_var=False).
    assert res.t_statistic == pytest.approx(1.0)
    assert res.p_value == pytest.approx(0.3465935071)
    assert res.degrees_of_freedom == pytest.approx(8.0)

    # Reference: sqrt(2.5 / 5 + 2.5 / 5).
    assert res.standard_error == pytest.approx(1.0)

    # Reference: SciPy TtestResult.confidence_interval().
    assert res.ci_low == pytest.approx(-1.3060041352)
    assert res.ci_high == pytest.approx(3.3060041352)

    assert res.confidence_level == pytest.approx(0.95)
    assert res.alternative == "two-sided"


@pytest.mark.parametrize(
    ("alternative", "expected_p"),
    [
        # Reference: scipy.stats.ttest_ind(equal_var=False).
        ("two-sided", 0.3465935071),
        ("greater", 0.1732967535),
        ("less", 0.8267032465),
    ],
)
def test_welch_ttest_alternatives(
    alternative: Alternative,
    expected_p: float,
) -> None:
    res = welch_ttest(
        [1, 2, 3, 4, 5],
        [2, 3, 4, 5, 6],
        alternative=alternative,
    )

    assert res.p_value == pytest.approx(expected_p)
    assert res.alternative == alternative

    # Confidence interval remains two-sided for every alternative.
    assert res.ci_low == pytest.approx(-1.3060041352)
    assert res.ci_high == pytest.approx(3.3060041352)


@pytest.mark.parametrize(
    ("control", "treatment"),
    [
        ([], [1, 2, 3]),
        ([1], [1, 2, 3]),
        ([1, 2, 3], []),
        ([1, 2, 3], [1]),
        ([1, float("nan")], [1, 2]),
        ([1, float("inf")], [1, 2]),
        ([1, float("-inf")], [1, 2]),
        ([1, 2], [1, float("nan")]),
        ([1, 2], [1, float("inf")]),
        ([1, 2], [1, float("-inf")]),
    ],
)
def test_welch_ttest_invalid_samples(
    control: Sequence[float],
    treatment: Sequence[float],
) -> None:
    with pytest.raises(InvalidInputError):
        welch_ttest(control, treatment)


def test_welch_ttest_invalid_dimensions() -> None:
    # Deliberately violate the input type to test runtime validation.
    with pytest.raises(InvalidInputError):
        welch_ttest(
            [[1, 2], [3, 4]],  # type: ignore[list-item]
            [1, 2],
        )


@pytest.mark.parametrize(
    ("control", "treatment"),
    [
        pytest.param(
            [1, 1, 1],
            [1, 1, 1],
            id="identical-constant-samples",
        ),
        pytest.param(
            [1, 1, 1],
            [2, 2, 2],
            id="different-constant-samples",
        ),
        pytest.param(
            [0.1] * 7,
            [0.3] * 10,
            id="floating-point-constant-samples",
        ),
    ],
)
def test_welch_ttest_degenerate(
    control: Sequence[float],
    treatment: Sequence[float],
) -> None:
    with pytest.raises(DegenerateTestError):
        welch_ttest(control, treatment)


def test_welch_ttest_one_constant_sample() -> None:
    res = welch_ttest([1, 1, 1], [1, 2, 3])

    # Reference: hand calculation.
    # Means: 1 and 2; sample variances: 0 and 1.
    # SE = sqrt(1 / 3); df = 2; t = sqrt(3).
    assert res.diff == pytest.approx(1.0)
    assert res.standard_error == pytest.approx(0.5773502692)
    assert res.degrees_of_freedom == pytest.approx(2.0)
    assert res.t_statistic == pytest.approx(1.7320508076)


# Proportion confidence interval


def test_proportion_ci_result() -> None:
    res = proportion_ci(120, 1000)

    # Reference: observed proportion = 120 / 1000.
    assert res.proportion == pytest.approx(0.12)

    # Reference: statsmodels proportion_confint(method="normal").
    assert res.ci_low == pytest.approx(0.0998590454)
    assert res.ci_high == pytest.approx(0.1401409546)

    assert res.confidence_level == pytest.approx(0.95)
    assert res.method == "normal"


def test_proportion_ci_not_clipped() -> None:
    res = proportion_ci(2, 20)

    # Reference: hand calculation of the unclipped Wald interval.
    # 0.1 +/- 1.9599639845 * sqrt(0.1 * 0.9 / 20).
    assert res.proportion == pytest.approx(0.10)
    assert res.ci_low == pytest.approx(-0.0314783811)
    assert res.ci_high == pytest.approx(0.2314783811)


@pytest.mark.parametrize(
    ("x", "n"),
    [
        (-1, 100),
        (101, 100),
        (0, 0),
        (0, -1),
    ],
)
def test_proportion_ci_invalid_counts(x: int, n: int) -> None:
    with pytest.raises(InvalidInputError):
        proportion_ci(x, n)


@pytest.mark.parametrize(
    ("x", "n"),
    [
        (0, 100),
        (100, 100),
    ],
)
def test_proportion_ci_degenerate(x: int, n: int) -> None:
    with pytest.raises(DegenerateTestError):
        proportion_ci(x, n)


# Shared parameter validation


@pytest.mark.parametrize(
    "fn",
    [
        pytest.param(
            partial(two_prop_ztest, 100, 1000, 120, 1000),
            id="two_prop_ztest",
        ),
        pytest.param(
            partial(welch_ttest, [1, 2, 3], [2, 3, 4]),
            id="welch_ttest",
        ),
    ],
)
@pytest.mark.parametrize(
    "alternative",
    ["invalid", "", "GREATER", "two_sided"],
)
def test_invalid_alternative(
    fn: Callable[..., object],
    alternative: str,
) -> None:
    with pytest.raises(InvalidInputError):
        fn(alternative=alternative)


@pytest.mark.parametrize(
    "fn",
    [
        pytest.param(
            partial(two_prop_ztest, 100, 1000, 120, 1000),
            id="two_prop_ztest",
        ),
        pytest.param(
            partial(welch_ttest, [1, 2, 3], [2, 3, 4]),
            id="welch_ttest",
        ),
        pytest.param(
            partial(proportion_ci, 120, 1000),
            id="proportion_ci",
        ),
    ],
)
@pytest.mark.parametrize(
    "confidence_level",
    [
        -0.1,
        0.0,
        1.0,
        1.1,
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_invalid_confidence_level(
    fn: Callable[..., object],
    confidence_level: float,
) -> None:
    with pytest.raises(InvalidInputError):
        fn(confidence_level=confidence_level)


# Exception hierarchy


@pytest.mark.parametrize(
    "exception_type",
    [ValueError, DsPrepError],
)
def test_invalid_input_error_hierarchy(
    exception_type: type[Exception],
) -> None:
    with pytest.raises(exception_type) as exc_info:
        proportion_ci(-1, 100)

    assert isinstance(exc_info.value, InvalidInputError)


def test_degenerate_error_hierarchy() -> None:
    with pytest.raises(DegenerateTestError) as exc_info:
        proportion_ci(0, 100)

    assert isinstance(exc_info.value, DsPrepError)
    assert not isinstance(exc_info.value, ValueError)
