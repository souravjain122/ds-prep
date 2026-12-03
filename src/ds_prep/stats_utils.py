import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import NormalDist
from typing import Literal

import numpy as np
from scipy.stats import t

from ds_prep.errors import DegenerateTestError, InvalidInputError

Alternative = Literal["two-sided", "greater", "less"]
CIMethod = Literal["normal"]

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ZTestResult:
    """Two-proportion z-test results; difference (diff) is treatment - control.

    Confidence interval is always two-sided, regardless of alternative.
    """

    p_control: float
    p_treatment: float
    diff: float
    z_statistic: float
    p_value: float
    test_standard_error: float
    ci_standard_error: float
    ci_low: float
    ci_high: float
    confidence_level: float
    alternative: Alternative


@dataclass(frozen=True, slots=True)
class TTestResult:
    """Two-sample t-test results; difference (diff) is treatment - control.

    Confidence interval is always two-sided, regardless of alternative.
    """

    mean_control: float
    mean_treatment: float
    diff: float
    t_statistic: float
    p_value: float
    degrees_of_freedom: float
    standard_error: float
    ci_low: float
    ci_high: float
    confidence_level: float
    alternative: Alternative


@dataclass(frozen=True, slots=True)
class ProportionCI:
    """Normal-approximation CI for a sample proportion."""

    proportion: float
    ci_low: float
    ci_high: float
    confidence_level: float
    method: CIMethod


def _validate_arm(
    successes: int,
    trials: int,
    *,
    arm: str,
) -> None:
    if trials <= 0 or not 0 <= successes <= trials:
        raise InvalidInputError(
            f"{arm}: need 0 <= successes <= trials and trials > 0, got {successes}/{trials}",
            arm=arm,
            successes=successes,
            trials=trials,
        )


def two_prop_ztest(  # noqa: PLR0913 - standard 4-count interface
    x_c: int,
    n_c: int,
    x_t: int,
    n_t: int,
    *,
    alternative: Alternative = "two-sided",
    confidence_level: float = 0.95,
) -> ZTestResult:
    """Compare treatment and control proportions using a z-test.

    Returns rates, treatment-minus-control difference, test statistics,
    p-value, and a two-sided Wald confidence interval.

    Raises:
        InvalidInputError: If counts or configuration are invalid.
        DegenerateTestError: If pooled variance or CI standard error is zero.
    """
    # 1. Validate inputs
    _validate_arm(x_c, n_c, arm="control")
    _validate_arm(x_t, n_t, arm="treatment")

    if alternative not in ("two-sided", "greater", "less"):
        raise InvalidInputError(
            f"Invalid alternative: {alternative}",
            alternative=alternative,
        )

    if not 0 < confidence_level < 1:
        raise InvalidInputError(
            f"confidence_level must be between 0 and 1, got {confidence_level}",
            confidence_level=confidence_level,
        )

    # 2. Compute proportions and difference
    p_c = x_c / n_c
    p_t = x_t / n_t
    diff = p_t - p_c

    # 3. Pooled standard error
    pooled = (x_c + x_t) / (n_c + n_t)
    pooled_variance = pooled * (1 - pooled)

    # Exactly zero when pooled is exactly 0 or 1.
    if pooled_variance == 0:
        raise DegenerateTestError(
            f"pooled rate is {pooled} ({x_c}/{n_c} vs {x_t}/{n_t}); z-test undefined",
            pooled_rate=pooled,
            x_c=x_c,
            n_c=n_c,
            x_t=x_t,
            n_t=n_t,
        )

    test_se = math.sqrt(pooled_variance * (1 / n_c + 1 / n_t))

    # 4. Z-statistic
    z = diff / test_se

    # 5. P-value
    normal = NormalDist()

    if alternative == "two-sided":
        p_value = 2 * normal.cdf(-abs(z))
    elif alternative == "greater":
        p_value = normal.cdf(-z)
    else:
        p_value = normal.cdf(z)

    # 6. Unpooled standard error and two-sided CI
    ci_se = math.sqrt(p_c * (1 - p_c) / n_c + p_t * (1 - p_t) / n_t)

    # Exactly zero when each rate is exactly 0 or 1.
    if ci_se == 0:
        raise DegenerateTestError(
            f"unpooled SE is 0 (control {x_c}/{n_c}, treatment {x_t}/{n_t}); Wald CI undefined",
            ci_standard_error=ci_se,
            p_control=p_c,
            p_treatment=p_t,
            x_c=x_c,
            n_c=n_c,
            x_t=x_t,
            n_t=n_t,
        )

    alpha = 1 - confidence_level
    z_critical = normal.inv_cdf(1 - alpha / 2)

    ci_low = diff - z_critical * ci_se
    ci_high = diff + z_critical * ci_se

    # 7. DEBUG logging
    log.debug(
        "Two-proportion z-test: control=%.4f treatment=%.4f diff=%.4f z=%.4f p=%.6f alternative=%s",
        p_c,
        p_t,
        diff,
        z,
        p_value,
        alternative,
    )

    return ZTestResult(
        p_control=p_c,
        p_treatment=p_t,
        diff=diff,
        z_statistic=z,
        p_value=p_value,
        test_standard_error=test_se,
        ci_standard_error=ci_se,
        ci_low=ci_low,
        ci_high=ci_high,
        confidence_level=confidence_level,
        alternative=alternative,
    )


def _validate_sample(values: Sequence[float], *, arm: str) -> np.ndarray:
    arr = np.asarray(values, dtype=float)

    if arr.ndim != 1:
        raise InvalidInputError(
            f"{arm} sample must be one-dimensional",
            arm=arm,
        )

    if len(arr) < 2:
        raise InvalidInputError(
            f"{arm} sample must contain at least 2 observations, got {len(arr)}",
            arm=arm,
            n=len(arr),
        )

    invalid = ~np.isfinite(arr)

    if np.any(invalid):
        i = int(np.flatnonzero(invalid)[0])
        raise InvalidInputError(
            f"{arm}[{i}] must be finite, got {arr[i]}",
            arm=arm,
            index=i,
            value=float(arr[i]),
        )

    return arr


def welch_ttest(
    control: Sequence[float],
    treatment: Sequence[float],
    *,
    alternative: Alternative = "two-sided",
    confidence_level: float = 0.95,
) -> TTestResult:
    """Compare treatment and control means using Welch's t-test.

    Returns sample means, treatment-minus-control difference, test
    statistics, p-value, and a two-sided t-based confidence interval.

    Raises:
        InvalidInputError: If samples or configuration are invalid.
        DegenerateTestError: If both samples have zero variance.
    """
    # 1. Validate inputs
    control_arr = _validate_sample(control, arm="control")
    treatment_arr = _validate_sample(treatment, arm="treatment")

    if alternative not in ("two-sided", "greater", "less"):
        raise InvalidInputError(
            f"Invalid alternative: {alternative}",
            alternative=alternative,
        )

    if not 0 < confidence_level < 1:
        raise InvalidInputError(
            f"confidence_level must be between 0 and 1, got {confidence_level}",
            confidence_level=confidence_level,
        )

    # 2. Compute sample means and variances
    n_c = len(control_arr)
    n_t = len(treatment_arr)

    mean_c = np.mean(control_arr)
    mean_t = np.mean(treatment_arr)

    # Explicitly handle constant samples to avoid floating-point
    # rounding errors producing tiny, nonzero variances.
    var_c = 0.0 if np.all(control_arr == control_arr[0]) else np.var(control_arr, ddof=1)
    var_t = 0.0 if np.all(treatment_arr == treatment_arr[0]) else np.var(treatment_arr, ddof=1)

    diff = mean_t - mean_c

    # 3. Unpooled Standard Error
    se = np.sqrt(var_c / n_c + var_t / n_t)

    # Both samples have zero variance, making the standard error zero
    # and the Welch t-statistic undefined.
    if se == 0:
        raise DegenerateTestError(
            f"SE is 0 (control var={var_c}, n={n_c}; treatment var={var_t}, n={n_t})",
            standard_error=float(se),
            var_c=float(var_c),
            var_t=float(var_t),
            n_c=n_c,
            n_t=n_t,
        )

    # 4. Welch-Satterthwaite Degrees of Freedom
    var_mean_c = var_c / n_c
    var_mean_t = var_t / n_t

    dof = (var_mean_c + var_mean_t) ** 2 / (
        (var_mean_c**2) / (n_c - 1) + (var_mean_t**2) / (n_t - 1)
    )

    # 5. T-statistic
    t_statistic = diff / se

    # 6. P-value
    if alternative == "two-sided":
        p_value = 2 * t.sf(abs(t_statistic), df=dof)
    elif alternative == "greater":
        p_value = t.sf(t_statistic, df=dof)
    else:  # less
        p_value = t.cdf(t_statistic, df=dof)

    # 7. Two-sided confidence interval
    alpha = 1 - confidence_level
    t_critical = t.ppf(1 - alpha / 2, df=dof)

    ci_low = diff - t_critical * se
    ci_high = diff + t_critical * se

    # 8. DEBUG logging
    log.debug(
        "Welch t-test: mean_control=%.4f mean_treatment=%.4f "
        "diff=%.4f t=%.4f df=%.2f p=%.6f alternative=%s",
        mean_c,
        mean_t,
        diff,
        t_statistic,
        dof,
        p_value,
        alternative,
    )

    return TTestResult(
        mean_control=float(mean_c),
        mean_treatment=float(mean_t),
        diff=float(diff),
        t_statistic=float(t_statistic),
        p_value=float(p_value),
        degrees_of_freedom=float(dof),
        standard_error=float(se),
        ci_low=float(ci_low),
        ci_high=float(ci_high),
        confidence_level=float(confidence_level),
        alternative=alternative,
    )


def proportion_ci(
    x: int,
    n: int,
    *,
    confidence_level: float = 0.95,
) -> ProportionCI:
    """Calculate a normal-approximation confidence interval for a proportion.

    Boundary proportions (0 or 1) raise DegenerateTestError because
    the Wald interval collapses to zero width.

    The interval is not clipped to [0, 1]. Consequently, its bounds
    may fall outside the valid proportion range. This preserves the
    unmodified Wald interval and its nominal calculation.

    Raises:
        InvalidInputError: If counts or confidence level are invalid.
        DegenerateTestError: If the standard error is zero.
    """
    # 1. Validate inputs
    _validate_arm(x, n, arm="sample")

    if not 0 < confidence_level < 1:
        raise InvalidInputError(
            f"confidence_level must be between 0 and 1, got {confidence_level}",
            confidence_level=confidence_level,
        )

    # 2. Compute sample proportion
    p = x / n

    # 3. Standard Error
    se = math.sqrt(p * (1 - p) / n)

    # Exact zero is safe here because p is exactly 0 or 1 when x is 0 or n.
    if se == 0:
        raise DegenerateTestError(
            f"Standard error is zero (proportion={p}, x={x}, n={n})",
            proportion=p,
            standard_error=se,
            x=x,
            n=n,
        )

    # 4. Two-sided confidence interval
    alpha = 1 - confidence_level
    z_critical = NormalDist().inv_cdf(1 - alpha / 2)

    ci_low = p - z_critical * se
    ci_high = p + z_critical * se

    # 5. DEBUG logging
    log.debug(
        "Proportion CI: proportion=%.4f se=%.6f ci_low=%.4f ci_high=%.4f confidence_level=%.4f",
        p,
        se,
        ci_low,
        ci_high,
        confidence_level,
    )

    return ProportionCI(
        proportion=float(p),
        ci_low=float(ci_low),
        ci_high=float(ci_high),
        confidence_level=float(confidence_level),
        method="normal",
    )
