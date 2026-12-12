import numpy as np
import numpy.typing as npt
import pytest
from scipy import stats

from ds_prep.errors import DegenerateTestError, InvalidInputError
from ds_prep.sampling import CIMethod, ci_mean, coverage, simulate_sample_means


# 1. Verify t-confidence interval against SciPy
def test_ci_mean_matches_scipy() -> None:
    x = np.array([2.0, 4.0, 5.0, 7.0, 9.0])
    level = 0.95

    result = ci_mean(x, level=level, method="t")

    expected_low, expected_high = stats.t.interval(
        confidence=level,
        df=x.size - 1,
        loc=np.mean(x),
        scale=stats.sem(x),
    )

    assert result.estimate == pytest.approx(np.mean(x), abs=1e-9, rel=0)
    assert result.se == pytest.approx(stats.sem(x), abs=1e-9, rel=0)
    assert result.ci_low == pytest.approx(expected_low, abs=1e-9, rel=0)
    assert result.ci_high == pytest.approx(expected_high, abs=1e-9, rel=0)
    assert result.method == "t"
    assert result.confidence_level == level


# 1b. Verify z-confidence interval against SciPy
def test_ci_mean_z_matches_scipy() -> None:
    x = np.array([2.0, 4.0, 5.0, 7.0, 9.0])

    result = ci_mean(x, level=0.90, method="z")

    expected_low, expected_high = stats.norm.interval(
        confidence=0.90,
        loc=np.mean(x),
        scale=stats.sem(x),
    )

    assert result.ci_low == pytest.approx(expected_low, abs=1e-9, rel=0)
    assert result.ci_high == pytest.approx(expected_high, abs=1e-9, rel=0)
    assert result.method == "z"


# 2. Verify empirical coverage on a Normal population
def test_normal_population_t_coverage() -> None:
    population = np.random.default_rng(42).normal(
        loc=100,
        scale=15,
        size=100_000,
    )

    result = coverage(
        population,
        n=5,
        reps=50_000,
        method="t",
        rng=np.random.default_rng(42),
        level=0.95,
    )

    assert abs(result.coverage - 0.95) <= 3 * result.mc_se

    assert result.mc_se == pytest.approx(
        np.sqrt(result.coverage * (1 - result.coverage) / result.reps)
    )


# 3. Verify reproducibility of coverage
def test_coverage_reproducibility() -> None:
    population = np.arange(1, 101, dtype=np.float64)

    result_1 = coverage(
        population,
        n=5,
        reps=1_000,
        method="t",
        rng=np.random.default_rng(42),
    )

    result_2 = coverage(
        population,
        n=5,
        reps=1_000,
        method="t",
        rng=np.random.default_rng(42),
    )

    assert result_1 == result_2


# 4. Verify reproducibility of simulated sample means
def test_simulate_sample_means_reproducibility() -> None:
    population = np.arange(1, 101, dtype=np.float64)

    result_1 = simulate_sample_means(
        population,
        n=5,
        reps=1_000,
        rng=np.random.default_rng(42),
    )

    result_2 = simulate_sample_means(
        population,
        n=5,
        reps=1_000,
        rng=np.random.default_rng(42),
    )

    np.testing.assert_array_equal(result_1, result_2)
    assert result_1.shape == (1_000,)


# 5. Validate ci_mean inputs
@pytest.mark.parametrize(
    ("x", "level", "method"),
    [
        ([], 0.95, "t"),
        ([1.0], 0.95, "t"),
        (1.0, 0.95, "t"),
        ([[1.0, 2.0]], 0.95, "t"),
        ([1.0, np.nan], 0.95, "t"),
        ([1.0, np.inf], 0.95, "t"),
        ([1.0, -np.inf], 0.95, "t"),
        ([1.0, 2.0], 0.0, "t"),
        ([1.0, 2.0], 1.0, "t"),
        ([1.0, 2.0], -0.1, "t"),
        ([1.0, 2.0], 1.1, "t"),
        ([1.0, 2.0], np.nan, "t"),
        ([1.0, 2.0], 0.95, "invalid"),
    ],
)
def test_ci_mean_invalid_input(x: npt.ArrayLike, level: float, method: CIMethod) -> None:
    with pytest.raises(InvalidInputError):
        ci_mean(x, level=level, method=method)


# 6. Validate coverage inputs
@pytest.mark.parametrize(
    ("population", "n", "reps", "level", "method"),
    [
        ([], 5, 100, 0.95, "t"),
        ([1.0], 5, 100, 0.95, "t"),
        (1.0, 5, 100, 0.95, "t"),
        ([[1.0, 2.0]], 5, 100, 0.95, "t"),
        ([1.0, np.nan], 5, 100, 0.95, "t"),
        ([1.0, np.inf], 5, 100, 0.95, "t"),
        ([1.0, 2.0], -1, 100, 0.95, "t"),
        ([1.0, 2.0], 0, 100, 0.95, "t"),
        ([1.0, 2.0], 1, 100, 0.95, "t"),
        ([1.0, 2.0], 5, 0, 0.95, "t"),
        ([1.0, 2.0], 5, -1, 0.95, "t"),
        ([1.0, 2.0], 5, 100, 0.0, "t"),
        ([1.0, 2.0], 5, 100, 1.0, "t"),
        ([1.0, 2.0], 5, 100, 0.95, "invalid"),
    ],
)
def test_coverage_invalid_input(
    population: npt.ArrayLike, n: int, reps: int, level: float, method: CIMethod
) -> None:
    with pytest.raises(InvalidInputError):
        coverage(
            population,
            n=n,
            reps=reps,
            method=method,
            rng=np.random.default_rng(42),
            level=level,
        )


# 7. Validate simulate_sample_means inputs
@pytest.mark.parametrize(
    ("population", "n", "reps"),
    [
        ([], 5, 100),
        ([1.0], 5, 100),
        (1.0, 5, 100),
        ([[1.0, 2.0]], 5, 100),
        ([1.0, 2.0], 0, 100),
        ([1.0, 2.0], -1, 100),
        ([1.0, 2.0], 5, 0),
        ([1.0, 2.0], 5, -1),
    ],
)
def test_simulate_sample_means_invalid_input(population: npt.ArrayLike, n: int, reps: int) -> None:
    with pytest.raises(InvalidInputError):
        simulate_sample_means(
            population,
            n=n,
            reps=reps,
            rng=np.random.default_rng(42),
        )


# 8. Verify degenerate samples
@pytest.mark.parametrize("method", ["z", "t"])
def test_ci_mean_degenerate_sample(method: CIMethod) -> None:
    with pytest.raises(DegenerateTestError):
        ci_mean([0.1] * 7, method=method)


# 9. Pin the miss direction, degenerate counting and the counts identity
def test_coverage_miss_direction_and_degenerate_counting() -> None:
    # mu = 0.001; most samples of 5 are all zeros -> zero-width CI [0, 0] sits below mu
    population = np.array([0.0] * 9_990 + [1.0] * 10)

    result = coverage(
        population,
        n=5,
        reps=2_000,
        method="t",
        rng=np.random.default_rng(7),
    )

    assert result.n_degenerate > 0
    assert result.miss_low >= result.n_degenerate
    assert result.miss_high == 0
    hits = round(result.coverage * result.reps)
    assert hits + result.miss_low + result.miss_high == result.reps
