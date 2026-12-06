import numpy as np
import pytest
from scipy.spatial.distance import cdist

from ds_prep.distances import pairwise_dist
from ds_prep.errors import DataValidationError


def test_pairwise_dist_returns_same_value_as_scipy_cdist() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(5, 2))
    y = rng.normal(size=(3, 2))

    d = pairwise_dist(x, y)
    np.testing.assert_allclose(d, cdist(x, y))


def test_pairwise_dist_output_shape() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(5, 2))
    y = rng.normal(size=(3, 2))

    d = pairwise_dist(x, y)
    assert d.shape == (5, 3)


def test_pairwise_dist_uint8_regression() -> None:
    x = np.array([[0, 0]], dtype=np.uint8)
    y = np.array([[20, 0]], dtype=np.uint8)

    d = pairwise_dist(x, y)
    assert np.isclose(d, 20.0)


def test_pairwise_dist_raises_error_on_mismatch_second_axis() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(5, 2))
    y = rng.normal(size=(3, 3))

    with pytest.raises(DataValidationError, match="The input data has the wrong shape"):
        pairwise_dist(x, y)


def test_pairwise_dist_raises_error_on_1d_input() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(3,))
    y = rng.normal(size=(3, 3))

    with pytest.raises(DataValidationError, match="The input data must be a 2D array"):
        pairwise_dist(x, y)
