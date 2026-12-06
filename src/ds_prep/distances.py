import numpy as np
import numpy.typing as npt

from ds_prep.errors import DataValidationError


def pairwise_dist(x: npt.ArrayLike, y: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Return the Euclidean distance between every row of x and every row of y.

    Args:
        x: Array-like of shape (n, d).
        y: Array-like of shape (m, d).

    Returns:
        Float64 array of shape (n, m) where result[i, j] = ||x[i] - y[j]||.

    Raises:
        DataValidationError: If x or y is not 2-D, or their d (number of columns) differs.
    """
    new_x = np.asarray(x, dtype=np.float64)
    new_y = np.asarray(y, dtype=np.float64)

    x_shape = new_x.shape
    y_shape = new_y.shape
    if len(x_shape) != 2:
        raise DataValidationError(f"The input data must be a 2D array, got {x_shape}")
    if len(y_shape) != 2:
        raise DataValidationError(f"The input data must be a 2D array, got {y_shape}")
    if x_shape[1] != y_shape[1]:
        raise DataValidationError(f"The input data has the wrong shape: {x_shape}, {y_shape}")
    diff = new_x[:, None, :] - new_y[None, :, :]
    return np.sqrt(np.square(diff).sum(axis=-1))
