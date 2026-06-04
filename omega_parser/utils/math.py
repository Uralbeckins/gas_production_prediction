from typing import Callable, Literal, Optional, Tuple, Optional

import numpy as np
import pandas as pd
from numba import njit, prange
from numpy.typing import NDArray
from scipy.interpolate import interp1d

from ..logger import logger


def interpolate(ds: pd.Series) -> pd.Series:
    """Fills in gaps in Series via a linear interpolation/extrapolation using index as X"""
    mask = ds.isna()

    # Return early if nothing to interpolate or no valid data points
    if mask.sum() == 0:  # No missing values, nothing to do
        return ds
    if (~mask).sum() == 0:  # All values are missing, can't interpolate
        return ds

    ds[mask] = interp1d(
        ds[~mask].index,
        ds[~mask],
        kind="linear",
        fill_value="extrapolate",
        bounds_error=False,
    )(ds[mask].index)

    return ds


@njit(cache=True)
def numba_grouped_cumsum(data, starts):
    """
    Performs a grouped cumsum in a single pass.
    Works for 1D and 2D arrays.
    """
    out = np.empty_like(data)
    n_rows = data.shape[0]

    # Create a boolean mask for fast lookup of group boundaries
    is_start = np.zeros(n_rows, dtype=np.bool_)
    is_start[starts] = True

    if data.ndim == 1:
        current_sum = 0.0
        for i in range(n_rows):
            if is_start[i]:
                current_sum = 0.0
            current_sum += data[i]
            out[i] = current_sum
    else:
        # Multi-column support (for tidx is None)
        n_cols = data.shape[1]
        current_sums = np.zeros(n_cols, dtype=data.dtype)
        for i in range(n_rows):
            if is_start[i]:
                current_sums[:] = 0.0
            for j in range(n_cols):
                current_sums[j] += data[i, j]
                out[i, j] = current_sums[j]

    return out


def group_indices(arr: NDArray) -> Tuple[NDArray, ...]:
    """
    Get the occurrences of each unique value in the input array as a
    tuple of arrays with indices.

    Examples
    --------
    >>> import numpy as np
    >>> arr = np.array([0, 0, 1, 1, 0, 2, 2, 2])
    >>> result = group_indices(arr)
    >>> result
    (array([0, 1, 4]), array([2, 3]), array([5, 6, 7]))
    """
    # Get indices that would sort the array
    sort_idx = np.argsort(arr, kind="stable")
    sorted_arr = arr[sort_idx]

    # Find the indices where the values change
    # [1:] excludes the first 0 for the split positions
    split_idx = np.flatnonzero(np.diff(sorted_arr)) + 1

    # Split the sorted indices into a list of arrays
    return tuple(np.split(sort_idx, split_idx))


def get_merger(values: NDArray, kind: Literal["starts", "indices"]) -> Callable:
    """
    Returns a merger function for numpy arrays.

    Args:
        values (NDArray):
            Either starting indices for groups or indices of groups.
            The kind is defined via `kind`
        kind (Literal["starts", "indices"]):
            Kind of the values. Can be "starts" or  "indices"

    Returns:
        Callable:
            Ready-to-use merger function.
    """

    if kind == "indices":

        def index_merger(X: NDArray, tidx: Optional[int] = None):
            return X[values] if tidx is None else X[values, tidx]

        return index_merger

    elif kind == "starts":

        def start_merger(
            X: NDArray,
            tidx: Optional[int] = None,
            agg_type: Literal[
                "add", "mean", "maximum", "minimum", "multiply", "cumsum"
            ] = "add",
            direction: Literal["forward", "backward"] = "forward",
        ):
            # Isolate data
            data = X if tidx is None else X[:, tidx]

            # Handle Backward by flipping data and recalculating starts
            if direction == "backward":
                data = np.flip(data, axis=0)
                # Calculate flipped start indices
                ends = np.append(values[1:], data.shape[0])
                values_used = (data.shape[0] - ends)[::-1]
            elif direction == "forward":
                values_used = values
            else:
                msg = f"'direction' must be either 'forward' or 'backward' (got '{direction}')"
                logger.error(msg)
                raise ValueError(msg)

            if agg_type == "cumsum":

                result = numba_grouped_cumsum(data, values_used)

                return np.flip(result, axis=0) if direction == "backward" else result

            elif agg_type == "mean":
                sums = np.add.reduceat(data, values_used)
                counts = np.diff(np.append(values_used, data.shape[0])).astype(
                    np.float32
                )
                if data.ndim > 1:
                    indexer = (slice(None),) + (np.newaxis,) * (data.ndim - 1)
                    counts = counts[indexer]
                result = sums / counts
                return np.flip(result, axis=0) if direction == "backward" else result

            elif agg_type in ["add", "maximum", "minimum", "multiply"]:
                # Standard ufunc reductions (add, maximum, etc.)
                reducer = getattr(getattr(np, agg_type), "reduceat")
                result = reducer(data, values_used)
                return np.flip(result, axis=0) if direction == "backward" else result

            else:
                msg = f'"agg_type" must be one of ["add", "mean", "maximum", "minimum", "multiply", "cumsum"] (got "{agg_type}")'
                logger.error(msg)
                raise ValueError(msg)

        return start_merger

    else:

        msg = f"Unknown `kind`: {kind}"
        logger.error(msg)
        raise ValueError(msg)


# =============================================================================
# 1D Core Kernels
# =============================================================================


@njit(cache=True)
def _ffill_1d(arr: np.ndarray) -> None:
    """Forward fill 1D array in-place."""
    for i in range(1, len(arr)):
        if np.isnan(arr[i]):
            arr[i] = arr[i - 1]


@njit(cache=True)
def _bfill_1d(arr: np.ndarray) -> None:
    """Backward fill 1D array in-place."""
    for i in range(len(arr) - 2, -1, -1):
        if np.isnan(arr[i]):
            arr[i] = arr[i + 1]


# =============================================================================
# 2D Core Kernels (Parallelized)
# =============================================================================


@njit(cache=True, parallel=True)
def _ffill_2d_axis0(arr: np.ndarray) -> None:
    """Forward fill 2D array along axis 0 in-place."""
    rows, cols = arr.shape
    for col in prange(cols):
        for row in range(1, rows):
            if np.isnan(arr[row, col]):
                arr[row, col] = arr[row - 1, col]


@njit(cache=True, parallel=True)
def _ffill_2d_axis1(arr: np.ndarray) -> None:
    """Forward fill 2D array along axis 1 in-place."""
    rows, cols = arr.shape
    for row in prange(rows):
        for col in range(1, cols):
            if np.isnan(arr[row, col]):
                arr[row, col] = arr[row, col - 1]


@njit(cache=True, parallel=True)
def _bfill_2d_axis0(arr: np.ndarray) -> None:
    """Backward fill 2D array along axis 0 in-place."""
    rows, cols = arr.shape
    for col in prange(cols):
        for row in range(rows - 2, -1, -1):
            if np.isnan(arr[row, col]):
                arr[row, col] = arr[row + 1, col]


@njit(cache=True, parallel=True)
def _bfill_2d_axis1(arr: np.ndarray) -> None:
    """Backward fill 2D array along axis 1 in-place."""
    rows, cols = arr.shape
    for row in prange(rows):
        for col in range(cols - 2, -1, -1):
            if np.isnan(arr[row, col]):
                arr[row, col] = arr[row, col + 1]


# =============================================================================
# 3D Core Kernels (Parallelized)
# =============================================================================


@njit(cache=True, parallel=True)
def _ffill_3d_axis0(arr: np.ndarray) -> None:
    """Forward fill 3D array along axis 0 in-place."""
    d0, d1, d2 = arr.shape
    for i in prange(d1):
        for j in range(d2):
            for k in range(1, d0):
                if np.isnan(arr[k, i, j]):
                    arr[k, i, j] = arr[k - 1, i, j]


@njit(cache=True, parallel=True)
def _ffill_3d_axis1(arr: np.ndarray) -> None:
    """Forward fill 3D array along axis 1 in-place."""
    d0, d1, d2 = arr.shape
    for i in prange(d0):
        for j in range(d2):
            for k in range(1, d1):
                if np.isnan(arr[i, k, j]):
                    arr[i, k, j] = arr[i, k - 1, j]


@njit(cache=True, parallel=True)
def _ffill_3d_axis2(arr: np.ndarray) -> None:
    """Forward fill 3D array along axis 2 in-place."""
    d0, d1, d2 = arr.shape
    for i in prange(d0):
        for j in range(d1):
            for k in range(1, d2):
                if np.isnan(arr[i, j, k]):
                    arr[i, j, k] = arr[i, j, k - 1]


@njit(cache=True, parallel=True)
def _bfill_3d_axis0(arr: np.ndarray) -> None:
    """Backward fill 3D array along axis 0 in-place."""
    d0, d1, d2 = arr.shape
    for i in prange(d1):
        for j in range(d2):
            for k in range(d0 - 2, -1, -1):
                if np.isnan(arr[k, i, j]):
                    arr[k, i, j] = arr[k + 1, i, j]


@njit(cache=True, parallel=True)
def _bfill_3d_axis1(arr: np.ndarray) -> None:
    """Backward fill 3D array along axis 1 in-place."""
    d0, d1, d2 = arr.shape
    for i in prange(d0):
        for j in range(d2):
            for k in range(d1 - 2, -1, -1):
                if np.isnan(arr[i, k, j]):
                    arr[i, k, j] = arr[i, k + 1, j]


@njit(cache=True, parallel=True)
def _bfill_3d_axis2(arr: np.ndarray) -> None:
    """Backward fill 3D array along axis 2 in-place."""
    d0, d1, d2 = arr.shape
    for i in prange(d0):
        for j in range(d1):
            for k in range(d2 - 2, -1, -1):
                if np.isnan(arr[i, j, k]):
                    arr[i, j, k] = arr[i, j, k + 1]


# =============================================================================
# Generic ND Fallback (uses reshape trick)
# =============================================================================


@njit(cache=True, parallel=True)
def _ffill_2d_along_axis1(arr: np.ndarray) -> None:
    """Forward fill flattened ND array (as 2D) along last axis."""
    n_slices, length = arr.shape
    for i in prange(n_slices):
        for j in range(1, length):
            if np.isnan(arr[i, j]):
                arr[i, j] = arr[i, j - 1]


@njit(cache=True, parallel=True)
def _bfill_2d_along_axis1(arr: np.ndarray) -> None:
    """Backward fill flattened ND array (as 2D) along last axis."""
    n_slices, length = arr.shape
    for i in prange(n_slices):
        for j in range(length - 2, -1, -1):
            if np.isnan(arr[i, j]):
                arr[i, j] = arr[i, j + 1]


# =============================================================================
# Public API
# =============================================================================


def ffill(
    arr: NDArray[np.floating], axis: int = -1, inplace: bool = False
) -> NDArray[np.floating]:
    """
    Forward fill NaN values along a specified axis.

    Propagates the last valid (non-NaN) value forward to fill subsequent
    NaN values. Uses Numba JIT compilation for optimal performance.

    Args:
        arr (NDArray):
            Input array of floating-point dtype containing NaN values to fill.
            Must be float32, float64, or another floating-point type.
        axis (int, optional):
            The axis along which to propagate values. Negative indices are
            supported (e.g., -1 refers to the last axis). Defaults to -1
        inplace (bool, optional):
            If True, modify the input array directly instead of creating a copy.
            Note: For arrays with ndim > 3, a contiguous copy may still be
            created internally even when inplace=True. Defaults to False

    Returns
        NDArray:
            Array with NaN values forward filled. If inplace=True and the
            operation could be performed in-place, this is the same object
            as the input array.

    Notes
    -----
    - Leading NaN values (at the start of each slice along the axis) cannot
      be filled and will remain as NaN.
    - The function uses parallel execution via Numba's prange for 2D and 3D
      arrays, providing significant speedup on multi-core systems.
    - For arrays with more than 3 dimensions, a generic fallback is used
      that reshapes the array internally.

    Examples
    --------
    >>> import numpy as np
    >>> arr = np.array([[1.0, np.nan, np.nan, 4.0],
    ...                 [np.nan, 2.0, np.nan, np.nan]])

    Forward fill along columns (axis=1):
    >>> ffill(arr, axis=1)
    array([[ 1.,  1.,  1.,  4.],
           [nan,  2.,  2.,  2.]])

    Forward fill along rows (axis=0):
    >>> ffill(arr, axis=0)
    array([[ 1., nan, nan,  4.],
           [ 1.,  2., nan,  4.]])

    In-place modification:
    >>> data = np.array([1.0, np.nan, np.nan, 4.0])
    >>> result = ffill(data, inplace=True)
    >>> result is data
    True
    >>> data
    array([1., 1., 1., 4.])

    See Also
    --------
    bfill : Backward fill NaN values.
    """
    return _fill_dispatch(arr, axis, inplace, direction="forward")


def bfill(
    arr: NDArray[np.floating], axis: int = -1, inplace: bool = False
) -> NDArray[np.floating]:
    """
    Backward fill NaN values along a specified axis.

    Propagates the next valid (non-NaN) value backward to fill preceding
    NaN values. Uses Numba JIT compilation for optimal performance.

    Args:
        arr (NDArray):
            Input array of floating-point dtype containing NaN values to fill.
            Must be float32, float64, or another floating-point type.
        axis (int, optional):
            The axis along which to propagate values. Negative indices are
            supported (e.g., -1 refers to the last axis). Defaults to -1.
        inplace (bool, optional):
            If True, modify the input array directly instead of creating a copy.
            Note: For arrays with ndim > 3, a contiguous copy may still be
            created internally even when inplace=True. Defaults to False.

    Returns:
        NDArray:
            Array with NaN values backward filled. If inplace=True and the
            operation could be performed in-place, this is the same object
            as the input array.

    Notes
    --------
    - Trailing NaN values (at the end of each slice along the axis) cannot
      be filled and will remain as NaN.
    - The function uses parallel execution via Numba's prange for 2D and 3D
      arrays, providing significant speedup on multi-core systems.

    Examples
    --------
    >>> import numpy as np
    >>> arr = np.array([[1.0, np.nan, np.nan, 4.0],
    ...                 [np.nan, 2.0, np.nan, np.nan]])

    Backward fill along columns (axis=1):
    >>> bfill(arr, axis=1)
    array([[ 1.,  4.,  4.,  4.],
           [ 2.,  2., nan, nan]])

    Backward fill along rows (axis=0):
    >>> bfill(arr, axis=0)
    array([[ 1.,  2., nan,  4.],
           [nan,  2., nan, nan]])

    See Also
    --------
    ffill : Forward fill NaN values.
    """
    return _fill_dispatch(arr, axis, inplace, direction="backward")


def _fill_dispatch(
    arr: NDArray[np.floating], axis: int, inplace: bool, direction: str
) -> NDArray[np.floating]:
    """
    Internal dispatcher that routes to the appropriate fill implementation.

    Args:
        arr (NDArray[np.floating):
            Input array.
        axis (int):
            Axis along which to fill.
        inplace (bool):
            Whether to modify in-place.
        direction (str):
            Fill direction. Can be {"forward", "backward"}

    Returns:
        NDArray[np.floating]
            Filled array.
    """
    if not np.issubdtype(arr.dtype, np.floating):
        raise TypeError(
            f"Array dtype must be floating-point, got {arr.dtype}. "
            "Consider converting with arr.astype(np.float64)."
        )

    # Normalize axis to positive index
    ndim = arr.ndim
    axis = axis % ndim

    # Create copy if not inplace
    if not inplace:
        arr = arr.copy()

    # Dispatch based on dimensionality
    if ndim == 1:
        if direction == "forward":
            _ffill_1d(arr)
        else:
            _bfill_1d(arr)

    elif ndim == 2:
        if direction == "forward":
            if axis == 0:
                _ffill_2d_axis0(arr)
            else:
                _ffill_2d_axis1(arr)
        else:
            if axis == 0:
                _bfill_2d_axis0(arr)
            else:
                _bfill_2d_axis1(arr)

    elif ndim == 3:
        if direction == "forward":
            if axis == 0:
                _ffill_3d_axis0(arr)
            elif axis == 1:
                _ffill_3d_axis1(arr)
            else:
                _ffill_3d_axis2(arr)
        else:
            if axis == 0:
                _bfill_3d_axis0(arr)
            elif axis == 1:
                _bfill_3d_axis1(arr)
            else:
                _bfill_3d_axis2(arr)

    else:
        # Generic N-dimensional fallback
        _fill_nd(arr, axis, direction)

    return arr


def _fill_nd(arr: NDArray[np.floating], axis: int, direction: str) -> None:
    """
    Generic N-dimensional fill using axis manipulation.

    Moves the target axis to the last position, reshapes to 2D,
    applies the fill, and handles the memory appropriately.
    """
    # Move target axis to last position
    arr_moved = np.moveaxis(arr, axis, -1)
    original_shape = arr_moved.shape

    # Flatten all dimensions except the last into a single dimension
    arr_2d = arr_moved.reshape(-1, original_shape[-1])

    # Need contiguous array for Numba
    if not arr_2d.flags["C_CONTIGUOUS"]:
        arr_2d = np.ascontiguousarray(arr_2d)

    # Apply the 2D fill along the last axis
    if direction == "forward":
        _ffill_2d_along_axis1(arr_2d)
    else:
        _bfill_2d_along_axis1(arr_2d)

    # Copy results back to original array
    arr_2d = arr_2d.reshape(original_shape)
    arr_moved_back = np.moveaxis(arr_2d, -1, axis)
    np.copyto(arr, arr_moved_back)


@njit(cache=True)
def _interp_1d(values: NDArray, timestamps: NDArray) -> None:
    """
    Linearly interpolate NaN gaps in a 1D array in-place using timestamps as x.

    For each contiguous block of NaNs, finds the nearest valid values on both
    sides and performs linear interpolation based on the timestamp positions.

    Leading and trailing NaNs are left unchanged (no extrapolation).

    Args:
        values (NDArray):
            1D array of values with NaN gaps to fill. Modified in-place.
        timestamps (NDArray):
            1D array of timestamps (monotonically increasing) used as the
            x-coordinates for interpolation.
    """
    n = len(values)

    i = 0
    while i < n:
        if np.isnan(values[i]):
            # Find the start of the NaN gap
            gap_start = i

            # Find the end of the NaN gap
            while i < n and np.isnan(values[i]):
                i += 1
            gap_end = i  # first valid index after the gap (or n)

            # We need valid points on BOTH sides to interpolate
            left = gap_start - 1
            right = gap_end

            if left < 0 or right >= n:
                # Leading or trailing NaNs — skip (no extrapolation)
                continue

            # Linear interpolation
            t_left = timestamps[left]
            t_right = timestamps[right]
            v_left = values[left]
            v_right = values[right]
            dt = t_right - t_left

            if dt == 0.0:
                # Edge case: identical timestamps, use midpoint value
                for j in range(gap_start, gap_end):
                    values[j] = (v_left + v_right) * 0.5
            else:
                inv_dt = 1.0 / dt
                dv = v_right - v_left
                for j in range(gap_start, gap_end):
                    frac = (timestamps[j] - t_left) * inv_dt
                    values[j] = v_left + frac * dv
        else:
            i += 1


@njit(cache=True, parallel=True)
def _interp_3d(data: NDArray, timestamps: NDArray) -> None:
    """
    Linearly interpolate NaN gaps in a 3D array along axis 0 (time axis),
    independently for each (feature, group) pair.

    Uses parallel execution across the F*C independent 1D slices.

    Args:
        data (NDArray):
            3D array of shape (T, F, C) where:
            - T = number of timestamps
            - F = number of features
            - C = number of groups
            NaN values along the time axis are filled via linear interpolation.
            Modified in-place.
        timestamps (NDArray):
            1D array of timestamps of shape (T,) corresponding to axis 0.
    """
    T, F, C = data.shape
    n_slices = F * C

    for idx in prange(n_slices):
        f = idx // C
        c = idx % C

        # Extract the 1D slice, interpolate, write back
        # (Numba handles this without copies for contiguous arrays)
        _interp_1d(data[:, f, c], timestamps)


def interpolate_gaps(
    data: NDArray[np.floating], timestamps: NDArray[np.floating], inplace: bool = False
) -> NDArray[np.floating]:
    """
    Fill NaN gaps in a 3D array using linear interpolation along the time axis.

    For each (feature, group) combination, NaN gaps along the time dimension
    are filled by linearly interpolating between the nearest valid values
    on each side, using the provided timestamps as x-coordinates.

    Args:
        data (NDArray):
            3D array of shape (T, F, C) where:
            - **T** — number of timestamps (axis 0, interpolation axis)
            - **F** — number of features (axis 1)
            - **C** — number of groups (axis 2)
            Must have a floating-point dtype (float32, float64, etc.).
            NaN values along axis 0 will be filled via linear interpolation.

        timestamps (NDArray):
            1D array of timestamp values of shape (T,) corresponding to axis 0 of ``data``.
            These serve as the x-coordinates for interpolation.
            Should be monotonically increasing. Can be any numeric type
            (e.g., Unix timestamps as float64, or integer indices).

        inplace (bool, optional)
            If True, modify ``data`` directly and avoid creating a copy.
            If False, a copy is made and the original array is unchanged.
            Defaults to False.

    Returns:
        NDArray:
            Array with NaN gaps filled. If ``inplace=True``, this is the
            same object as the input ``data``.

    Raises:
        TypeError:
            If ``data`` does not have a floating-point dtype.
        ValueError:
            If ``data`` is not 3D or if ``timestamps`` length does not
            match ``data.shape[0]``.

    Notes
    --------
    - **No extrapolation**: Leading NaNs (before the first valid value)
    and trailing NaNs (after the last valid value) in each slice
    are left as NaN.
    - **Performance**: The function uses Numba JIT compilation with
    parallel execution. Each of the F×C independent 1D slices is
    processed in parallel across CPU cores.
    - **First-call overhead**: The first invocation triggers JIT
    compilation (~1-2 seconds). Subsequent calls use the cached
    compiled code and run at full speed.
    - **Memory**: When ``inplace=True``, the operation requires O(1)
    extra memory (no temporary arrays are allocated).

    Examples
    --------
    >>> import numpy as np
    >>> timestamps = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    >>> data = np.array([
    ...     [[1.0, 10.0],
    ...      [2.0, 20.0]],   # t=0
    ...     [[np.nan, np.nan],
    ...      [np.nan, np.nan]],  # t=1 (gap)
    ...     [[np.nan, np.nan],
    ...      [np.nan, np.nan]],  # t=2 (gap)
    ...     [[4.0, 40.0],
    ...      [8.0, 80.0]],   # t=3
    ...     [[5.0, 50.0],
    ...      [10.0, 100.0]], # t=4
    ... ])
    >>> result = interpolate_gaps(data, timestamps)
    >>> result[:, 0, 0]  # feature 0, group 0
    array([1., 2., 3., 4., 5.])

    Non-uniform timestamps (e.g., market data with gaps):

    >>> timestamps = np.array([0.0, 1.0, 5.0, 6.0, 10.0])
    >>> data = np.zeros((5, 1, 1))
    >>> data[:, 0, 0] = [0.0, np.nan, np.nan, np.nan, 10.0]
    >>> result = interpolate_gaps(data, timestamps)
    >>> result[:, 0, 0]
    array([ 0.,  1.,  5.,  6., 10.])

    Using integer timestamps:

    >>> timestamps = np.arange(5, dtype=np.float64)
    >>> interpolate_gaps(data, timestamps)  # uniform spacing
    """

    # ---- Input validation ----
    if not np.issubdtype(data.dtype, np.floating):
        raise TypeError(
            f"data.dtype must be floating-point, got {data.dtype}. "
            "Convert with data.astype(np.float64)."
        )

    if data.ndim != 3:
        raise ValueError(f"data must be 3-dimensional (T, F, C), got {data.ndim}D.")

    if len(timestamps) != data.shape[0]:
        raise ValueError(
            f"timestamps length ({len(timestamps)}) must match "
            f"data.shape[0] ({data.shape[0]})."
        )

    # ---- Prepare arrays ----
    if not inplace:
        data = data.copy()

    ts = np.ascontiguousarray(timestamps, dtype=np.float64)

    # Ensure data is C-contiguous for optimal Numba performance
    if not data.flags["C_CONTIGUOUS"]:
        data = np.ascontiguousarray(data)

    # ---- Run interpolation ----
    _interp_3d(data, ts)

    return data
