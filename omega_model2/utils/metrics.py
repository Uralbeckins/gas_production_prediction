from typing import *

import numpy as np
import pandas as pd
from numpy.typing import NDArray


def calculate_metrics_with_quantiles(
    Y: Annotated[NDArray, ("n_perforations", "n_timestamps", "n_scenarios")],
    Y_pred: Annotated[
        NDArray, ("n_perforations", "n_timestamps", "n_scenarios")
    ],
    CMASK: Annotated[NDArray, ("n_perforations", "n_scenarios")],
    percentiles: Union[List[float], np.ndarray],
    scenarios: List[str],
) -> pd.DataFrame:
    """
    Calculate regression metrics and their quantiles for predictions.

    Computes MAE, RMSE, R2, and MAPE metrics along with their quantile
    distributions to provide a comprehensive evaluation of model performance.

    Args:
        Y (NDArray): Ground truth values with shape
            (n_perforations, n_timestamps, n_scenarios).
        Y_pred (NDArray): Predicted values with shape
            (n_perforations, n_timestamps, n_scenarios).
        CMASK (NDArray): Boolean completion mask with shape
            (n_perforations, n_scenarios), where True indicates valid
            perforations.
        percentiles (Union[List[float], np.ndarray]):
            Array of percentile values to compute (e.g., [25, 50, 75]).
        scenarios (List[str]):
            List of scenario names used as column labels.

    Returns:
        pd.DataFrame:
            DataFrame indexed by metric names containing R2 and quantile
            values for MAE, RMSE, MAPEnan, and MAPEeps across all scenarios.
    """

    quantiles = np.asarray(percentiles) / 100

    C, T, N = Y.shape

    # --- Build the 3-D validity mask from CMASK ---
    # CMASK shape: (C, N) -> insert time axis -> (C, 1, N) -> (C, T, N)
    # Use np.broadcast_to + copy to get a writeable boolean array
    cmask_3d = np.broadcast_to(CMASK[:, np.newaxis, :], (C, T, N)).copy()

    # --- Work on float copies so we can assign NaN freely ---
    Y = Y.astype(np.float64)
    Y_pred = Y_pred.astype(np.float64)

    # Mask out invalid perforations in Y itself (needed for correct R²)
    Y_masked = Y.copy()
    Y_masked[~cmask_3d] = np.nan

    # --- Per-element error arrays (invalid cells → NaN from the start) ---
    errors = np.where(cmask_3d, np.abs(Y - Y_pred), np.nan)
    squared_errors = np.where(cmask_3d, (Y - Y_pred) ** 2, np.nan)

    # --- MAPEnan: NaN where Y == 0 or perforation is invalid ---
    nonzero_mask = (Y != 0) & cmask_3d
    percentage_errors = np.where(
        nonzero_mask,
        np.abs((Y - Y_pred) / np.where(nonzero_mask, Y, 1.0)) * 100,
        np.nan,
    )

    # --- MAPEeps: epsilon-smoothed MAPE, NaN only for invalid perforations ---
    percentage_errors_eps = np.where(
        cmask_3d,
        np.abs((Y - Y_pred) / (np.abs(Y) + 1e-8)) * 100,
        np.nan,
    )

    # --- R²: computed per scenario over valid (C, T) cells ---
    y_mean = np.nanmean(Y_masked, axis=(0, 1), keepdims=True)  # (1, 1, N)
    ss_res = np.nansum(squared_errors, axis=(0, 1))  # (N,)
    ss_tot = np.nansum((Y_masked - y_mean) ** 2, axis=(0, 1))  # (N,)
    r2 = 1.0 - ss_res / ss_tot  # (N,)

    # --- Assemble output DataFrame ---
    return (
        pd.DataFrame(
            index=pd.Index(
                ["R2"]
                + [
                    f"{m}p{p}"
                    for m in ["MAE", "RMSE", "MAPEnan", "MAPEeps"]
                    for p in percentiles
                ],
                name="metric",
            ),
            columns=scenarios,
            data=np.concatenate(
                [
                    r2.reshape(1, -1),
                    np.nanquantile(errors, quantiles, axis=(0, 1)),
                    np.nanquantile(
                        np.sqrt(squared_errors), quantiles, axis=(0, 1)
                    ),
                    np.nanquantile(percentage_errors, quantiles, axis=(0, 1)),
                    np.nanquantile(
                        percentage_errors_eps, quantiles, axis=(0, 1)
                    ),
                ],
                axis=0,
            ),
            dtype="float32",
        ),
        errors,
        percentage_errors,
    )
