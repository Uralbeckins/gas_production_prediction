"""Utility functions to calculate regression metrics"""

from typing import *

import numpy as np
from numpy.typing import NDArray
import pandas as pd


def calculate_metrics_with_quantiles(
    Y: Annotated[NDArray, ("n_perforations", "n_timestamps", "n_scenarios")],
    Y_pred: Annotated[
        NDArray, ("n_perforations", "n_timestamps", "n_scenarios")
    ],
    CMASK: Annotated[NDArray, ("n_perforations", "n_scenarios")],
    percentiles: Union[List[float], np.ndarray],
    scenarios: List[str],
) -> Dict[str, Dict[str, Any]]:
    """
    Calculate regression metrics and their quantiles for predictions.

    Computes MAE, RMSE, R2, and MAPE metrics along with their quantile
    distributions to provide a comprehensive evaluation of model performance.

    Args:
        quantiles (Union[List[float], np.ndarray]):
            Array of quantile values to compute (e.g., [0.25, 0.5, 0.75]).

    Returns:
        pd.DataFrame:
    """

    quantiles = np.asarray(percentiles) / 100

    C, T, N = Y.shape

    errors = np.abs(Y - Y_pred)
    squared_errors = (Y - Y_pred) ** 2

    percentage_errors = np.zeros((C, T, N), dtype=np.float32)
    mask = Y != 0
    percentage_errors[~mask] = np.nan
    percentage_errors[mask] = np.abs((Y[mask] - Y_pred[mask]) / Y[mask]) * 100

    mask = np.broadcast_to(CMASK[:, None], Y.shape)
    errors[~mask] = np.nan
    squared_errors[~mask] = np.nan
    percentage_errors[~mask] = np.nan

    r2 = 1 - (
        np.nansum(squared_errors, (0, 1))
        / np.nansum((Y - np.nanmean(Y, (0, 1), keepdims=True)) ** 2, (0, 1))
    )

    return pd.DataFrame(
        index=pd.Index(
            ["R2"]
            + [
                f"{m}p{p}"
                for m in ["MAE", "RMSE", "MAPE"]
                for p in percentiles
            ],
            name="metric",
        ),
        columns=scenarios,
        data=np.concatenate(
            [
                r2.reshape(1, -1),
                np.nanquantile(errors, quantiles, (0, 1)),
                np.nanquantile(np.sqrt(squared_errors), quantiles, (0, 1)),
                np.nanquantile(percentage_errors, quantiles, (0, 1)),
            ],
        ),
        dtype="float32",
    )


def calculate_metrics(
    Y,
    Y_pred,
    CMASK,
    epsilon: float = 1e-8,
    percentile: float = 95,
    axis: Union[int, Tuple[int, ...]] = (1, 2),
):

    MAE = np.abs(Y - Y_pred).astype(float)
    MAPE = np.abs(Y - Y_pred) / (np.abs(Y) + epsilon) * 100

    # Broadcast mask:
    # CMASK shape: (n_perforations, n_scenarios)
    # target shape: (n_perforations, n_timestamps, n_scenarios)
    mask = np.broadcast_to(CMASK[:, None, :], MAE.shape)

    # Ignore masked scenarios
    MAE[~mask] = np.nan
    MAPE[~mask] = np.nan

    postfix = f"p{percentile}"

    if percentile == 100:
        return {
            f"MAE{postfix}": np.nanmax(MAE, axis=axis),
            f"MAPE{postfix}": np.nanmax(MAPE, axis=axis),
        }

    elif percentile == 50:
        return {
            f"MAE{postfix}": np.nanmedian(MAE, axis=axis),
            f"MAPE{postfix}": np.nanmedian(MAPE, axis=axis),
        }

    elif percentile == 0:
        return {
            f"MAE{postfix}": np.nanmin(MAE, axis=axis),
            f"MAPE{postfix}": np.nanmin(MAPE, axis=axis),
        }

    else:
        return {
            f"MAE{postfix}": np.nanquantile(MAE, percentile / 100, axis=axis),
            f"MAPE{postfix}": np.nanquantile(
                MAPE, percentile / 100, axis=axis
            ),
        }
