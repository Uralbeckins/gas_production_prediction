from typing import *
from pathlib import Path
import time

from numpy.typing import NDArray
import numpy as np
from omega_parser.data.dataset import Dataset
from omega_parser.utils.common import save_pkl


class ReservoirModel:
    def __init__(
        self,
        max_delta: Optional[float] = None,
        bounds: Optional[Tuple[Union[int, float], Union[int, float]]] = None,
        fit_method: Literal["stream", "ridge_trick"] = "stream",
        epsilon: float = 1e-6,
    ) -> None:

        from ...components.feature_engineering import (
            FeatureEngineeringComponent,
        )

        self.max_delta = max_delta
        self.bounds = bounds
        self.fit_method = fit_method
        self.epsilon = epsilon

        self.weights: Optional[NDArray] = None
        self.target_idx: Optional[int] = None

        # Stored as shape (C, F), always defined after fit
        self.scaler_scale: Optional[NDArray] = None
        self.scaler_min: Optional[NDArray] = None
        self.scaler_scale_target: Optional[NDArray] = None
        self.scaler_min_target: Optional[NDArray] = None

        # Piecewise model: shape (C, T) — mean target per perforation per timestamp
        # Only meaningful for perforations where PWMASK[c] == True
        self.piecewise_means: Optional[NDArray] = None
        self.pwmask: Optional[NDArray] = None

        self._is_fitted: bool = False
        self._is_scalers_fitted: bool = False
        self._n_perforations: Optional[int] = None
        self._n_features: Optional[int] = None

        # Feature Engineering
        self.fe_component: FeatureEngineeringComponent = None

    # ------------------------------------------------------------------
    # Scalers
    # ------------------------------------------------------------------

    def fit_scalers(
        self,
        dataset: Dataset,
        pos2: int,
        target: str,
        features_to_scale: List[str],
        time_mask: slice = slice(None),
        scenarios_mask: slice = slice(None),
    ) -> None:

        if (
            (self.scaler_scale is not None)
            and (self.scaler_min is not None)
            and (self.scaler_min_target is not None)
            and (self.scaler_scale_target is not None)
        ):
            return

        features_idx = dataset.perforation.features_idx
        C, _, _, F = dataset.perforation.features[pos2].shape
        dtype = dataset.perforation.features[pos2].dtype

        features_names2 = dataset.perforation.features_names[pos2]

        self.scaler_scale = np.ones((C, F), dtype=dtype)
        self.scaler_min = np.zeros((C, F), dtype=dtype)
        self.scaler_scale_target = None
        self.scaler_min_target = None

        _min = {}
        _scale = {}
        CMASK = dataset.perforation.metadata.group_to_scenarios_mask[
            ..., scenarios_mask
        ]

        method = 2

        if method == 1:

            cmask = CMASK[:, None, :, None]  # (C, 1, N, 1)
            valid_groups = CMASK.any(axis=1)  # (C)
            invalid_groups_flag = (~valid_groups).any()

            X = np.concatenate(
                [
                    dataset.perforation.features[features_idx[feat][0]][
                        :,
                        time_mask,
                        scenarios_mask,
                        features_idx[feat][1],
                        None,
                    ]
                    for feat in features_to_scale
                ],
                axis=-1,
            )

            mins = np.where(cmask, X, np.inf).min(axis=(1, 2))  # (C, F)
            maxs = np.where(cmask, X, -np.inf).max(axis=(1, 2))  # (C, F)
            if invalid_groups_flag:
                mins[~valid_groups] = 0.0
                maxs[~valid_groups] = 1.0

            ranges = maxs - mins
            ranges = np.where(ranges == 0, 1.0, ranges)

            _scale = 1 / ranges  # (C, F)
            _min = -mins / ranges  # (C, F)

            # Copy scaling parameters for features that are to be used in ML
            for i, f2 in enumerate(features_names2):
                if "lag" in f2:
                    f = "_".join(f2.split("_")[:-2])
                else:
                    f = f2

                if f in features_to_scale:
                    idx = features_to_scale.index(f)
                    self.scaler_scale[..., i] = _scale[..., idx]
                    self.scaler_min[..., i] = _min[..., idx]

            # Copy for target
            if target in features_to_scale:
                idx = features_to_scale.index(target)
                self.scaler_scale_target = _scale[..., idx]
                self.scaler_min_target = _min[..., idx]

        elif method == 2:

            cmask = CMASK[:, None, :]  # (C, 1, N)
            valid_groups = CMASK.any(axis=1)  # (C)
            invalid_groups_flag = (~valid_groups).any()

            for feat in features_to_scale:

                idx1, idx2 = features_idx[feat]
                X = dataset.perforation.features[idx1][..., idx2][
                    :, time_mask, scenarios_mask
                ]

                mins = np.where(cmask, X, np.inf).min(axis=(1, 2))
                maxs = np.where(cmask, X, -np.inf).max(axis=(1, 2))
                if invalid_groups_flag:
                    mins[~valid_groups] = 0.0
                    maxs[~valid_groups] = 1.0

                ranges = maxs - mins
                ranges = np.where(ranges == 0, 1.0, ranges)

                _scale[feat] = 1 / ranges
                _min[feat] = -mins / ranges

            # Copy scaling parameters for features that are to be used in ML
            for i, f2 in enumerate(features_names2):
                if "lag" in f2:
                    f = "_".join(f2.split("_")[:-2])
                else:
                    f = f2

                if f in features_to_scale:
                    self.scaler_scale[..., i] = _scale[f]
                    self.scaler_min[..., i] = _min[f]

            # Copy for target
            if target in features_to_scale:
                self.scaler_scale_target = _scale[target]
                self.scaler_min_target = _min[target]

        self._is_scalers_fitted = True

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------

    def fit(
        self,
        dataset: Dataset,
        pos2: int,
        target: str,
        time_mask: slice = slice(None),
        scenarios_mask: slice = slice(None),
        FMASK: Optional[
            Annotated[NDArray, ("n_perforations", "n_features")]
        ] = None,
        PWMASK: Optional[Annotated[NDArray, ("n_perforations",)]] = None,
        fe_component=None,
    ) -> "ReservoirModel":

        if not self._is_scalers_fitted:
            raise RuntimeError(f"Fit the scalers first.")

        X2 = dataset.perforation.features[pos2][:, time_mask, scenarios_mask]
        C, T, N, F2 = X2.shape

        CMASK = dataset.perforation.metadata.group_to_scenarios_mask[
            ..., scenarios_mask
        ]

        if FMASK is None:
            FMASK = np.ones((C, F2), dtype=bool)

        if PWMASK is None:
            PWMASK = np.zeros(C, dtype=bool)

        if self.fit_method == "ridge_trick" and self.epsilon <= 0:
            raise ValueError(
                "epsilon must be > 0 for fit_method='ridge_trick'"
            )

        self.fe_component = fe_component
        self.target_idx = dataset.perforation.features_idx[target]
        self._n_perforations = C
        self._n_features = F2
        self.pwmask = PWMASK

        Y = dataset.perforation.features[self.target_idx[0]][
            ..., self.target_idx[1]
        ][:, time_mask, scenarios_mask]

        X_scaled = (
            X2 * self.scaler_scale[:, None, None, :]
            + self.scaler_min[:, None, None, :]
        )

        if self.scaler_scale_target is not None:
            Y_scaled = (
                Y * self.scaler_scale_target[:, None, None]
                + self.scaler_min_target[:, None, None]
            )
        else:
            Y_scaled = Y

        self.piecewise_means = self._fit_piecewise(
            Y=Y, CMASK=CMASK, PWMASK=PWMASK
        )

        self.weights = self._fit_wells(
            X=X_scaled, Y=Y_scaled, CMASK=CMASK, FMASK=FMASK
        )

        if PWMASK.any():
            self.weights[PWMASK] = 0.0

        self._features_names_in = dataset.perforation.features_names[
            pos2
        ].copy()

        self._is_fitted = True

        return self

    # ------------------------------------------------------------------
    # Piecewise fit
    # ------------------------------------------------------------------

    def _fit_piecewise(
        self,
        Y: NDArray,
        CMASK: NDArray,
        PWMASK: NDArray,
    ) -> Annotated[NDArray, ("n_perforations", "n_timestamps")]:
        """
        For each piecewise perforation (PWMASK[c] == True), compute the
        mean of the target feature across all *valid* scenarios for every
        timestamp, fully vectorised.

        Parameters
        ----------
        Y      : (C, T, N) —  unscaled target array
        CMASK  : (C, N)       — boolean scenario validity mask
        PWMASK : (C,)         — boolean piecewise perforation mask

        Returns
        -------
        piecewise_means : (C, T)
            Non-zero only for rows where PWMASK is True.
        """

        # Mask invalid scenarios by zeroing them out before summing.
        # CMASK: (C, N) → (C, 1, N) for broadcast over T
        cmask_3d = CMASK[:, None, :]  # (C, 1, N)

        # Sum of target over valid scenarios for each (c, t)
        Y_sum = (Y * cmask_3d).sum(axis=2)  # (C, T)

        # Number of valid scenarios per perforation: (C,) → (C, 1)
        n_valid = CMASK.sum(axis=1, keepdims=True).astype(Y.dtype)  # (C, 1)
        # Avoid division by zero for perforations with no valid scenarios
        n_valid = np.where(n_valid == 0, 1.0, n_valid)

        # Mean over valid scenarios: (C, T)
        Y_mean = Y_sum / n_valid

        # Zero out non-piecewise perforations so the array is clean
        # PWMASK: (C,) → (C, 1) for broadcast over T
        piecewise_means = Y_mean * PWMASK[:, None]  # (C, T)

        return piecewise_means

    # ------------------------------------------------------------------
    # Regression fit
    # ------------------------------------------------------------------

    def _fit_wells(
        self,
        X: NDArray,
        Y: NDArray,
        CMASK: NDArray,
        FMASK: NDArray,
    ) -> Annotated[NDArray, ("n_perforations", "n_features + 1")]:
        C, T, N, F = X.shape

        if self.fit_method == "stream":
            all_coefs = np.zeros((C, F + 1), dtype=X.dtype)
            # Y = X[..., self.target_idx]  # (C, T, N)

            for c in range(C):
                sc_mask = CMASK[c]
                feat_mask = FMASK[c]

                if not sc_mask.any():
                    continue

                Y_c = Y[c][:, sc_mask].reshape(-1)

                n_feat = int(feat_mask.sum())
                if n_feat == 0:
                    # Intercept-only fit
                    all_coefs[c, 0] = Y_c.mean()
                    continue

                # Correct axis order: first filter scenarios, then features
                X_c = X[c][:, sc_mask, :][:, :, feat_mask].reshape(-1, n_feat)

                X_design = np.empty((X_c.shape[0], n_feat + 1), dtype=X.dtype)
                X_design[:, 0] = 1.0
                X_design[:, 1:] = X_c

                coef, _, _, _ = np.linalg.lstsq(X_design, Y_c, rcond=None)

                all_coefs[c, 0] = coef[0]
                all_coefs[c, 1:][feat_mask] = coef[1:]

            return all_coefs

        elif self.fit_method == "ridge_trick":
            # Y = X[..., self.target_idx]  # (C, T, N)
            w = CMASK.astype(X.dtype, copy=False)  # (C, N)
            fmask = FMASK.astype(X.dtype, copy=False)  # (C, F)

            # Weighted normal-equation terms without materializing masked X
            XTX = np.einsum(
                "ctnf,cn,ctng->cfg", X, w, X, optimize=True
            )  # (C, F, F)
            XTY = np.einsum("ctnf,cn,ctn->cf", X, w, Y, optimize=True)[
                ..., None
            ]  # (C, F, 1)

            sum_X = np.einsum("ctnf,cn->cf", X, w, optimize=True)  # (C, F)
            sum_Y = np.einsum("ctn,cn->c", Y, w, optimize=True)  # (C,)

            # Apply feature mask on small matrices only
            fmask_outer = fmask[:, :, None] * fmask[:, None, :]
            XTX *= fmask_outer
            XTY *= fmask[:, :, None]
            sum_X *= fmask

            # Build augmented system:
            # [ n      sum_X ] [b] = [sum_Y]
            # [ sum_X' XTX   ] [w]   [XTY  ]
            A = np.zeros((C, F + 1, F + 1), dtype=X.dtype)
            b = np.zeros((C, F + 1, 1), dtype=X.dtype)

            n_valid = w.sum(axis=1) * T  # (C,)

            A[:, 0, 0] = n_valid
            A[:, 0, 1:] = sum_X
            A[:, 1:, 0] = sum_X
            A[:, 1:, 1:] = XTX

            b[:, 0, 0] = sum_Y
            b[:, 1:, 0] = XTY[:, :, 0]

            # Ridge on feature block only, not intercept
            if self.epsilon > 0:
                A[:, 1:, 1:] += (
                    self.epsilon * np.eye(F, dtype=X.dtype)[None, :, :]
                )

            coefs = np.zeros((C, F + 1), dtype=X.dtype)

            # Solve only groups with at least one valid scenario
            valid_groups = n_valid > 0
            if valid_groups.any():
                coefs[valid_groups] = np.linalg.solve(
                    A[valid_groups], b[valid_groups]
                ).squeeze(-1)

            # Clean numerical noise on masked features
            coefs[:, 1:] *= fmask

            return coefs

        else:
            raise ValueError(f"Unknown fit_method: {self.fit_method}")

    # ------------------------------------------------------------------
    # Predict
    # ------------------------------------------------------------------

    def predict_single_timestamp(
        self,
        dataset: Dataset,
        timestamp_idx: int,
        start_timestamp_idx: int,
        pos2: int,
        scenarios_mask: slice = slice(None),
        fmask: Optional[NDArray] = None,
    ) -> None:

        if not self._is_fitted:
            raise RuntimeError("The model has not been fitted yet")

        if (
            self.weights is None
            or self.scaler_scale is None
            or self.scaler_min is None
            or self.scaler_scale_target is None
            or self.scaler_min_target is None
            or self.piecewise_means is None
            or self.pwmask is None
        ):
            raise RuntimeError("Internal model state is incomplete")

        X = dataset.perforation.features[self.target_idx[0]]
        X2 = dataset.perforation.features[pos2]
        C, T, N, F2 = X2.shape
        if fmask is not None:
            F2 = len(fmask)

        if self._n_perforations != C or self._n_features != F2:
            raise ValueError(
                f"Prediction input shape mismatch: expected (C=?, ?, ?, F2={self._n_features}) "
                f"with C={self._n_perforations}, got {X2.shape}"
            )

        if not (0 <= timestamp_idx < T):
            raise IndexError(
                f"timestamp_idx must be in [0, {T}), got {timestamp_idx}"
            )

        if self.fe_component is not None:
            self.fe_component._add_lag_features(
                dataset=dataset,
                timestamp_idx=timestamp_idx,
                scenarios_mask=scenarios_mask,
            )

        # ------------------------------------------------------------------
        # Regression predictions for all perforations
        # ------------------------------------------------------------------

        # Scale current timestamp slice
        fmask_ = fmask if fmask is not None else slice(None)
        X_scaled = (
            X2[:, timestamp_idx, scenarios_mask][..., fmask_]
            * self.scaler_scale[:, None, :]
            + self.scaler_min[:, None, :]
        )  # (C, N, F)

        # Predict in scaled space: y = b + Xw
        Y_scaled = (
            np.einsum(
                "cnf,cf->cn", X_scaled, self.weights[:, 1:], optimize=True
            )
            + self.weights[:, 0][:, None]
        )  # (C, N)

        # Unscale target back to original space
        Y_regression = (
            Y_scaled - self.scaler_min_target[:, None]
        ) / self.scaler_scale_target[
            :, None
        ]  # (C, N)

        # ------------------------------------------------------------------
        # Piecewise predictions: broadcast stored mean for this timestamp
        # across all scenarios (same value for every scenario).
        #
        # piecewise_means[:, timestamp_idx] : (C,) → (C, 1) broadcast to (C, N)
        # ------------------------------------------------------------------
        Y_piecewise = np.broadcast_to(
            self.piecewise_means[
                :, timestamp_idx - start_timestamp_idx, None
            ],  # (C, 1)
            Y_regression.shape,  # (C, N)
        ).copy()  # copy so we can safely write into it if needed

        # ------------------------------------------------------------------
        # Merge: select piecewise where PWMASK is True, regression elsewhere.
        # PWMASK: (C,) → (C, 1) for broadcast over scenarios axis.
        # ------------------------------------------------------------------
        Y_ts = np.where(
            self.pwmask[:, None],  # (C, 1) broadcast to (C, N)
            Y_piecewise,  # (C, N)
            Y_regression,  # (C, N)
        )  # (C, N)

        # ------------------------------------------------------------------
        # Post-processing (applied uniformly regardless of model type)
        # ------------------------------------------------------------------

        # Apply max_delta only if a previous timestamp exists
        if self.max_delta is not None and timestamp_idx > 0:
            Y_prev = X[
                :, timestamp_idx - 1, scenarios_mask, self.target_idx[1]
            ]
            max_abs_change = np.abs(Y_prev) * self.max_delta
            Y_ts = Y_prev + np.clip(
                Y_ts - Y_prev, -max_abs_change, max_abs_change
            )

        # Final bounds should be applied last
        if self.bounds is not None:
            Y_ts = np.clip(Y_ts, self.bounds[0], self.bounds[1])

        # Add predictions to the main matrix
        X[:, timestamp_idx, scenarios_mask, self.target_idx[1]] = Y_ts

        if self.fe_component is not None:
            self.fe_component._add_non_persistent_features(
                dataset=dataset,
                timestamp_idx=timestamp_idx,
                scenarios_mask=scenarios_mask,
            )

    def predict_all_timestamps(
        self,
        dataset: Dataset,
        start_timestamp_idx: int,
        pos2: int,
        scenarios_mask: slice = slice(None),
    ) -> Annotated[NDArray, ("n_perforations", "n_timestamps", "n_scenarios")]:

        if not self._is_fitted:
            raise RuntimeError("The model has not been fitted yet")

        if (
            self.weights is None
            or self.scaler_scale is None
            or self.scaler_min is None
            or self.piecewise_means is None
            or self.pwmask is None
        ):
            raise RuntimeError("Internal model state is incomplete")

        X = dataset.perforation.features[self.target_idx[0]]
        X2 = dataset.perforation.features[pos2]
        C, T, N, F2 = X2.shape

        if self._n_perforations != C or self._n_features != F2:
            raise ValueError(
                f"Prediction input shape mismatch: expected (C=?, ?, ?, F2={self._n_features}) "
                f"with C={self._n_perforations}, got {X2.shape}"
            )

        if not (0 <= start_timestamp_idx < T):
            raise IndexError(
                f"start_timestamp_idx must be in [0, {T}), got {start_timestamp_idx}"
            )

        # ------------------------------------------------------------------
        # Regression predictions for all perforations
        # ------------------------------------------------------------------
        time_mask = slice(start_timestamp_idx, None)

        # Scale current timestamp slice
        X_scaled = (
            X2[:, time_mask, scenarios_mask]
            * self.scaler_scale[:, None, None, :]
            + self.scaler_min[:, None, None, :]
        )  # (C, T, N, F)

        # Predict in scaled space: y = b + Xw
        Y_scaled = (
            np.einsum(
                "ctnf,cf->ctn", X_scaled, self.weights[:, 1:], optimize=True
            )
            + self.weights[:, 0][:, None, None]
        )  # (C, T, N)

        # Unscale target back to original space
        Y_regression = (
            Y_scaled - self.scaler_min_target[:, None, None]
        ) / self.scaler_scale_target[
            :, None, None
        ]  # (C, T, N)

        # ------------------------------------------------------------------
        # Piecewise predictions: broadcast stored mean for this timestamp
        # across all scenarios (same value for every scenario).
        #
        # piecewise_means[:, timestamp_idx] : (C,) → (C, 1) broadcast to (C, N)
        # ------------------------------------------------------------------
        Y_piecewise = np.broadcast_to(
            self.piecewise_means[:, :, None],  # (C, T, 1)
            Y_regression.shape,  # (C, T, N)
        ).copy()  # copy so we can safely write into it if needed

        # ------------------------------------------------------------------
        # Merge: select piecewise where PWMASK is True, regression elsewhere.
        # PWMASK: (C,) → (C, 1) for broadcast over scenarios axis.
        # ------------------------------------------------------------------
        Y_ts = np.where(
            self.pwmask[:, None, None],  # (C, 1) broadcast to (C, T, N)
            Y_piecewise,  # (C, T, N)
            Y_regression,  # (C, T, N)
        )  # (C, T, N)

        # Apply max_delta only if a previous timestamp exists
        if self.max_delta is not None:
            Y_prev = X[
                :,
                start_timestamp_idx - 1 : -1,
                scenarios_mask,
                self.target_idx[1],
            ]
            max_abs_change = np.abs(Y_prev) * self.max_delta
            Y_ts = Y_prev + np.clip(
                Y_ts - Y_prev, -max_abs_change, max_abs_change
            )

        # Final bounds should be applied last
        if self.bounds is not None:
            Y_ts = np.clip(Y_ts, self.bounds[0], self.bounds[1])

        return Y_ts

    def prepare_dataset(
        self,
        dataset: Dataset,
        pos: int,
        pos2: int,
        scenarios_mask: slice,
    ):

        if self.fe_component is None:
            return

        self.fe_component._expand_features_buffer(
            dataset=dataset, pos=pos, pos2=pos2
        )
        self.fe_component._add_persistent_features(dataset=dataset)
        self.fe_component._add_non_persistent_features(
            dataset=dataset, scenarios_mask=scenarios_mask
        )
        self.fe_component._add_lag_features(
            dataset=dataset, scenarios_mask=scenarios_mask
        )

    def predict(
        self,
        dataset: Dataset,
        start_timestamp_idx: int,
        pos: int,
        pos2: int,
        apply_fe_component_before: bool = True,
        scenarios_mask: slice = slice(None),
        autoregression: bool = True,
    ) -> Optional[NDArray]:

        if not self._is_fitted:
            raise RuntimeError("The model has not been fitted yet")

        if apply_fe_component_before:
            self.prepare_dataset(dataset, pos, pos2, scenarios_mask)

        T = dataset.perforation.features[pos2].shape[1]
        if not (0 <= start_timestamp_idx < T):
            raise IndexError(
                f"start_timestamp_idx must be in [0, {T}), got {start_timestamp_idx}"
            )

        if autoregression:
            for timestamp_idx in range(start_timestamp_idx, T):
                self.predict_single_timestamp(
                    dataset=dataset,
                    pos2=pos2,
                    timestamp_idx=timestamp_idx,
                    start_timestamp_idx=start_timestamp_idx,
                    scenarios_mask=scenarios_mask,
                )
        else:
            return self.predict_all_timestamps(
                dataset=dataset,
                pos2=pos2,
                start_timestamp_idx=start_timestamp_idx,
                scenarios_mask=scenarios_mask,
            )

    def get_features_importance(
        self,
        normalize: bool = True,
    ) -> Dict[str, float]:
        """
        Estimate feature importance from regression weights across all
        non-piecewise perforations.

        Importance for feature f is defined as the mean of |weight_cf| over
        all perforations c where:
        - PWMASK[c] is False  (piecewise perforations have no meaningful weights)
        - FMASK[c, f] is True (feature was actually used for perforation c),
            which is equivalent to weights[c, f+1] != 0 after the zero-out step.

        Parameters
        ----------
        features_names : list of str, length n_features
            Feature names in the same order as the last axis of X used in fit().
        normalize : bool, default True
            If True, divide each importance by the sum of all importances so
            that they sum to 1.  If the sum is zero (all weights are zero),
            returns zeros rather than NaN.

        Returns
        -------
        dict[str, float]
            Mapping from feature name to its aggregated importance score.
            The intercept is excluded.

        Raises
        ------
        RuntimeError
            If the model has not been fitted yet.
        ValueError
            If len(features_names) != n_features.
        """
        if not self._is_fitted:
            raise RuntimeError("The model has not been fitted yet.")

        if self.weights is None or self.pwmask is None:
            raise RuntimeError("Internal model state is incomplete.")

        feature_weights = self.weights[:, 1:]  # (C, F)

        regression_mask = ~self.pwmask  # (C,)
        active = feature_weights != 0.0  # (C, F)
        participation = regression_mask[:, None] & active  # (C, F)

        abs_w = np.abs(feature_weights)  # (C, F)
        masked_abs = np.where(participation, abs_w, 0.0)  # (C, F)

        importance = masked_abs.sum(axis=0)  # (F,)
        n_contrib = participation.sum(axis=0).astype(float)  # (F,)

        importance = np.where(
            n_contrib > 0, importance / n_contrib, 0.0
        )  # (F,)

        if normalize:
            total = importance.sum()
            if total > 0.0:
                importance = importance / total

        return dict(zip(self._features_names_in, importance.tolist()))
