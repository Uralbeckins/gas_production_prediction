"""Feature pre-filtering component.

Runs *before* FeatureSelectionComponent to shrink the candidate feature pool
using cheap, model-free filters.

Two modes
---------

* ``mode: "shared"`` (default, backward-compatible)
    Every filter produces a single subset of feature names that applies to
    *all* perforations. Output YAML:

        features: [name_a, name_b, ...]

* ``mode: "per_perforation"``
    Each filter is applied *per perforation* using only that perforation's
    training rows. The output therefore varies across perforations.
    Output YAML:

        mode: per_perforation
        union:    [...]               # features kept for ≥1 perforation
        shared:   [...]               # features kept for *all* perforations
        per_perforation:
            0: [...]
            1: [...]
            ...

The per-perforation mode is fully supported by `sffs` and `lofo` in
FeatureSelectionComponent (which honour an `ALLOWED[c, j]` mask). It is
*not* supported by `brute_force` (the subset enumeration semantics break
down); FeatureSelectionComponent raises a clear error in that case.

Filter pipeline is configurable via the component config (`filters` list).
Each entry is one of:

    {name: "variance",          params: {min_variance: 1e-8}}
    {name: "target_correlation",params: {top_k: 60, method: "pearson", abs: true}}
    {name: "mutual_info",       params: {top_k: 60, n_bins: 20}}
    {name: "collinearity",      params: {max_abs_corr: 0.95}}
    {name: "vif",               params: {max_vif: 10.0}}

`fixed_features` are always kept (never filtered out) for every perforation.
"""

import warnings

warnings.filterwarnings("ignore")

from pathlib import Path
from typing import *

import numpy as np
from numpy.typing import NDArray
from tqdm.std import tqdm

from ..logger import logger
from ..utils.common import save_yaml
from ..utils.dataset import prepare_dataset
from .base import BaseComponent

# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------


def _flatten_train_matrix(
    X2: NDArray,  # (C, T, N, F2)
    Y: NDArray,  # (C, T, N) — target unscaled
    CMASK: NDArray,  # (C, N)
    train_mask: slice,
    time_mask: slice,
) -> Tuple[NDArray, NDArray]:
    """Pool ALL perforations into a single (M, F2) design matrix.
    Used by the shared-mode pipeline."""

    X2t = X2[:, time_mask, train_mask, :]
    Yt = Y[:, time_mask, train_mask]
    cmask = np.asarray(CMASK[:, train_mask], dtype=bool)

    C, Tp, Np, F2 = X2t.shape
    full_mask = np.broadcast_to(cmask[:, None, :], (C, Tp, Np))

    X_flat = X2t.reshape(-1, F2)
    y_flat = Yt.reshape(-1)
    m = full_mask.reshape(-1)
    finite_y = np.isfinite(y_flat)
    finite_x = np.isfinite(X_flat).all(axis=1)
    keep = m & finite_y & finite_x
    return X_flat[keep], y_flat[keep]


def _flatten_train_matrix_per_perf(
    X2: NDArray,  # (C, T, N, F2)
    Y: NDArray,  # (C, T, N)
    CMASK: NDArray,  # (C, N)
    train_mask: slice,
    time_mask: slice,
    c: int,
) -> Tuple[NDArray, NDArray]:
    """Flatten the training rows of one perforation only.

    Returns (X_c_flat, y_c_flat) with shapes (M_c, F2), (M_c,).
    """
    X2t = X2[c, time_mask, train_mask, :]  # (T', N', F2)
    Yt = Y[c, time_mask, train_mask]  # (T', N')
    cmask = np.asarray(CMASK[c, train_mask], dtype=bool)  # (N',)

    Tp, Np, F2 = X2t.shape
    full_mask = np.broadcast_to(cmask[None, :], (Tp, Np))  # (T', N')

    X_flat = X2t.reshape(-1, F2)
    y_flat = Yt.reshape(-1)
    m = full_mask.reshape(-1)
    finite_y = np.isfinite(y_flat)
    finite_x = np.isfinite(X_flat).all(axis=1)
    keep = m & finite_y & finite_x
    return X_flat[keep], y_flat[keep]


# ----------------------------------------------------------------------
# Individual filters. Each takes (X, y, feature_names, fixed_set, params)
# and returns the surviving feature-name list (order preserved).
# These operate on a 2-D design matrix and are reused in both modes.
# ----------------------------------------------------------------------


def _filter_variance(X, y, feature_names, fixed_set, params):
    min_var = float(params.get("min_variance", 1e-8))
    var = X.var(axis=0)
    keep = (var > min_var) | np.array(
        [f in fixed_set for f in feature_names], dtype=bool
    )
    return [f for f, k in zip(feature_names, keep) if k]


def _filter_target_correlation(X, y, feature_names, fixed_set, params):
    top_k = int(params.get("top_k", 60))
    use_abs = bool(params.get("abs", True))
    method = str(params.get("method", "pearson")).lower()

    if X.shape[0] < 2:
        return list(feature_names)

    y_c = y - y.mean()
    y_std = y_c.std() + 1e-12

    if method == "pearson":
        Xc = X - X.mean(axis=0, keepdims=True)
        x_std = Xc.std(axis=0) + 1e-12
        corr = (Xc * y_c[:, None]).mean(axis=0) / (x_std * y_std)
    elif method == "spearman":
        from scipy.stats import rankdata

        Xr = np.apply_along_axis(rankdata, 0, X)
        yr = rankdata(y)
        Xrc = Xr - Xr.mean(axis=0, keepdims=True)
        yrc = yr - yr.mean()
        corr = (Xrc * yrc[:, None]).mean(axis=0) / (
            Xrc.std(axis=0) * yrc.std() + 1e-12
        )
    else:
        raise ValueError(f"Unknown correlation method: {method}")

    score = np.abs(corr) if use_abs else corr
    score = np.nan_to_num(score, nan=-np.inf)

    fixed_idx = np.array([f in fixed_set for f in feature_names], dtype=bool)
    score = np.where(fixed_idx, np.inf, score)

    k = min(top_k + int(fixed_idx.sum()), len(feature_names))
    if k <= 0:
        return [f for f, isf in zip(feature_names, fixed_idx) if isf]
    top = np.argpartition(-score, k - 1)[:k]
    keep = np.zeros(len(feature_names), dtype=bool)
    keep[top] = True
    return [f for f, kk in zip(feature_names, keep) if kk]


def _filter_mutual_info(X, y, feature_names, fixed_set, params):
    top_k = int(params.get("top_k", 60))
    n_bins = int(params.get("n_bins", 20))

    def _entropy(p):
        p = p[p > 0]
        return float(-np.sum(p * np.log(p)))

    if X.shape[0] < n_bins:
        return list(feature_names)

    y_bins = np.quantile(y, np.linspace(0, 1, n_bins + 1))
    y_bins[0] -= 1e-9
    y_bins[-1] += 1e-9
    y_idx = np.clip(np.digitize(y, y_bins) - 1, 0, n_bins - 1)
    Hy = _entropy(np.bincount(y_idx, minlength=n_bins) / len(y))

    mi = np.zeros(X.shape[1], dtype=np.float64)
    for j in range(X.shape[1]):
        col = X[:, j]
        if col.std() < 1e-12:
            mi[j] = 0.0
            continue
        x_bins = np.quantile(col, np.linspace(0, 1, n_bins + 1))
        x_bins[0] -= 1e-9
        x_bins[-1] += 1e-9
        x_idx = np.clip(np.digitize(col, x_bins) - 1, 0, n_bins - 1)
        joint = np.zeros((n_bins, n_bins), dtype=np.float64)
        np.add.at(joint, (x_idx, y_idx), 1.0)
        joint /= joint.sum()
        Hx = _entropy(joint.sum(axis=1))
        Hxy = _entropy(joint.ravel())
        mi[j] = Hx + Hy - Hxy

    fixed_idx = np.array([f in fixed_set for f in feature_names], dtype=bool)
    mi = np.where(fixed_idx, np.inf, mi)
    k = min(top_k + int(fixed_idx.sum()), len(feature_names))
    top = np.argpartition(-mi, k - 1)[:k]
    keep = np.zeros(len(feature_names), dtype=bool)
    keep[top] = True
    return [f for f, kk in zip(feature_names, keep) if kk]


def _filter_collinearity(X, y, feature_names, fixed_set, params):
    thr = float(params.get("max_abs_corr", 0.95))
    if X.shape[0] < 2 or X.shape[1] < 2:
        return list(feature_names)

    Xc = X - X.mean(axis=0, keepdims=True)
    std = Xc.std(axis=0) + 1e-12
    Xn = Xc / std

    fixed_idx = [i for i, f in enumerate(feature_names) if f in fixed_set]
    other_idx = [i for i, f in enumerate(feature_names) if f not in fixed_set]
    order = fixed_idx + other_idx

    kept: List[int] = []
    for j in order:
        is_fixed = feature_names[j] in fixed_set
        if not kept:
            kept.append(j)
            continue
        kept_arr = np.array(kept)
        c = np.abs(Xn[:, j] @ Xn[:, kept_arr]) / Xn.shape[0]
        if is_fixed or (c.max() < thr):
            kept.append(j)
    keep = np.zeros(len(feature_names), dtype=bool)
    keep[np.array(kept)] = True
    return [f for f, k in zip(feature_names, keep) if k]


def _filter_vif(X, y, feature_names, fixed_set, params):
    max_vif = float(params.get("max_vif", 10.0))
    if X.shape[0] < 2 or X.shape[1] < 2:
        return list(feature_names)

    idx = list(range(len(feature_names)))
    fixed_idx_set = {i for i, f in enumerate(feature_names) if f in fixed_set}
    Xs = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-12)

    while True:
        if len(idx) <= 1:
            break
        sub = Xs[:, idx]
        try:
            corr = (sub.T @ sub) / sub.shape[0]
            inv = np.linalg.pinv(corr)
            vifs = np.diag(inv)
        except np.linalg.LinAlgError:
            break
        droppable = np.array([i not in fixed_idx_set for i in idx], dtype=bool)
        vifs_d = np.where(droppable, vifs, -np.inf)
        worst = int(np.argmax(vifs_d))
        if vifs[worst] <= max_vif or not droppable.any():
            break
        del idx[worst]
    keep = np.zeros(len(feature_names), dtype=bool)
    keep[np.array(idx, dtype=int)] = True
    return [f for f, k in zip(feature_names, keep) if k]


_FILTER_REGISTRY = {
    "variance": _filter_variance,
    "target_correlation": _filter_target_correlation,
    "mutual_info": _filter_mutual_info,
    "collinearity": _filter_collinearity,
    "vif": _filter_vif,
}


# ----------------------------------------------------------------------
# Pipeline runner (used in both modes)
# ----------------------------------------------------------------------


def _run_filter_pipeline(
    X: NDArray,
    y: NDArray,
    feature_names: List[str],
    fixed_features: List[str],
    filters: List[Dict],
    log_prefix: str = "",
) -> List[str]:
    """Apply the filter pipeline sequentially to the 2-D design matrix."""
    fixed_set = set(fixed_features)
    current_names = list(feature_names)
    current_X = X

    for spec in filters:
        name = spec["name"] if isinstance(spec, dict) else spec.name
        params = (
            spec.get("params", {}) if isinstance(spec, dict) else spec.params
        ) or {}
        if name not in _FILTER_REGISTRY:
            raise ValueError(
                f"Unknown pre-filter '{name}'. "
                f"Available: {sorted(_FILTER_REGISTRY)}"
            )
        n_before = len(current_names)
        new_names = _FILTER_REGISTRY[name](
            X=current_X,
            y=y,
            feature_names=current_names,
            fixed_set=fixed_set,
            params=params,
        )
        keep_idx = np.array(
            [current_names.index(f) for f in new_names], dtype=int
        )
        current_X = current_X[:, keep_idx]
        current_names = new_names
        if log_prefix:
            logger.info(
                f"{log_prefix}[{name}] {n_before} -> {len(current_names)}"
            )
        if len(current_names) <= len(fixed_set):
            break

    # Guarantee fixed features survive
    for f in fixed_features:
        if f not in current_names:
            current_names.append(f)
    return current_names


# ----------------------------------------------------------------------
# Component
# ----------------------------------------------------------------------


class FeaturePreFilterComponent(BaseComponent):
    """Pre-filters the candidate feature pool.

    Writes ``<save_dir>/pre_filtered_features.yaml``. Downstream
    FeatureSelectionComponent picks it up automatically.

    Config knobs of interest:
        * ``apply``: master on/off.
        * ``mode``: "shared" | "per_perforation".
        * ``filters``: ordered pipeline of filter specs.
    """

    def _execute(self) -> None:

        if not self.config.apply:
            logger.info("FeaturePreFilterComponent: apply=False, skipping.")
            save_yaml(
                data={"features": list(self.config.features)},
                path=self._get_save_path() / "pre_filtered_features.yaml",
            )
            return

        pos, pos2 = 0, -1
        (
            dataset,
            fe_component,
            target_idx,
            start_timestamp_idx,
            actual_start_timestamp_idx,
            eval_time_mask,
            train_mask,
            _Y_eval,
            FMASK_scale,
            FMASK_scale2,
            features_names,
            features_names2,
        ) = prepare_dataset(self.config.raw_data_dir, pos, pos2, self._config)

        X2 = dataset.perforation.features[pos2]
        X = dataset.perforation.features[pos]
        Y_full = X[..., target_idx]
        CMASK = dataset.perforation.metadata.group_to_scenarios_mask

        pool = [f for f in self.config.features if f in features_names2]
        missing = set(self.config.features) - set(features_names2)
        if missing:
            logger.warning(
                f"FeaturePreFilterComponent: ignoring features not in "
                f"dataset features_names2: {sorted(missing)}"
            )
        col_idx = np.array([features_names2.index(f) for f in pool])
        time_slice = slice(actual_start_timestamp_idx, None)

        mode = getattr(self.config, "mode", "shared")

        if mode == "shared":
            self._run_shared(
                X2=X2,
                Y_full=Y_full,
                CMASK=CMASK,
                train_mask=train_mask,
                time_slice=time_slice,
                pool=pool,
                col_idx=col_idx,
            )
        elif mode == "per_perforation":
            self._run_per_perf(
                X2=X2,
                Y_full=Y_full,
                CMASK=CMASK,
                train_mask=train_mask,
                time_slice=time_slice,
                pool=pool,
                col_idx=col_idx,
            )
        else:
            raise ValueError(
                f"FeaturePreFilterComponent: unknown mode '{mode}'"
            )

    # ------------------------------------------------------------------
    # Shared mode (original behaviour)
    # ------------------------------------------------------------------
    def _run_shared(
        self, X2, Y_full, CMASK, train_mask, time_slice, pool, col_idx
    ) -> None:
        X_flat, y_flat = _flatten_train_matrix(
            X2=X2,
            Y=Y_full,
            CMASK=CMASK,
            train_mask=train_mask,
            time_mask=time_slice,
        )
        logger.info(
            f"FeaturePreFilterComponent[shared]: design matrix shape="
            f"{X_flat.shape}"
        )
        X_pool = X_flat[:, col_idx]

        survivors = _run_filter_pipeline(
            X=X_pool,
            y=y_flat,
            feature_names=list(pool),
            fixed_features=list(self.config.fixed_features),
            filters=self.config.filters,
            log_prefix="[pre_filter:shared]",
        )
        # Preserve original ordering
        order = {f: i for i, f in enumerate(self.config.features)}
        survivors = sorted(survivors, key=lambda f: order.get(f, 10**9))

        save_yaml(
            data={"features": survivors},
            path=self._get_save_path() / "pre_filtered_features.yaml",
            verbose=True,
        )
        logger.info(
            f"FeaturePreFilterComponent[shared]: final pool size = "
            f"{len(survivors)} (from {len(pool)})"
        )

    # ------------------------------------------------------------------
    # Per-perforation mode
    # ------------------------------------------------------------------
    def _run_per_perf(
        self, X2, Y_full, CMASK, train_mask, time_slice, pool, col_idx
    ) -> None:
        C = X2.shape[0]
        order = {f: i for i, f in enumerate(self.config.features)}

        # Optional subsample of perforations for debug — defaults to all.
        max_perfs = int(getattr(self.config, "max_perforations", 0)) or C

        per_perf: Dict[int, List[str]] = {}
        union_keep = np.zeros(len(pool), dtype=bool)
        shared_keep = np.ones(len(pool), dtype=bool)

        iterator = tqdm(
            range(min(C, max_perfs)),
            desc="pre_filter[per_perf]",
            leave=True,
        )
        empty_perfs = 0
        for c in iterator:
            X_c, y_c = _flatten_train_matrix_per_perf(
                X2=X2,
                Y=Y_full,
                CMASK=CMASK,
                train_mask=train_mask,
                time_mask=time_slice,
                c=c,
            )
            if X_c.shape[0] == 0:
                # No valid training data for this perforation — fall
                # back to keeping the whole pool so the model can still
                # run (model itself decides what to do with empty perfs).
                empty_perfs += 1
                survivors = list(pool)
            else:
                X_pool_c = X_c[:, col_idx]
                survivors = _run_filter_pipeline(
                    X=X_pool_c,
                    y=y_c,
                    feature_names=list(pool),
                    fixed_features=list(self.config.fixed_features),
                    filters=self.config.filters,
                    log_prefix="",  # too noisy to log per-perf
                )

            survivors = sorted(
                set(survivors), key=lambda f: order.get(f, 10**9)
            )
            per_perf[int(c)] = survivors

            keep_idx = np.array([pool.index(f) for f in survivors], dtype=int)
            row = np.zeros(len(pool), dtype=bool)
            row[keep_idx] = True
            union_keep |= row
            shared_keep &= row

        if empty_perfs:
            logger.warning(
                f"FeaturePreFilterComponent[per_perf]: {empty_perfs} "
                f"perforations had no valid training rows; kept full pool "
                f"for those."
            )

        union_list = [f for f, k in zip(pool, union_keep) if k]
        shared_list = [f for f, k in zip(pool, shared_keep) if k]

        save_yaml(
            data={
                "mode": "per_perforation",
                "union": union_list,
                "shared": shared_list,
                "per_perforation": per_perf,
            },
            path=self._get_save_path() / "pre_filtered_features.yaml",
            verbose=True,
        )
        sizes = np.array([len(v) for v in per_perf.values()])
        logger.info(
            f"FeaturePreFilterComponent[per_perf]: pool={len(pool)}, "
            f"union={len(union_list)}, shared={len(shared_list)}, "
            f"per-perf size mean={sizes.mean():.1f} "
            f"min={sizes.min()} max={sizes.max()}"
        )
