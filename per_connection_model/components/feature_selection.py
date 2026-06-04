"""Feature selection component.

Methods
-------
* ``brute_force`` — exhaustive search over all subsets of a SHARED pool
                    (original behaviour). Does NOT support per-perforation
                    pre-filter pools.
* ``sffs``        — Sequential Forward Floating Selection, vectorised across
                    perforations. Honours per-perforation ALLOWED mask.
* ``lofo``        — Leave-One-Feature-Out backward elimination, vectorised
                    across perforations. Honours per-perforation ALLOWED mask.

Evaluation modes
----------------
* ``holdout`` (default)
* ``loso``  — Leave-One-Scenario-Out CV over `loso_scenarios` (defaults
              to `train_scenarios`). Per-perforation metric reported to the
              selector is the mean across folds.

Pre-filter integration
----------------------
Reads ``pre_filtered_features.yaml`` produced by FeaturePreFilterComponent.
Two formats are supported:

* Shared (back-compat):
      features: [name_a, name_b, ...]

* Per-perforation:
      mode: per_perforation
      union: [...]
      shared: [...]                # optional, informational
      per_perforation:
          0: [...]
          1: [...]
          ...

Per-perforation pools work transparently with `sffs` and `lofo`. They are
rejected (with a clear error) for `brute_force`.
"""

import warnings

warnings.filterwarnings("ignore")

import multiprocessing
import time
from itertools import combinations
from pathlib import Path
from typing import *

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from numpy.typing import NDArray
from tqdm.std import tqdm

from omega_parser.data.dataset import Dataset

from ..logger import logger
from ..models.reservoir.model import ReservoirModel
from ..utils.common import read_yaml, save_yaml
from ..utils.dataset import prepare_dataset
from ..utils.metrics import calculate_metrics
from .base import BaseComponent
from .feature_engineering import FeatureEngineeringComponent

# ======================================================================
# Small helpers
# ======================================================================


def _get_metric_column(config) -> str:
    return f"{config.metric}p{config.percentile}"


def _names_to_mask(
    features_set: Sequence[str], features_names2: List[str], C: int, F2: int
) -> NDArray:
    """Build a (C, F2) FMASK where every perforation has the *same* row."""
    row = np.array(
        [k in set(features_set) for k in features_names2], dtype=np.bool_
    )
    return np.broadcast_to(row[None, :], (C, F2)).copy()


def _mask_per_perf_to_features(
    fmask_per_perf: NDArray, features_names2: List[str]
) -> Dict[int, List[str]]:
    """Convert a (C, F2) per-perforation mask into {conn_id: [names]}."""
    out = {}
    F2 = len(features_names2)
    for c in range(fmask_per_perf.shape[0]):
        out[c] = [
            features_names2[j] for j in range(F2) if fmask_per_perf[c, j]
        ]
    return out


# ----------------------------------------------------------------------
# Pre-filter loader (returns one of two shapes)
# ----------------------------------------------------------------------


# ======================================================================
# Evaluator: encapsulates fit+predict+metrics for one FMASK
# ======================================================================


class _SelectionEvaluator:
    """Holds dataset + model + masks and evaluates a single FMASK."""

    def __init__(
        self,
        config,
        global_config,
        pos: int = 0,
        pos2: int = -1,
        features_set: Optional[List[str]] = None,
        conn_ids: Optional[NDArray] = None,
    ):
        self.config = config
        self._global_config = global_config
        self.pos = pos
        self.pos2 = pos2

        (
            self.dataset,
            self.fe_component,
            self.target_idx,
            self.start_timestamp_idx,
            self.actual_start_timestamp_idx,
            self.eval_time_mask,
            self.train_mask,
            self.Y_eval,
            self.FMASK_scale,
            self.FMASK_scale2,
            self.features_names,
            self.features_names2,
        ) = prepare_dataset(
            config.raw_data_dir,
            pos,
            pos2,
            global_config,
            features_set,
            conn_ids,
        )

        self.X_backup = self.dataset.perforation.features[pos].copy()
        self.X2_backup = self.dataset.perforation.features[pos2].copy()

        X = self.dataset.perforation.features[pos]
        X2 = self.dataset.perforation.features[pos2]
        self.CMASK = self.dataset.perforation.metadata.group_to_scenarios_mask
        self.C, self.T, self.N, _ = X.shape
        self.F2 = X2.shape[-1]

        self.model_config = dict(
            max_delta=config.prediction_adjustment_factor,
            bounds=config.bounds,
            fit_method=config.fit_method,
            epsilon=config.epsilon,
        )

        self.evaluation_mode = getattr(config, "evaluation_mode", "holdout")
        if self.evaluation_mode == "loso":
            self._loso_folds = self._build_loso_folds()
            logger.info(
                f"FeatureSelectionComponent: LOSO with "
                f"{len(self._loso_folds)} folds"
            )
        else:
            self._loso_folds = None

        # Pre-fit scalers once over train scenarios
        model = ReservoirModel(**self.model_config)
        model._fit_scalers(
            X=X[:, self.start_timestamp_idx :, self.train_mask],
            X2=X2[:, self.start_timestamp_idx :, self.train_mask],
            CMASK=self.CMASK[:, self.train_mask],
            FMASK_scale=self.FMASK_scale,
            FMASK_scale2=self.FMASK_scale2,
            features_names=self.features_names,
            features_names2=self.features_names2,
        )
        self._shared_scaler_scale = model.scaler_scale
        self._shared_scaler_min = model.scaler_min
        self._shared_scaler_scale_t = model._scaler_scale
        self._shared_scaler_min_t = model._scaler_min

    # ------------------------------------------------------------------
    def _build_loso_folds(self) -> List[Dict]:
        cfg = self.config
        scenarios_list = (
            getattr(cfg, "loso_scenarios", None) or cfg.train_scenarios
        )
        all_scenarios = self.dataset.scenarios

        if all_scenarios is None:
            tm = cfg.get_subset_mask(cfg.train_scenarios, "train")
            tr_idx = list(range(tm.start or 0, tm.stop or tm.start + 1))
            name_to_idx = dict(zip(cfg.train_scenarios, tr_idx))
        else:
            name_to_idx = {n: i for i, n in enumerate(all_scenarios)}

        N = self.N
        folds = []
        target_idx = self.target_idx
        X = self.dataset.perforation.features[self.pos]
        eval_time_mask = self.eval_time_mask

        for held in scenarios_list:
            if held not in name_to_idx:
                logger.warning(
                    f"LOSO: scenario {held} not in dataset, skipping"
                )
                continue
            held_idx = name_to_idx[held]
            fit_idx = [
                name_to_idx[s]
                for s in scenarios_list
                if s != held and s in name_to_idx
            ]
            if not fit_idx:
                continue
            fit_mask = np.zeros(N, dtype=bool)
            fit_mask[fit_idx] = True
            eval_mask = np.zeros(N, dtype=bool)
            eval_mask[held_idx] = True
            Y_held = X[:, eval_time_mask, eval_mask, target_idx].copy()
            folds.append(
                dict(
                    name=held, fit_mask=fit_mask, eval_mask=eval_mask, Y=Y_held
                )
            )
        return folds

    # ------------------------------------------------------------------
    def _restore(self) -> None:
        self.dataset.perforation.features[self.pos] = self.X_backup.copy()
        self.dataset.perforation.features[self.pos2] = self.X2_backup.copy()

    def _fresh_model(self) -> ReservoirModel:
        m = ReservoirModel(**self.model_config)
        m.scaler_scale = self._shared_scaler_scale
        m.scaler_min = self._shared_scaler_min
        m._scaler_scale = self._shared_scaler_scale_t
        m._scaler_min = self._shared_scaler_min_t
        return m

    def _eval_holdout(self, FMASK: NDArray) -> pd.DataFrame:
        m = self._fresh_model()
        m.fit(
            dataset=self.dataset,
            pos=self.pos,
            pos2=self.pos2,
            target_idx=self.target_idx,
            time_mask=slice(self.actual_start_timestamp_idx, None),
            scenarios_mask=self.train_mask,
            FMASK=FMASK,
            fe_component=self.fe_component,
        )
        m.predict(
            dataset=self.dataset,
            start_timestamp_idx=self.actual_start_timestamp_idx,
            pos=self.pos,
            pos2=self.pos2,
            apply_fe_component_before=False,
        )
        Y_pred = self.dataset.perforation.features[self.pos][
            ..., self.target_idx
        ][:, self.eval_time_mask]
        metrics_ = calculate_metrics(
            Y=self.Y_eval,
            Y_pred=Y_pred,
            CMASK=self.CMASK,
            epsilon=1e-8,
            percentile=self.config.percentile,
        )
        self._restore()
        return pd.DataFrame(metrics_)

    def _eval_loso(self, FMASK: NDArray) -> pd.DataFrame:
        per_fold = []
        for fold in self._loso_folds:
            m = self._fresh_model()
            m.fit(
                dataset=self.dataset,
                pos=self.pos,
                pos2=self.pos2,
                target_idx=self.target_idx,
                time_mask=slice(self.actual_start_timestamp_idx, None),
                scenarios_mask=fold["fit_mask"],
                FMASK=FMASK,
                fe_component=self.fe_component,
            )
            m.predict(
                dataset=self.dataset,
                start_timestamp_idx=self.actual_start_timestamp_idx,
                pos=self.pos,
                pos2=self.pos2,
                apply_fe_component_before=False,
                scenarios_mask=fold["eval_mask"],
            )
            Y_pred = self.dataset.perforation.features[self.pos][
                ..., self.target_idx
            ][:, self.eval_time_mask][:, :, fold["eval_mask"]]
            metrics_ = calculate_metrics(
                Y=fold["Y"][..., None],
                Y_pred=Y_pred,
                CMASK=self.CMASK[:, fold["eval_mask"]],
                epsilon=1e-8,
                percentile=self.config.percentile,
            )
            per_fold.append(pd.DataFrame(metrics_))
            self._restore()
        concat = pd.concat(per_fold, keys=range(len(per_fold)))
        return concat.groupby(level=1).mean(numeric_only=True)

    def evaluate(self, FMASK: NDArray) -> pd.DataFrame:
        if self.evaluation_mode == "loso":
            return self._eval_loso(FMASK)
        return self._eval_holdout(FMASK)

    def metric_vector(self, FMASK: NDArray) -> NDArray:
        df = self.evaluate(FMASK)
        v = df[_get_metric_column(self.config)].to_numpy(dtype=np.float64)
        if not self.config.metric_ascending:
            v = -v
        return v


# ======================================================================
# Main component
# ======================================================================


class FeatureSelectionComponent(BaseComponent):
    """Feature selection with brute-force, SFFS, LOFO; holdout/LOSO scoring;
    optional per-perforation pre-filter pools."""

    # ------------------------------------------------------------------
    def _execute(self) -> None:
        method = self.config.method
        if method == "brute_force":
            self._brute_force()
        elif method == "sffs":
            self._sffs()
        elif method == "lofo":
            self._lofo()
        else:
            raise ValueError(f"Unknown fs method: {method}")

    # ------------------------------------------------------------------
    # Pre-filter resolution
    # ------------------------------------------------------------------

    def _load_prefiltered(
        self,
    ) -> Tuple[str, Union[List[str], Dict[int, List[str]]]]:
        """Locate and parse the pre-filter artifact.

        Returns
        -------
        mode : "shared" | "per_perforation" | "none"
        payload : list of feature names (shared / none) or
                dict {conn_id: [features]} (per_perforation)
        """
        p = (
            self._get_save_path("FeaturePreFilterComponent")
            / "pre_filtered_features.yaml"
        )
        if p.exists():
            data = read_yaml(p)
            if (
                isinstance(data, dict)
                and data.get("mode") == "per_perforation"
            ):
                per_perf = data.get("per_perforation", {}) or {}
                per_perf = {int(k): list(v) for k, v in per_perf.items()}
                logger.info(
                    f"FeatureSelectionComponent: loaded per-perforation pre-"
                    f"filter from {p} (n_perf={len(per_perf)})"
                )
                return "per_perforation", per_perf
            feats = list((data or {}).get("features", []))
            if feats:
                logger.info(
                    f"FeatureSelectionComponent: loaded shared pre-filter "
                    f"pool of {len(feats)} features from {p}"
                )
                return "shared", feats

        if isinstance(self.config.features, dict):
            name = "perf_group"
        else:
            name = "none"

        return name, self.config.features

    def _resolve_pool_and_allowed(
        self,
        features_names2: List[str],
        C: int,
        F2: int,
    ) -> Tuple[List[str], List[str], NDArray, str]:
        """Resolve the candidate pool + per-perforation ALLOWED matrix.

        Returns
        -------
        pool : list[str]
            All feature names that any perforation is allowed to consider
            (= union of per-perf pools, or the shared pool).
        variable : list[str]
            pool minus fixed_features.
        allowed : (C, F2) bool
            allowed[c, j] = perforation c may include feature j.
        mode : "none" | "shared" | "per_perforation"
        """
        mode, payload = self._load_prefiltered()
        fixed = list(self.config.fixed_features)

        if mode == "per_perforation":
            per_perf: Dict[int, List[str]] = payload
            # Union pool
            union = set()
            for v in per_perf.values():
                union.update(v)
            for f in fixed:
                union.add(f)
            pool = [f for f in self.config.features if f in union]
            # Make sure we don't lose any unknown-ordered names
            for f in union:
                if f not in pool:
                    pool.append(f)

            allowed = np.zeros((C, F2), dtype=bool)
            # Fixed features always allowed for every perforation
            fixed_idx = [
                features_names2.index(f) for f in fixed if f in features_names2
            ]
            if fixed_idx:
                allowed[:, np.array(fixed_idx, dtype=int)] = True

            # Build allowed rows
            missing_perfs = 0
            for c in range(C):
                if c not in per_perf:
                    # Treat as "no constraint" — allow union pool
                    missing_perfs += 1
                    feats = pool
                else:
                    feats = per_perf[c] + fixed
                idx = [
                    features_names2.index(f)
                    for f in feats
                    if f in features_names2
                ]
                if idx:
                    allowed[c, np.array(idx, dtype=int)] = True
            if missing_perfs:
                logger.warning(
                    f"FeatureSelectionComponent: {missing_perfs} perforations "
                    f"missing from per-perf pre-filter; granted full union pool."
                )
        else:
            # Shared (or none): pool is whatever loader returned + fixed
            pool = list(payload)
            for f in fixed:
                if f not in pool:
                    pool.append(f)
            allowed = np.zeros((C, F2), dtype=bool)
            pool_idx = [
                features_names2.index(f) for f in pool if f in features_names2
            ]
            if pool_idx:
                allowed[:, np.array(pool_idx, dtype=int)] = True

        variable = [f for f in pool if f not in set(fixed)]
        return pool, variable, allowed, mode

    # ------------------------------------------------------------------
    def _save_results(
        self,
        metrics_df,
        feature_sets,
        best_features,
        method: str,
    ) -> None:
        metrics_df.to_parquet(
            self._get_save_path() / f"{method}.parquet",
            index=False,
        )
        save_yaml(
            data={"features": feature_sets},
            path=self._get_save_path() / f"{method}_features_sets.yaml",
        )
        save_yaml(
            data=best_features,
            path=self._get_save_path() / "features.yaml",
            verbose=True,
        )

    # ==================================================================
    # 1) BRUTE FORCE
    # ==================================================================

    def _process_perf_group_brute_force(
        self,
        pos: int,
        pos2: int,
        pool: List[str],
        fixed: List[str],
        perf_group_id: int = 0,
        all_features_sets: Optional[List[Tuple[str, ...]]] = None,
        conn_ids: Optional[NDArray] = None,
        all_specified_conn_ids: Optional[NDArray] = None,
    ) -> Tuple[pd.DataFrame, List[List[str]]]:

        save_dir = self._get_save_path() / "backup_brute_force"
        save_dir.mkdir(exist_ok=True, parents=False)

        variable = [f for f in pool if f not in set(fixed)]

        feature_sets: List[List[str]] = [fixed] + [
            sorted(fixed + list(combo))
            for r in range(1, len(variable) + 1)
            for combo in combinations(variable, r)
        ]
        feature_sets = sorted(feature_sets)

        suffix = ""
        if conn_ids is not None:
            if len(conn_ids) > 0:
                suffix = f", n_conns={len(conn_ids)}"
            else:
                suffix = f", n_conns=<remaining>"

        logger.info(
            f"Brute force: pool={len(pool)}, variable={len(variable)}, "
            f"subsets={len(feature_sets)}{suffix}"
        )

        save_path = save_dir / f"{perf_group_id}.parquet"
        if save_path.exists():
            logger.info("Reading existing results...")
            return pd.read_parquet(save_path), feature_sets

        n_jobs = getattr(self.config, "n_jobs", 1)
        if n_jobs == -1:
            n_jobs = multiprocessing.cpu_count()
        n_jobs = max(1, min(n_jobs, len(feature_sets)))

        model_config = dict(
            max_delta=self.config.prediction_adjustment_factor,
            bounds=self.config.bounds,
            fit_method=self.config.fit_method,
            epsilon=self.config.epsilon,
        )

        if n_jobs <= 0:
            raise NotImplementedError("Not supported")
        else:
            logger.info(
                f"Brute force parallel: {n_jobs}/{multiprocessing.cpu_count()} cores"
            )
            fidx = [
                (
                    all_features_sets.index(fs)
                    if all_features_sets is not None
                    else i
                )
                for i, fs in enumerate(feature_sets)
            ]
            metrics_rows = [
                pd.read_parquet(
                    save_dir / f"{perf_group_id}_{fidx[i]}.parquet"
                )
                for i in range(len(feature_sets))
                if (save_dir / f"{perf_group_id}_{fidx[i]}.parquet").exists()
            ]
            args = [
                (
                    pos,
                    pos2,
                    fidx[i],
                    fs,
                    conn_ids,
                    all_specified_conn_ids,
                    model_config,
                    self._config,
                    self.config.percentile,
                    getattr(self.config, "evaluation_mode", "holdout"),
                    getattr(self.config, "loso_scenarios", None),
                    save_dir,
                    perf_group_id,
                )
                for i, fs in enumerate(feature_sets)
                if not (
                    save_dir / f"{perf_group_id}_{fidx[i]}.parquet"
                ).exists()
            ]
            logger.info(
                f"Completed: {len(metrics_rows)} | Remaining: {len(args)}"
            )
            with parallel_config(backend="loky", inner_max_num_threads=1):
                results = Parallel(
                    n_jobs=n_jobs,
                    verbose=10 if self.config.verbose else 0,
                    batch_size="auto",
                )(delayed(_brute_force_worker)(*a) for a in args)
            metrics_rows.extend([r for r in results if r is not None])

        if not metrics_rows:
            logger.error("No metrics computed.")
            return None, None

        metrics_df = pd.concat(metrics_rows, ignore_index=True)
        metrics_df.to_parquet(save_path, index=False)

        return metrics_df, feature_sets

    def _brute_force(self) -> None:
        # Detect per-perforation pre-filter early and refuse cleanly.
        mode_only, pool = self._load_prefiltered()
        if mode_only == "per_perforation":
            raise ValueError(
                "FeatureSelectionComponent.brute_force does not support a "
                "per-perforation pre-filter pool (subset enumeration "
                "semantics break down — `features_set_id` would no longer "
                "uniquely identify what each perforation was evaluated on). "
                "Use `method: sffs` or `method: lofo`, or switch the pre-"
                "filter to `mode: shared`."
            )

        pos, pos2 = 1, 2
        # Use the shared/none branch to build the pool
        # (we still call _resolve_pool_and_allowed for symmetry but it's
        # not strictly needed here)
        # Build feature_sets like the original code.

        if mode_only == "perf_group":

            features_sets = []
            fixed = self.config.fixed_features
            all_specified_conn_ids = []
            for pool_, conn_ids in pool.items():
                features_sets.extend(
                    [tuple(fixed)]
                    + [
                        tuple(sorted(fixed + list(combo)))
                        for r in range(1, len(pool_) + 1)
                        for combo in combinations(pool_, r)
                    ]
                )
                all_specified_conn_ids.extend(conn_ids)

            features_sets = (
                pd.Series(features_sets)
                .drop_duplicates()
                .sort_values()
                .tolist()
            )

            all_specified_conn_ids = np.array(
                all_specified_conn_ids, dtype=np.uint32
            )

            features_sets = list(map(list, features_sets))
            metrics_df = []
            for i, (pool_, conn_ids) in enumerate(pool.items()):
                metrics_df.append(
                    self._process_perf_group_brute_force(
                        pos=pos,
                        pos2=pos2,
                        pool=list(set(pool_) | set(fixed)),
                        fixed=fixed,
                        conn_ids=np.array(conn_ids, dtype=np.uint32),
                        perf_group_id=i,
                        all_features_sets=features_sets,
                        all_specified_conn_ids=all_specified_conn_ids,
                    )[0]
                )
            metrics_df = pd.concat(metrics_df)

        else:

            metrics_df, features_sets = self._process_perf_group_brute_force(
                pos=pos,
                pos2=pos2,
                pool=list(set(pool) | set(self.config.fixed_features)),
                fixed=self.config.fixed_features,
            )

        features_sets = list(map(list, features_sets))
        metric_col = _get_metric_column(self.config)
        metrics_df.sort_values(
            by=["conn_id", metric_col, "n_features"],
            ascending=[True, self.config.metric_ascending, True],
            inplace=True,
        )
        best = (
            metrics_df.drop_duplicates(subset="conn_id", keep="first")
            .set_index("conn_id")["features_set_id"]
            .apply(lambda i: features_sets[int(i)])
            .to_dict()
        )
        self._save_results(metrics_df, features_sets, best, "brute_force")


# ======================================================================
# Worker for brute-force parallel mode (unchanged semantics; shared pool only)
# ======================================================================


def _brute_force_worker(
    pos: int,
    pos2: int,
    feature_set_idx: int,
    features_set: List[str],
    conn_ids: Optional[NDArray],
    all_specified_conn_ids: Optional[NDArray],
    model_config: Dict,
    fe_component_config: Dict,
    percentile: float,
    evaluation_mode: str,
    loso_scenarios: Optional[List[str]],
    backup_dir: Path,
    perf_group_id: int = 0,
) -> Optional[pd.DataFrame]:
    if not features_set:
        return None

    save_path = backup_dir / f"{perf_group_id}_{feature_set_idx}.parquet"
    if save_path.exists():
        return pd.read_parquet(save_path)

    (
        dataset,
        fe_component,
        conn_ids,
        start_idx,
        actual_start_idx,
        eval_time_mask,
        train_mask,
        features_to_scale,
    ) = prepare_dataset(
        Path(fe_component_config["default"]["raw_data_dir"]),
        pos,
        pos2,
        fe_component_config,
        features_set,
        conn_ids,
        all_specified_conn_ids,
    )

    features_idx = dataset.perforation.features_idx
    target_idx = features_idx[fe_component.config.target]
    X2 = dataset.perforation.features[pos2].copy()
    Y = dataset.perforation.features[target_idx[0]][..., target_idx[1]].copy()
    CMASK = dataset.perforation.metadata.group_to_scenarios_mask
    C, T, N, F2 = X2.shape

    FMASK = _names_to_mask(
        features_set, dataset.perforation.features_names[pos2], C, F2
    )

    # train_mask = slice(None)

    model = ReservoirModel(**model_config)
    model.fit_scalers(
        dataset=dataset,
        pos2=pos2,
        target=fe_component.config.target,
        features_to_scale=features_to_scale,
        time_mask=slice(start_idx, None),
        scenarios_mask=train_mask,
    )

    if evaluation_mode == "loso":
        all_scen = dataset.scenarios
        scenarios_list = loso_scenarios or all_scen
        name_to_idx = (
            {n: i for i, n in enumerate(all_scen)} if all_scen else {}
        )
        rows = []
        for held in scenarios_list:
            if held not in name_to_idx:
                continue
            held_idx = name_to_idx[held]
            fit_idx = [name_to_idx[s] for s in scenarios_list if s != held]
            if not fit_idx:
                continue
            fmask = np.zeros(N, dtype=bool)
            fmask[fit_idx] = True
            emask = np.zeros(N, dtype=bool)
            emask[held_idx] = True
            Y_held = Y[:, eval_time_mask, emask, None].copy()

            m2 = ReservoirModel(**model_config)
            m2.scaler_scale = model.scaler_scale
            m2.scaler_min = model.scaler_min
            m2.scaler_scale_target = model.scaler_scale_target
            m2.scaler_min_target = model.scaler_min_target
            m2._is_scalers_fitted = True
            m2.fit(
                dataset=dataset,
                pos2=pos2,
                target=fe_component.config.target,
                time_mask=slice(actual_start_idx, None),
                scenarios_mask=fmask,
                FMASK=FMASK,
                fe_component=fe_component,
            )
            m2.predict(
                dataset=dataset,
                start_timestamp_idx=actual_start_idx,
                pos=pos,
                pos2=pos2,
                apply_fe_component_before=False,
                scenarios_mask=emask,
            )
            Y_pred = dataset.perforation.features[target_idx[0]][
                ..., target_idx[1]
            ][:, eval_time_mask][:, :, emask]
            metrics_ = calculate_metrics(
                Y=Y_held,
                Y_pred=Y_pred,
                CMASK=CMASK[:, emask],
                epsilon=1e-8,
                percentile=percentile,
            )
            rows.append(pd.DataFrame(metrics_))
            dataset.perforation.features[target_idx[0]][
                ..., target_idx[1]
            ] = Y.copy()
            dataset.perforation.features[pos2] = X2.copy()
        if not rows:
            return None
        concat = pd.concat(rows, keys=range(len(rows)))
        df = concat.groupby(level=1).mean(numeric_only=True)
        if conn_ids is not None:
            df["conn_id"] = conn_ids
        else:
            df.reset_index(names="conn_id", inplace=True)
        df["features_set_id"] = feature_set_idx
        df["n_features"] = len(features_set)

        df.to_parquet(save_path, index=False)

        return df

    # holdout
    model.fit(
        dataset=dataset,
        pos2=pos2,
        target=fe_component.config.target,
        time_mask=slice(actual_start_idx, None),
        scenarios_mask=train_mask,
        FMASK=FMASK,
        fe_component=fe_component,
    )
    model.predict(
        dataset=dataset,
        start_timestamp_idx=actual_start_idx,
        pos=pos,
        pos2=pos2,
        apply_fe_component_before=False,
    )
    metrics_ = calculate_metrics(
        Y=Y[:, eval_time_mask],
        Y_pred=dataset.perforation.features[target_idx[0]][..., target_idx[1]][
            :, eval_time_mask
        ],
        CMASK=CMASK,
        epsilon=1e-8,
        percentile=percentile,
    )
    df = pd.DataFrame(metrics_)
    if conn_ids is not None:
        df["conn_id"] = conn_ids
    else:
        df.reset_index(names="conn_id", inplace=True)
    df["features_set_id"] = feature_set_idx
    df["n_features"] = len(features_set)

    df.to_parquet(save_path, index=False)

    return df
