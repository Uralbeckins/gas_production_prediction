"""Configuration management for omega_model."""

import multiprocessing
from datetime import datetime
from pathlib import Path
from typing import *

import networkx as nx
import numpy as np
from numpy.typing import NDArray
import matplotlib.pyplot as plt
from pydantic import BaseModel, Field, model_validator

from .logger import logger
from .utils.common import read_yaml

###################################################################################
### Components related config


class DateRangeConfig(BaseModel):

    start: datetime
    end: datetime
    freq: str


class BaseComponentConfig(BaseModel):
    """Base config for processing components"""

    start_timestamp: datetime = Field(
        description=(
            "Timestamp from which the forecasting period starts "
            "according to a TNavigator model"
        )
    )

    actual_start_timestamp: datetime = Field(
        description=(
            "Timestamp from which the forecasting period will start when using a multi"
            "model. If it is more than start_timestamp then some BASE rsm data will "
            "be used as a history. Moreover, it will not be allowed to put any events "
            "between start_timestamp and actual_start_timestamp"
            # TODO - implement the restrictions
        )
    )

    end_timestamp: datetime = Field(
        description="Timestamp when the forecast ends",
    )

    train_scenarios: List[str] = Field(
        description="List of scenarios to validate a reservoir model on",
        default=[],
    )

    validation_scenarios: List[str] = Field(
        description="List of scenarios to validate a reservoir model on",
        default=[],
    )

    test_scenarios: List[str] = Field(
        description="List of scenarios to test a reservoir model on",
        default=[],
    )

    base_dir: Optional[Path] = Field(
        default=None,
        description=(
            "Path to a directory where all related files will be saved and stored"
        ),
    )
    raw_data_dir: Path

    experiment_name: str = Field(
        description=("Experiment name for running pipeline")
    )

    ###

    features_to_scale: Optional[List[str]] = Field(
        description="List of features that will be scaled in a reservoir model",
        default=None,
    )

    target: str

    evaluation_timestamps: DateRangeConfig

    ### COMPONENT RELATED PARAMETERS

    save_dir: Optional[Path] = Field(
        default=None,
        description=(
            "Path where data for the corresponding component should be saved "
            "relative to base_dir"
        ),
    )

    skip: bool = Field(
        description="Whether to skip the execution of a corresponding component",
        default=False,
    )

    as_experiment: bool

    verbose: bool

    ### RESERVOIR MODEL STUFF

    prediction_adjustment_factor: float = Field(
        description=(
            "Adjustment factors for predicted CBP (BSWAT) value which tells what is "
            "the max MAPE (MAE) score is allowed between prediction and last CBP "
            "(BSWAT) value. Basically, it does not allow the prediction to be too far"
            "from the last value."
        ),
    )

    bounds: Optional[
        Union[Tuple[Union[float, int], Union[float, int]], Tuple[str, str]]
    ] = Field(
        description=(
            "Defines the pressure bound within which the predicted CBP"
            "can be (it will be forced)."
        ),
    )

    fit_method: str

    epsilon: float = Field(ge=1e-10, le=1)

    @model_validator(mode="after")
    def handler(self) -> "BaseComponentConfig":
        """
        Validates or transforms parameters

        Returns:
            BaseComponentConfig:
                The validated and transformed configuration.
        """

        if self.base_dir is not None:
            if not self.base_dir.exists():
                msg = f"base_dir path does not exist: {self.base_dir}"
                logger.error(msg)
                raise OSError(msg)
            if not self.base_dir.is_dir():
                msg = (
                    f"base_dir must be a path to a directory: {self.base_dir}"
                )
                logger.error(msg)
                raise OSError(msg)
        else:
            logger.warning("Base dir was not specified")

        if self.save_dir is not None:
            path = self.base_dir / self.save_dir
            path.mkdir(exist_ok=True, parents=False)
        else:
            logger.warning("Save dir was not specified")

        # if not self.save_dir.is_dir():
        #     msg = f"save_dir must be a path to a directory: {self.save_dir}"
        #     logger.error(msg)
        #     raise OSError(msg)

        if (self.prediction_adjustment_factor is not None) and (
            not (
                self.prediction_adjustment_factor >= 0.01
                and self.prediction_adjustment_factor <= 0.5
            )
        ):
            msg = f"prediction_adjustment_factor must be between 0.01 and 0.5, got {self.prediction_adjustment_factor}"
            logger.error(msg)
            raise ValueError(msg)

        return self

    def get_subset_mask(
        self,
        scenarios: List[str],
        subset: Literal["train", "val", "test", "train + val", "all"],
    ) -> slice:
        """Return a mask as a slice for a requsted subset of scenarios"""

        if subset == "train":
            idx_start = scenarios.index(self.train_scenarios[0])
            idx_end = scenarios.index(self.train_scenarios[-1]) + 1
        elif subset == "val":
            idx_start = scenarios.index(self.validation_scenarios[0])
            idx_end = scenarios.index(self.validation_scenarios[-1]) + 1
        elif subset == "test":
            idx_start = scenarios.index(self.test_scenarios[0])
            idx_end = scenarios.index(self.test_scenarios[-1]) + 1
        elif subset == "train + val":
            idx_start = scenarios.index(self.train_scenarios[0])
            idx_end = scenarios.index(self.validation_scenarios[-1]) + 1
        elif subset == "all":
            idx_start = scenarios.index(self.train_scenarios[0])
            idx_end = scenarios.index(self.test_scenarios[-1]) + 1
        else:
            msg = f"Uknown 'subset': {subset}"
            logger.error(msg)
            raise ValueError(msg)

        return slice(idx_start, idx_end if idx_end < len(scenarios) else None)


class FeatureToAddConfig(BaseModel):
    """Defines configuration for a feature that will be added during FE process"""

    name: str = Field(description="Feature name")

    func: Optional[str] = Field(
        description=(
            "Function name that is used to generate the feature. "
            "Function must be defined as a part of the FeatureEngineeringComponent"
            "If provided then overrules anything defined later."
        ),
        default=None,
    )

    groupby: Optional[List[str]] = Field(
        description=(
            "Columns to groupby on when calculating new feature via defined "
            "aggregation"
        ),
        default=None,
    )

    feature: str = Field(
        description=(
            "Column on which the aggregation will be applied when calculating "
            "new feature via defined aggregation. Or a base feature from which a new "
            "is generated via func"
        ),
    )

    agg: Optional[str] = Field(
        description=(
            "Aggregation type that will be applied when calculating new feature via "
            "defined aggregation"
        ),
        default=None,
    )

    add_to_main: bool = Field(
        description=(
            "Whether a new feature will be directly used in the model. Defaults to True"
        ),
        default=True,
    )

    func_kwargs: Dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def handler3(self) -> "FeatureToAddConfig":
        """
        Validates provided configuration.

        Returns:
            FeatureToAddConfig:
                Validated configuration.
        """

        if (
            (self.func is None)
            and (self.feature is None)
            and (self.agg is None)
        ):
            msg = "At least func or feature with agg must be specified"
            logger.error(msg)
            raise ValueError(msg)

        return self


class FeatureToLagConfig(BaseModel):
    """Defines configuration for a lag feature"""

    name: str = Field(description="Feature name")

    lags: List[int] = Field(
        description="List of lags to add",
    )

    fill_value: Optional[Union[List[str], int, float]] = Field(
        description=(
            "Fill value to use when it is impossible to calculate a lag. "
            "If List[str] then sequentially a value from a provided column is used "
            "as a filler (e.g. if first column in the list also has None value then "
            "the second column in the list is used and so on ...)"
            "If not provided then np.nan is used."
        ),
    )

    is_persistent: bool

    @model_validator(mode="after")
    def handler3(self) -> "FeatureToLagConfig":
        """
        Transforms certain config data

        Returns:
            FeatureToLagConfig:
                Transformed config.
        """

        if self.fill_value is None:
            self.fill_value = np.nan

        return self


class FeatureEngineeringComponentConfig(BaseComponentConfig):
    """Config for the FeatureEngineeringComponent"""

    persistent_features_to_add: Optional[List[FeatureToAddConfig]] = Field(
        description=(
            "List of configurations for features to add that remain constant across "
            "all timestamps"
        ),
        default=None,
    )
    non_persistent_features_to_add: Optional[List[FeatureToAddConfig]] = Field(
        description=(
            "List of configurations for features to add that can vary across "
            "timestamps"
        ),
        default=None,
    )
    features_to_lag: Optional[List[FeatureToLagConfig]] = Field(
        description="List of configurations for lag features to add",
        default=None,
    )

    def get_all_features(self) -> List[str]:
        """Gets all features from the config"""

        features = set()
        if self.persistent_features_to_add is not None:
            for cfg in self.persistent_features_to_add:
                features.add(cfg.name)
                features.add(cfg.feature)
        if self.non_persistent_features_to_add is not None:
            for cfg in self.non_persistent_features_to_add:
                features.add(cfg.name)
                features.add(cfg.feature)
        if self.features_to_lag is not None:
            for cfg in self.features_to_lag:
                features.add(cfg.name)
                for lag in cfg.lags:
                    features.add(f"{cfg.name}_lag_{lag}")
        return features

    def get_new_features(self) -> Tuple[List[str], List[str]]:
        """Gets new features from the config"""

        features = []
        features2 = []
        if self.persistent_features_to_add is not None:
            for cfg in self.persistent_features_to_add:
                if cfg.add_to_main:
                    features2.append(cfg.name)
                else:
                    features.append(cfg.name)
        if self.non_persistent_features_to_add is not None:
            for cfg in self.non_persistent_features_to_add:
                if cfg.add_to_main:
                    features2.append(cfg.name)
                else:
                    features.append(cfg.name)
        if self.features_to_lag is not None:
            for cfg in self.features_to_lag:
                features2.extend([f"{cfg.name}_lag_{k}" for k in cfg.lags])
        return features, features2

    def get_features_graph(self) -> nx.DiGraph:
        """Creates a directed graph which represents how the features are created"""

        edges = []
        for cfg in self.persistent_features_to_add:
            edges.append((cfg.feature, cfg.name))
        for cfg in self.non_persistent_features_to_add:
            edges.append((cfg.feature, cfg.name))
        for cfg in self.features_to_lag:
            edges.extend([(cfg.name, f"{cfg.name}_lag_{k}") for k in cfg.lags])

        return nx.from_edgelist(edges, create_using=nx.DiGraph)

    def draw_feature_generation_graph(
        self, figsize: Tuple[int, int] = (15, 10)
    ) -> None:

        def hierarchy_pos(G):
            if not nx.is_directed_acyclic_graph(G):
                raise ValueError("Graph must be a DAG for hierarchical layout")
            layers = list(nx.topological_generations(G))
            pos = {}
            for y, layer in enumerate(layers):
                for x, node in enumerate(layer):
                    pos[node] = (x, -y)
            return pos

        G = self.get_features_graph()
        fig = plt.figure(figsize=figsize)
        nx.draw(
            G,
            hierarchy_pos(G),
            with_labels=True,
            node_size=1000,
            node_color="lightblue",
            font_size=7,
            font_color="black",
            font_weight="bold",
        )
        fig.show()

    def filter_config(self, features: List[str]) -> None:
        """
        Filters feature engineering config so that only neceessary steps are kept
        to generate features in `features` list
        """

        G = self.get_features_graph()
        nodes = features.copy()
        edges = set()

        while nodes:
            n = nodes.pop()
            for p in G.predecessors(n):
                edges.add((p, n))
                nodes.append(p)

        nodes = set([k for v in edges for k in v])

        cfgs = []
        for cfg in self.features_to_lag:
            if cfg.name not in nodes:
                continue
            cfg.lags = [i for i in cfg.lags if f"{cfg.name}_lag_{i}" in nodes]
            cfgs.append(cfg)
        self.features_to_lag = cfgs

        cfgs = []
        for cfg in self.persistent_features_to_add:
            if cfg.name not in nodes:
                continue
            cfgs.append(cfg)
        self.persistent_features_to_add = cfgs

        cfgs = []
        for cfg in self.non_persistent_features_to_add:
            if cfg.name not in nodes:
                continue
            cfgs.append(cfg)
        self.non_persistent_features_to_add = cfgs

    def get_features_to_scale(self) -> List[str]:

        all_features = self.get_all_features()
        features_to_scale = list(
            set(
                [
                    k
                    for k in all_features
                    if any(v in k for v in self.features_to_scale)
                    and ("lag" not in k)
                ]
            )
        )
        if (self.target not in features_to_scale) and any(
            v in self.target for v in self.features_to_scale
        ):
            features_to_scale.append(self.target)

        return features_to_scale


# ----------------------------------------------------------------------
# NEW: pre-filter component config
# ----------------------------------------------------------------------


class PreFilterStepConfig(BaseModel):
    """One step in the pre-filter pipeline."""

    name: Literal[
        "variance",
        "target_correlation",
        "mutual_info",
        "collinearity",
        "vif",
    ] = Field(description="Filter name")
    params: Dict[str, Any] = Field(default_factory=dict)


class FeaturePreFilterComponentConfig(BaseComponentConfig):
    """Config for the FeaturePreFilterComponent.

    Two output modes:

    * ``mode="shared"`` (default): one feature subset for ALL perforations.
      Compatible with every FeatureSelection method (brute_force / sffs /
      lofo).
    * ``mode="per_perforation"``: each perforation gets its own subset,
      computed from that perforation's own training rows. Compatible with
      `sffs` and `lofo` only — `brute_force` will raise a clear error.
    """

    apply: bool = Field(
        default=True,
        description=(
            "If False the component writes the *input* pool unchanged. "
            "Useful for ablations / comparing 'no pre-filter' baselines."
        ),
    )

    mode: Literal["shared", "per_perforation"] = Field(
        default="shared",
        description=(
            "Pre-filter output mode. 'shared' yields one feature list for "
            "every perforation; 'per_perforation' yields one list per "
            "perforation (only compatible with sffs / lofo)."
        ),
    )

    max_perforations: int = Field(
        default=0,
        description=(
            "Per-perforation mode only: limit the number of perforations "
            "processed (debug knob). 0 = all."
        ),
    )

    features: List[str] = Field(
        description="Candidate feature pool (same list as in FeatureSelection).",
    )

    fixed_features: List[str] = Field(
        default_factory=list,
        description="Features that must survive every filter (never dropped).",
    )

    filters: List[PreFilterStepConfig] = Field(
        default_factory=lambda: [
            PreFilterStepConfig(
                name="variance", params={"min_variance": 1e-8}
            ),
            PreFilterStepConfig(
                name="target_correlation",
                params={"top_k": 80, "method": "pearson", "abs": True},
            ),
            PreFilterStepConfig(
                name="collinearity",
                params={"max_abs_corr": 0.95},
            ),
        ],
        description="Ordered list of filters to apply.",
    )


# ----------------------------------------------------------------------
# MODIFY: FeatureSelectionComponentConfig (replace existing class with this)
# ----------------------------------------------------------------------


class FeatureSelectionComponentConfig(BaseComponentConfig):
    """Config for the FeatureSelectionComponent (extended)."""

    features: Union[
        List[str],
        Dict[Tuple[str, ...], List[int]],
    ] = Field(
        description=(
            "List of all possible features, or a dict mapping a feature-pool "
            "tuple to a list of perforation ids. Exactly one key must have an "
            "empty list [] as value; that pool is used for the remaining perforations."
        ),
    )

    fixed_features: List[str] = Field(description="List of fixed features")

    method: Literal["brute_force", "sffs", "lofo"] = Field(
        description="Selection method",
    )

    metric: Literal["MAPE", "MAE"] = Field(description="Selection metric")
    metric_ascending: bool = Field(
        description="If True, lower metric is better",
    )
    percentile: Union[float, int] = Field(ge=0, le=100)
    n_jobs: int = Field(ge=-1, le=multiprocessing.cpu_count())

    # ---- Evaluation mode ---------------------------------------------
    evaluation_mode: Literal["holdout", "loso"] = Field(
        default="holdout",
        description=(
            "Evaluation strategy used to score each candidate feature set.\n"
            " * 'holdout' (default): fit on train scenarios, score on the "
            "   validation scenario(s) (original behaviour).\n"
            " * 'loso' (Leave-One-Scenario-Out): for each scenario in "
            "   `loso_scenarios` (defaults to `train_scenarios`), fit on "
            "   the rest and score on that one; the per-perforation metric "
            "   used by the selector is the mean across folds."
        ),
    )
    loso_scenarios: Optional[List[str]] = Field(
        default=None,
        description=(
            "Scenarios to use for LOSO folds. If None, `train_scenarios` "
            "is used. Ignored when evaluation_mode != 'loso'."
        ),
    )

    # ---- SFFS / LOFO hyper-parameters --------------------------------
    max_features: int = Field(
        default=10**6,
        description="SFFS upper bound on number of selected features per perf.",
    )
    min_features: int = Field(
        default=1,
        description="LOFO lower bound on number of features per perf.",
    )
    max_iterations: int = Field(
        default=200,
        description="Hard cap on SFFS/LOFO iterations.",
    )
    improvement_tol: float = Field(
        default=0.0,
        description=(
            "Minimum metric improvement (in the same units as `metric`) "
            "required to accept a move. >0 reduces noise-driven churn."
        ),
    )
    aggressive: bool = Field(
        default=False,
        description=(
            "LOFO only: if True, drop the least-harmful feature each round "
            "even when no removal strictly improves the metric."
        ),
    )

    @model_validator(mode="after")
    def _check_loso(self) -> "FeatureSelectionComponentConfig":
        if self.evaluation_mode == "loso":
            scen = self.loso_scenarios or self.train_scenarios
            if len(scen) < 2:
                raise ValueError(
                    "LOSO requires at least 2 scenarios in "
                    "loso_scenarios / train_scenarios."
                )
        return self


class FeatureSelectionSecondaryComponentConfig(BaseComponentConfig):

    metric: Literal["MAPE", "MAE"] = Field(
        description=(
            "Metric to use when evaluating features subset. Can be MAE, MAPE"
        ),
    )

    metric_ascending: bool = Field(
        description="if True then the lower the metric's score the better",
    )

    metric_threshold: Union[float, int] = 12

    metric_eps: Union[float, int] = 4

    percentile: Union[float, int] = Field(ge=0, le=100)

    apply: bool


class TrainingComponentConfig(BaseComponentConfig):
    """Config for the TrainingComponent"""


class FeatureImportanceComponentConfig(BaseComponentConfig):

    metric: Literal["MAPE", "MAE"] = Field(
        description=(
            "Metric to use when evaluating features subset. Can be MAE, MAPE"
        ),
    )

    metric_ascending: bool = Field(
        description="if True then the lower the metric's score the better",
    )

    percentile: Union[float, int] = Field(ge=0, le=100)

    n_permurations: int = Field(ge=5)

    seed: int = Field()


class PredictionComponentConfig(BaseComponentConfig):
    """Config for the PredictionComponent"""


class EvaluationComponentConfig(BaseComponentConfig):
    """Config for the EvaluationComponent"""

    # wells_to_plot: List[str] = Field(
    #     description=(
    #         "Array with well ids (e.g. ['1031', '1011'] at which to plot)"
    #     )
    # )

    percentiles: List[Union[float, int]] = Field(
        description=(
            "Array with percentiles (e.g. [25, 50, 75, 95.5]) at which to calculate the ",
            "evaluation metrics",
        )
    )

    @model_validator(mode="after")
    def handler3(self) -> "EvaluationComponentConfig":
        """Validates provided configuration data"""

        for value in self.percentiles:
            if not (value >= 0 and value <= 100):
                msg = f"Percentile value must be in [0, 100], got {value}"
                logger.error(msg)
                raise ValueError(msg)

        return self


def get_component_config(
    config: Dict[str, Any],
    class_name: str,
) -> BaseComponentConfig:
    """
    Returns component configuration given the config file content and a class name.

    Args:
        config (Dict[str, Any]):
            Dictionary with the overall config.
        class_name (str):
            Class name of the component

    Returns:
        BaseComponentConfig:
            Instance of the config
    """
    config_class_name = f"{class_name}Config"
    return globals()[config_class_name](
        **config["default"],
        **config["components"][class_name],
    )
