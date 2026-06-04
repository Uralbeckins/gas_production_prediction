"""Evaluation component for calculating metrics and generating plots"""

import warnings

warnings.filterwarnings("ignore")

import math
from datetime import datetime
from pathlib import Path
from typing import *

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
from numpy.typing import NDArray
from omega_parser.data.dataset import Dataset

from ..logger import logger
from ..settings import get_component_config
from ..utils.metrics import calculate_metrics_with_quantiles

sns.set_style("dark")
sns.set_theme(style="darkgrid", palette="deep")


class EvaluationComponent:
    """
    Component for evaluating model predictions against ground truth.

    This component calculates performance metrics and generates visualizations
    for both CBP and BSWAT predictions across different well scenarios.

    Attributes:
        _config (Dict[str, Any]):
            The raw configuration dictionary.
        config (BaseComponentConfig):
            The component-specific configuration object.
    """

    def __init__(self, config: Dict[str, Any]):

        self._config: Dict[str, Any] = config
        self.config = get_component_config(
            config=config,
            class_name=self.__class__.__name__,
        )

    @staticmethod
    def _metrics(
        Y: Annotated[NDArray, ("n_perforations", "n_timestamps")],
        Y_pred: Annotated[NDArray, ("n_perforations", "n_timestamps")],
        CMASK: Annotated[NDArray, ("n_perforations")],
        save_path: Path,
        percentiles: List[float],
        scenario: str,
    ) -> None:
        """Calculate and save metrics for predictions."""

        metrics, MAE, MAPE = calculate_metrics_with_quantiles(
            Y=Y[..., None],
            Y_pred=Y_pred[..., None],
            CMASK=CMASK[..., None],
            percentiles=percentiles,
            scenarios=[scenario],
        )
        metrics.to_csv(save_path)

        return {
            "MAE": MAE,
            "MAPE": MAPE,
        }

    @staticmethod
    def _plot_perf(
        df: pd.DataFrame,
        feature: str,
        well_id: list,
        save_path: Path,
        scenario: str,
    ) -> None:
        if well_id in df["well_id"].unique():
            df_well = df.query("well_id == @well_id")
            n_perfs = df_well["well_IJK"].nunique()

            if n_perfs <= 3:
                n_perfs = 9
            fig, axs = plt.subplots(
                nrows=n_perfs // 3 + 1,
                ncols=3,
                figsize=(15, n_perfs),
            )

            for i, perf in enumerate(df_well["well_IJK"].unique()):
                df_perf = df_well.query("well_IJK == @perf")
                j = i % 3
                sns.lineplot(
                    data=df_perf,
                    x="dt",
                    y=feature,
                    ax=axs[i // 3][j],
                    label=feature,
                )

                sns.lineplot(
                    data=df_perf,
                    x="dt",
                    y=f"{feature}_pred",
                    ax=axs[i // 3][j],
                    label=f"{feature}_pred",
                )
                axs[i // 3][j].legend(loc="best")
                axs[i // 3][j].set_title(f"{perf}")

            fig.suptitle(scenario, y=1.01)
            fig.tight_layout()
            fig.savefig(
                save_path,
                dpi=300,
                bbox_inches="tight",
            )
            plt.close(fig=fig)
        else:
            logger.warning(f"Well ({well_id}) does not exist in data")

    @staticmethod
    def _ts_plots(
        Y: Annotated[NDArray, ("n_perforations", "n_timestamps")],
        Y_pred: Annotated[NDArray, ("n_perforations", "n_timestamps")],
        timestamps: List[datetime],
        scenario: str,
        feature: str,
        save_path: Path,
        log_scale: bool = False,
    ) -> None:

        percentiles = [1, 5, 25]
        colors = ["red", "orange", "green"]

        quantiles = (
            [0.5]
            + [k / 100 for k in percentiles]
            + [1 - k / 100 for k in percentiles]
        )

        fig, axs = plt.subplots(2, figsize=(10, 3 * 2))

        for i, metric in enumerate(["MAE", "MAPE"]):

            if metric == "MAE":
                values = np.abs(Y - Y_pred)
            else:
                values = np.abs(Y - Y_pred) / np.abs(Y) * 100

            qs = dict(zip(quantiles, np.quantile(values, q=quantiles, axis=0)))

            for j, p1 in enumerate(percentiles):

                p2 = 100 - p1

                axs[i].fill_between(
                    x=timestamps,
                    y1=qs[p1 / 100],
                    y2=qs[p2 / 100],
                    label=f"{p1}% - {p2}%",
                    color=colors[j],
                    alpha=0.4,
                )

            sns.lineplot(
                x=timestamps,
                y=qs[0.5],
                ax=axs[i],
                label="50%",
                linewidth=1,
                color="black",
                linestyle="--",
            )
            axs[i].set_xlabel("Time")
            axs[i].set_ylabel(metric)
            axs[i].legend(loc="best")

            if log_scale:
                axs[i].set_yscale("log")

        fig.suptitle(f"{feature} | {scenario}", y=1.01)
        fig.tight_layout()
        fig.savefig(
            save_path,
            dpi=300,
            bbox_inches="tight",
        )
        plt.close(fig=fig)

    @staticmethod
    def _hist_plots(
        Y: Annotated[NDArray, ("n_perforations", "n_timestamps")],
        Y_pred: Annotated[NDArray, ("n_perforations", "n_timestamps")],
        feature: str,
        scenario: str,
        save_path: Path,
    ) -> None:

        fig, axs = plt.subplots(3, figsize=(10, 4 * 3))

        y_flat = Y.flatten().copy()
        y_pred_flat = Y_pred.flatten().copy()

        mae = np.abs(y_flat - y_pred_flat)
        mape = mae / np.abs(y_flat) * 100

        n = len(y_flat)
        bins = math.ceil(np.mean([1 + np.log2(n), 2 * n ** (1 / 3)]))
        sns.histplot(y_flat, bins=bins, label="TNav", ax=axs[0])
        sns.histplot(y_pred_flat, alpha=0.5, bins=bins, label="ML", ax=axs[0])
        sns.histplot(mae, bins=bins, ax=axs[1], label="MAE")
        sns.histplot(mape, bins=bins, ax=axs[2], label="MAPE")

        axs[0].legend(loc="best")
        axs[1].legend(loc="best")
        axs[2].legend(loc="best")
        axs[1].set_yscale("log")
        axs[2].set_yscale("log")
        fig.suptitle(f"{feature} | {scenario}", y=1.01)
        fig.tight_layout()
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close(fig=fig)

    @staticmethod
    def _line_plots(
        Y: Annotated[NDArray, ("n_perforations", "n_timestamps")],
        Y_pred: Annotated[NDArray, ("n_perforations", "n_timestamps")],
        timestamps: List[datetime],
        feature: str,
        scenario: str,
        save_path: Path,
        y: Optional[str] = None,
    ) -> None:

        n_groups = Y.shape[0]
        fig, axs = plt.subplots(n_groups, figsize=(10, 4 * n_groups))
        if n_groups == 1:
            axs = [axs]

        for i in range(n_groups):
            ax = axs[i]
            sns.lineplot(
                x=timestamps,
                y=Y[i],
                linewidth=3,
                label="TNav",
                ax=ax,
                color="green",
            )
            sns.lineplot(
                x=timestamps,
                y=Y_pred[i],
                linewidth=3,
                label="ML",
                ax=ax,
                color="blue",
            )

            ax.set_xlabel("Time")
            postfix = "" if n_groups == 1 else f" ({i})"
            ax.set_ylabel(feature if y is None else y + postfix)
            ax.legend(loc="best")

        fig.suptitle(f"{scenario}", y=1.01)
        fig.tight_layout()
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close(fig=fig)

    def _evaluate_scenario(
        self,
        dataset: Dataset,
        output_dir: Path,
        scenario_id: int,
        eval_timestamps: List[datetime],
        time_mask_outer: Annotated[
            NDArray, ("n_perforations", "n_timestamps")
        ],
        time_mask: Annotated[
            NDArray, ("n_perforations", "n_outer_timestamps")
        ],
        keys: List[Tuple[str, str, Optional[str], Union[int, float]]],
        perf_mask: Optional[Annotated[NDArray, ("n_perforations")]] = slice(
            None
        ),
    ):
        scenario = dataset.scenarios[scenario_id]
        logger.info(
            f"==========> Starting evaluation process  for scenario {scenario}"
        )

        output_dir.mkdir(exist_ok=True, parents=False)

        features_idx = dataset.perforation.features_idx

        perf_mask_out = None

        for true, pred, metric, threshold in keys:
            if pred not in features_idx:
                continue

            feature = true.split("_")[0]

            logger.info(f"-----> Evaluating {feature} ...")

            Y_true = dataset.perforation.features[features_idx[true][0]][
                ..., features_idx[true][1]
            ][:, time_mask_outer][perf_mask][..., scenario_id]
            Y_pred = dataset.perforation.features[features_idx[pred][0]][
                ..., features_idx[pred][1]
            ][:, time_mask_outer][perf_mask][..., scenario_id]

            if feature in ["CGPT", "CWPT"]:
                phase = "газа" if feature[1] == "G" else "воды"
                feature = f"dF{feature[1]}PT"
                title = f"Текущая добыча {phase} по м-р"
                Y_true = np.diff(Y_true.sum(0), axis=0, prepend=0)[None, ...]
                Y_pred = np.diff(Y_pred.sum(0), axis=0, prepend=0)[None, ...]
                CMASK = np.ones(1, dtype=np.bool_)
            else:
                CMASK = dataset.perforation.metadata.group_to_scenarios_mask[
                    perf_mask, scenario_id
                ]

            Y_true = Y_true[:, time_mask]
            Y_pred = Y_pred[:, time_mask]

            metrics = self._metrics(
                Y=Y_true,
                Y_pred=Y_pred,
                CMASK=CMASK,
                scenario=scenario,
                percentiles=self.config.percentiles,
                save_path=output_dir / f"{feature}_metrics.csv",
            )

            mask = None
            if metric is not None:
                mask = metrics[metric].max(axis=1)[:, 0] <= threshold
                c = int(sum(mask))
                C = len(mask)
                perc = round(c / C * 100)
                logger.info(
                    f"Metric filter left {c} perforations out of {C} ({perc} %)"
                )
                perf_mask_out = (
                    mask if perf_mask_out is None else perf_mask_out & mask
                )

            if self.config.verbose:
                logger.info("Metrics have been calculated")

            self._ts_plots(
                Y=Y_true[CMASK],
                Y_pred=Y_pred[CMASK],
                timestamps=eval_timestamps,
                scenario=scenario,
                feature=feature,
                save_path=output_dir / f"{feature}_ts_plots.png",
            )

            self._hist_plots(
                Y=Y_true[CMASK],
                Y_pred=Y_pred[CMASK],
                scenario=scenario,
                feature=feature,
                save_path=output_dir / f"{feature}_hist_plots.png",
            )

            if Y_true.shape[0] == 1:
                self._line_plots(
                    Y=Y_true[CMASK],
                    Y_pred=Y_pred[CMASK],
                    timestamps=eval_timestamps,
                    scenario=scenario,
                    feature=feature,
                    y=title,
                    save_path=output_dir / f"{feature}_line_plots.png",
                )

            if self.config.verbose:
                logger.info(f"Graphs have been created")

        logger.info(
            f"<========== Finished evaluation process for scenario {scenario}"
        )
        return perf_mask_out

    def evaluate(
        self,
        dataset: Dataset,
        output_dir: Path,
        keys: List[Tuple[str, str]] = [
            ("CBP_TNAV", "CBP", "MAPE", 5),
            ("BSWAT_TNAV", "BSWAT", "MAPE", 5),
            ("CGPR", "CGPR_INFLOW", None, None),
            ("CWPR", "CWPR_INFLOW", None, None),
        ],
    ) -> None:

        out_dir = output_dir / "eval"
        out_dir.mkdir(exist_ok=True, parents=False)

        timestamps = dataset.perforation.metadata.primary.dt

        eval_timestamps_outer = pd.date_range(
            **self.config.evaluation_timestamps_outer.model_dump()
        ).tolist()
        time_mask_outer = np.array(
            [k in eval_timestamps_outer for k in timestamps],
            dtype=np.bool_,
        )
        eval_timestamps = pd.date_range(
            **self.config.evaluation_timestamps.model_dump()
        ).tolist()
        time_mask = np.array(
            [k in eval_timestamps for k in eval_timestamps_outer],
            dtype=np.bool_,
        )

        for i, scenario in enumerate(dataset.scenarios):

            perf_mask = self._evaluate_scenario(
                dataset=dataset,
                output_dir=out_dir / scenario,
                scenario_id=i,
                eval_timestamps=eval_timestamps,
                time_mask_outer=time_mask_outer,
                time_mask=time_mask,
                keys=keys,
            )

            if perf_mask is None:
                continue

            c = int(sum(perf_mask))
            C = len(perf_mask)
            perc = round(c / C * 100)
            logger.info(
                f"Metric filter left {c} perforations out of {C} ({perc} %)"
            )

            _ = self._evaluate_scenario(
                dataset=dataset,
                output_dir=out_dir / f"{scenario}_top_{sum(perf_mask)}",
                scenario_id=i,
                eval_timestamps=eval_timestamps,
                time_mask_outer=time_mask_outer,
                time_mask=time_mask,
                keys=[(a, b, None, None) for a, b, c, d in keys],
                perf_mask=perf_mask,
            )
