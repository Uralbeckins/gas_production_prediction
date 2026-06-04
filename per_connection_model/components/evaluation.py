"""Evaluation component for calculating metrics and generating plots"""

import warnings

warnings.filterwarnings("ignore")

import math
from pathlib import Path
from typing import *
from datetime import datetime

import numpy as np
from numpy.typing import NDArray
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
from tqdm.auto import tqdm
from omega_parser.data.dataset import Dataset
from omega_parser.utils.common import read_pkl, save_pkl

from ..logger import logger
from ..utils.common import read_yaml, save_yaml
from ..utils.metrics import calculate_metrics_with_quantiles
from .base import BaseComponent

sns.set_style("dark")
sns.set_theme(style="darkgrid", palette="deep")


class EvaluationComponent(BaseComponent):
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

    @staticmethod
    def _metrics(
        Y: Annotated[
            NDArray, ("n_perforations", "n_timestamps", "n_scenarios")
        ],
        Y_pred: Annotated[
            NDArray, ("n_perforations", "n_timestamps", "n_scenarios")
        ],
        CMASK: Annotated[NDArray, ("n_perforations", "n_scenarios")],
        save_path: Path,
        percentiles: List[float],
        scenarios: List[str],
    ) -> None:
        """Calculate and save metrics for predictions."""

        metrics = calculate_metrics_with_quantiles(
            Y=Y,
            Y_pred=Y_pred,
            CMASK=CMASK,
            percentiles=percentiles,
            scenarios=scenarios,
        )
        metrics.to_csv(save_path)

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
    def _feature_importance_plot(
        fi_dict: Dict[str, float],
        feature: str,
        save_path: Path,
    ) -> None:

        fi_dict2 = {
            k: v * 100
            for k, v in sorted(
                fi_dict.items(), key=lambda x: x[1], reverse=True
            )
        }
        n = len(fi_dict)

        fig, ax = plt.subplots(1, figsize=(10, 3 * n / 5))
        sns.barplot(fi_dict2, orient="h", color="#3C50A3", ax=ax)
        ax.set_xlabel("Permutation Feature Importance, %")
        fig.suptitle(f"{feature}", y=1.01)
        fig.tight_layout()
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close(fig=fig)

    def _execute(self) -> None:
        """
        Execute the prediction component's core logic.

        Loads the trained model and generates predictions for all
        configured scenarios. Predictions are saved to CSV files
        in the component's output directory.
        """

        Y_pred = read_pkl(
            self._get_save_path("PredictionComponent") / "pred.pkl"
        )

        if self.config.verbose:
            logger.info("Prediction data has been read")

        dataset: Dataset = read_pkl(self.config.raw_data_dir)
        dataset.add_extra_data()

        if self.config.verbose:
            logger.info("Dataset has been read")

        timestamps = dataset.perforation.metadata.primary.dt
        target_idx = dataset.perforation.features_idx[self.config.target]
        CMASK = dataset.perforation.metadata.group_to_scenarios_mask
        Y = dataset.perforation.features[target_idx[0]][..., target_idx[1]]

        eval_timestamps = pd.date_range(
            **self.config.evaluation_timestamps.model_dump()
        )
        time_mask = np.array(
            [k in eval_timestamps for k in timestamps],
            dtype=np.bool_,
        )

        if self.config.verbose:
            logger.info("Data has been prepared")

        self._metrics(
            Y=Y[:, time_mask],
            Y_pred=Y_pred[:, time_mask],
            CMASK=CMASK,
            scenarios=dataset.scenarios,
            percentiles=self.config.percentiles,
            save_path=self._get_save_path() / "metrics.csv",
        )

        if self.config.verbose:
            logger.info("Metrics have been calculated")

        self._feature_importance_plot(
            fi_dict=read_yaml(
                self._get_save_path("FeatureImportanceComponent")
                / "feature_importance.yaml"
            ),
            feature=self.config.target,
            save_path=self._get_save_path() / "feature_importance.png",
        )

        if self.config.verbose:
            logger.info("Feature Importance plot has been created")

        for i, scenario in enumerate(dataset.scenarios):

            test_dir = self._get_save_path() / scenario
            test_dir.mkdir(exist_ok=True, parents=False)

            self._ts_plots(
                Y=Y[CMASK[..., i], :, i][:, time_mask],
                Y_pred=Y_pred[CMASK[..., i], :, i][:, time_mask],
                timestamps=eval_timestamps.tolist(),
                scenario=scenario,
                feature=self.config.target,
                save_path=test_dir / "ts_plots.png",
            )

            self._hist_plots(
                Y=Y[CMASK[..., i], :, i][:, time_mask],
                Y_pred=Y_pred[CMASK[..., i], :, i][:, time_mask],
                scenario=scenario,
                feature=self.config.target,
                save_path=test_dir / "hist_plots.png",
            )

            if self.config.verbose:
                logger.info(
                    f"Graphs have been created for scenario: {scenario}"
                )
