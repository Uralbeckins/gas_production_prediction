"""Evaluation component for calculating metrics and generating plots"""

import warnings

warnings.filterwarnings("ignore")

import math
from pathlib import Path
from typing import *

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt

from ..logger import logger
from ..settings import get_component_config
from ..utils.io import save_yaml
from ..utils.metrics import calculate_metrics_with_quantiles

sns.set_style("dark")
sns.set_theme(style="darkgrid", palette="deep")


TARGETS = ["CBP", "BSWAT", "CGPR", "CWPR"]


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
        df: pd.DataFrame,
        feature: str,
        save_path: Path,
        quantiles: List[float],
    ) -> None:
        """
        Calculate and save metrics for predictions.

        Computes performance metrics for CBP & BSWAT predictions and
        CGPR & CWPR computations across specified quantiles and saves
        them to a YAML file.

        Args:
            df (pd.DataFrame):
                DataFrame containing actual and predicted (computed) values.
            feature (str):
                Feature to evaluate predictions for.
            save_path (Path):
                Path where the metrics YAML file will be saved.
            quantiles (List[float]):
                List of quantile values for computing quantile-based metrics.
        """

        if len(df) > 0:
            metrics = {}
            metrics[feature] = calculate_metrics_with_quantiles(
                y_true=df[feature],
                y_pred=df[f"{feature}_pred"],
                quantiles=quantiles,
            )
            save_yaml(path=save_path, data=metrics, verbose=False)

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
        df: pd.DataFrame,
        feature: str,
        scenario: str,
        save_path: Path,
        log_scale: bool = False,
    ) -> None:

        timestamps = df["dt"].unique().tolist()

        y_trues = (
            df[[feature, "dt", "well_IJK"]]
            .pivot_table(index="well_IJK", columns="dt", values=feature)
            .values.T
        )

        y_preds = (
            df[[f"{feature}_pred", "dt", "well_IJK"]]
            .pivot_table(
                index="well_IJK", columns="dt", values=f"{feature}_pred"
            )
            .values.T
        )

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
                values = np.abs(y_preds - y_trues)
            else:
                values = np.abs(y_preds - y_trues) / np.abs(y_trues) * 100

            qs = dict(
                zip(quantiles, np.quantile(values, q=quantiles, axis=-1))
            )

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
        df: pd.DataFrame,
        feature: str,
        scenario: str,
        save_path: Path,
    ) -> None:

        fig, axs = plt.subplots(3, figsize=(10, 4 * 3))
        df["MAE"] = (df[feature] - df[f"{feature}_pred"]).abs()
        df["MAPE"] = df["MAE"] / df[feature].abs() * 100
        n = len(df)
        bins = math.ceil(np.mean([1 + np.log2(n), 2 * n ** (1 / 3)]))
        sns.histplot(df[feature], bins=bins, label="TNav", ax=axs[0])
        sns.histplot(
            df[f"{feature}_pred"],
            alpha=0.5,
            bins=bins,
            label="ML",
            ax=axs[0],
        )
        sns.histplot(df["MAE"], bins=bins, ax=axs[1])
        sns.histplot(df["MAPE"], bins=bins, ax=axs[2])

        axs[0].legend(loc="best")
        axs[1].set_yscale("log")
        axs[2].set_yscale("log")
        fig.suptitle(scenario, y=1.01)
        fig.tight_layout()
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close(fig=fig)

    def evaluate(
        self,
        preds_dir: Path,
        output_dir: Path,
        start_timestamp: str,
    ) -> None:
        """
        Evaluate predictions and computations for a single scenario.
        """

        output_dir.mkdir(exist_ok=True, parents=False)

        perf_df = pd.read_csv(
            preds_dir / "perf_pred.csv",
            parse_dates=["dt"],
            dtype={"well_id": "object"},
        ).query("dt >= @start_timestamp")

        test_id = perf_df["test_id"].values[0]
        test_output_dir = output_dir / test_id
        test_output_dir.mkdir(exist_ok=True, parents=False)

        for target in TARGETS:

            if f"{target}_pred" in perf_df.columns:

                target_test_output_dir = test_output_dir / target
                target_test_output_dir.mkdir(exist_ok=True, parents=False)

                # Metrics
                self._metrics(
                    df=perf_df,
                    feature=target,
                    save_path=target_test_output_dir / "metrics.yaml",
                    quantiles=self.config.quantiles,
                )

                self._ts_plots(
                    df=perf_df,
                    feature=target,
                    save_path=target_test_output_dir / f"ts_plots.png",
                    scenario=test_id,
                )

                self._ts_plots(
                    df=perf_df,
                    feature=target,
                    save_path=target_test_output_dir / f"ts_plots_log.png",
                    scenario=test_id,
                    log_scale=True if target in ["CBP", "BSWAT"] else False,
                )

                self._hist_plots(
                    df=perf_df,
                    feature=target,
                    save_path=target_test_output_dir / f"hist_plots.png",
                    scenario=test_id,
                )

                for well_id in self.config.wells_to_plot:
                    self._plot_perf(
                        df=perf_df,
                        well_id=well_id,
                        save_path=target_test_output_dir
                        / f"well_{well_id}.png",
                        scenario=test_id,
                        feature=target,
                    )

        # cols = [k for k in ["CGPR", "CWPR"] if k in perf_df]

        # aggs = {k: "sum" for k in cols}
        # aggs.update({f"{k}_pred": "sum" for k in cols})
        # well_df = (
        #     perf_df.groupby(["test_id", "well_id", "dt"])
        #     .agg(aggs)
        #     .reset_index()
        # )

        # for target in ["CGPR", "CWPR"]:

        #     if f"{target}_pred" in well_df.columns:

        #         target_test_output_dir = test_output_dir / target
        #         target_test_output_dir.mkdir(exist_ok=True, parents=False)

        #         target_test_output_dir = target_test_output_dir / "well"
        #         target_test_output_dir.mkdir(exist_ok=True, parents=False)

        #         # Metrics
        #         self._metrics(
        #             df=perf_df,
        #             feature=target,
        #             save_path=target_test_output_dir / "metrics.yaml",
        #             quantiles=self.config.quantiles,
        #         )

        #         self._ts_plots(
        #             df=perf_df,
        #             feature=target,
        #             save_path=target_test_output_dir / f"ts_plots.png",
        #             scenario=test_id,
        #         )

        #         self._ts_plots(
        #             df=perf_df,
        #             feature=target,
        #             save_path=target_test_output_dir / f"ts_plots_log.png",
        #             scenario=test_id,
        #             log_scale=True,
        #         )

        #         self._hist_plots(
        #             df=perf_df,
        #             feature=target,
        #             save_path=target_test_output_dir / f"hist_plots.png",
        #             scenario=test_id,
        #         )
