import warnings

warnings.filterwarnings("ignore")

import argparse
from pathlib import Path

from .logger import logger
from .manager import MultiModelManager
from .settings import PipelineConfig
from .utils.io import read_yaml


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("-cf", "--config-file", type=str, default="")

    args = parser.parse_args()

    if args.config_file == "":
        msg = "value for --config-file was not specified"
        logger.error(msg)
        raise ValueError(msg)

    cfg = PipelineConfig(
        **read_yaml(path=Path(args.config_file), verbose=True)[
            "pipeline_config"
        ]
    )

    mng = MultiModelManager.from_config_file(path=Path(args.config_file))

    mng.prepare_data()
    mng.forecast()
    # mng.context.save_pred(save_dir=cfg.save_dir / "pred")

    keys = []
    if mng.config.enable_inflow_model:
        keys.extend(
            [
                ("CGPT", "CGPT_INFLOW", None, None),
                ("CWPT", "CWPT_INFLOW", None, None),
                ("CWPR", "CWPR_INFLOW", None, None),
                ("CGPR", "CGPR_INFLOW", None, None),
            ]
        )
    if mng.config.enable_reservoir_model:
        keys.extend(
            [
                (
                    "CBP_TNAV",
                    "CBP",
                    mng.config.cbp_metrics_filter.metric,
                    mng.config.cbp_metrics_filter.threshold,
                ),
                (
                    "BSWAT_TNAV",
                    "BSWAT",
                    mng.config.bswat_metrics_filter.metric,
                    mng.config.bswat_metrics_filter.threshold,
                ),
            ]
        )

    mng.eval.evaluate(dataset=mng.dataset, output_dir=cfg.save_dir, keys=keys)


if __name__ == "__main__":
    main()
