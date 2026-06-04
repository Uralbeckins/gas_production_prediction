"""Utilities to generate inc file with mnemonics to include in summary section"""

import re
from pathlib import Path
from typing import *

from ..logger import logger
from .constant import *


def generate_summary_file(
    save_path: Path,
    model_mnemonics: Optional[Union["default", List[str]]] = "default",
    field_mnemonics: Optional[Union["default", List[str]]] = "default",
    region_mnemonics: Optional[Union["default", List[str]]] = "default",
    group_mnemonics: Optional[Union["default", List[str]]] = "default",
    well_mnemonics: Optional[Union["default", List[str]]] = "default",
    perf_mnemonics: Optional[Union["default", List[str]]] = "default",
    perf_group_mnemonics: Optional[Union["default", List[str]]] = "default",
    block_mnemonics: Optional[Union["default", List[str]]] = None,
    blocks: Optional[List[List[int]]] = None,
    dimensions: Optional[List[int]] = None,
    overwrite: bool = False,
) -> None:
    """
    Generates a summary file for specified mnemonics.

    Args:
        save_path (Path):
            Path to a summary file to create or to overwrite.
        model_mnemonics (Optional[Union["default", List[str]]], optional):
            Model mnenonics. Defaults to "default".
        field_mnemonics (Optional[Union["default", List[str]]], optional):
            Field mnenonics. Defaults to "default".
        region_mnemonics (Optional[Union["default", List[str]]], optional):
            Region mnenonics. Defaults to "default".
        group_mnemonics (Optional[Union["default", List[str]]], optional):
            Group mnenonics. Defaults to "default".
        well_mnemonics (Optional[Union["default", List[str]]], optional):
            Well mnemonics. Defaults to "default".
        perf_mnemonics (Optional[Union["default";, List[str]]], optional):
            Perforation mnemonics. Defaults to "default".
        perf_group_mnemonics (Optional[Union["default";, List[str]]], optional):
            Perforation group mnemonics. Defaults to "default".
        block_mnemonics (Optional[Union["default", List[str]]], optional):
            Block mnenonics. If specified, then blocks or dimensions must
            be also specified.
            Defaults to None.
        blocks (Optional[List[List[int]]], optional):
            Array with blocks' coordinates for which to get the mnenonics in block_mnemonics.
            Defaults to None.
        dimensions (Optional[List[int]], optional):
            List with the grid size along OX, OY, OZ. When blocks is not specified,
            it is used to generate all possible combinations of blocks coordinates.
            Defaults to None
        overwrite (bool, optional):
            Whether to overwrite existing file in save_path.
            Defaults to False.

    """

    def _generate(
        name: str,
        value: Optional[Union["default", List[str]]],
        defaults: List[str],
        blocks: Optional[List[List[int]]] = None,
        dimensions: Optional[List[int]] = None,
    ) -> str:
        if not (
            (value is None)
            or (value == "default")
            or (isinstance(value, List) and all(isinstance(v, str) for v in value))
        ):
            msg = f"{name} must be None, List[str] or 'default'"
            logger.error(msg)
            raise TypeError(msg)
        if not (
            (blocks is None)
            or (
                (
                    isinstance(blocks, list)
                    and all(
                        isinstance(coords, list)
                        and len(coords) == 3
                        and all(isinstance(v, int) and (v > 0) for v in coords)
                        for coords in blocks
                    )
                )
            )
        ):
            msg = f"blocks must be None or List[List[int]] (inner list contains three positive values)"
            logger.error(msg)
            raise TypeError(msg)
        if not (
            (dimensions is None)
            or (
                isinstance(dimensions, list)
                and len(dimensions) == 3
                and all(isinstance(v, int) and (v > 0) for v in dimensions)
            )
        ):
            msg = f"dimensions must be None or List[int] (three positive values)"
            logger.error(msg)
            raise TypeError(msg)
        if (
            (name == "block_mnemonics")
            and (value is not None)
            and (blocks is None)
            and (dimensions is None)
        ):
            msg = f"blocks or dimensions must be specified when block_mnemonics are specified"
            logger.error(msg)
            raise ValueError(msg)

        blocks_ = ""
        if blocks is not None:
            blocks_ = (
                "\n".join(
                    list(
                        map(lambda vals: " ".join(list(map(str, vals))) + " /", blocks)
                    )
                )
                + "\n"
            )
        if (blocks is None) and (dimensions is not None):
            blocks_ = [
                [x, y, z]
                for x in range(1, dimensions[0] + 1)
                for y in range(1, dimensions[1] + 1)
                for z in range(1, dimensions[2] + 1)
            ]
            blocks_ = (
                "\n".join(
                    list(
                        map(lambda vals: " ".join(list(map(str, vals))) + " /", blocks_)
                    )
                )
                + "\n"
            )

        if value is None:
            return ""
        elif value == "default":
            return f"-- {name}\n" + "".join(
                list(map(lambda x: f"{x}\n{blocks_}/\n", defaults))
            )
        else:
            return f"-- {name}\n" + "".join(
                list(map(lambda x: f"{x}\n{blocks_}/\n", value))
            )

    if not isinstance(save_path, Path):
        msg = f"save_path must be Path, got {type(save_path)}"
        logger.error(msg)
        raise TypeError(msg)
    if not save_path.suffix == ".inc":
        msg = f"save_path must be a Path to .inc file"
        logger.error(msg)
        raise TypeError(msg)
    if save_path.exists():
        if not overwrite:
            msg = f"File in save_path already exists. Change `overwrite` to True to overwrite it"
            logger.error(msg)
            raise FileExistsError(msg)
        else:
            msg = f"File in save_path already exists and will be overwritten"
            logger.warning(msg)
    res = (
        _generate(
            "default_mnemonics",
            "default",
            DEFAULT_MNEMONICS,
        )
        + _generate(
            "model_mnemonics",
            model_mnemonics,
            [],
        )
        + _generate(
            "field_mnemonics",
            field_mnemonics,
            [],
        )
        + _generate(
            "region_mnemonics",
            region_mnemonics,
            [],
        )
        + _generate(
            "group_mnemonics",
            group_mnemonics,
            GROUP_MNEMONICS,
        )
        + _generate(
            "well_mnemonics",
            well_mnemonics,
            WELL_MNEMONICS,
        )
        + _generate(
            "perf_mnemonics",
            perf_mnemonics,
            PERF_MNEMONICS,
        )
        + _generate(
            "perf_group_mnemonics",
            perf_group_mnemonics,
            [],
        )
        + _generate(
            "block_mnemonics",
            block_mnemonics,
            BLOCK_MNEMONICS,
            blocks,
            dimensions,
        )
    )

    with open(save_path, "w") as f:
        f.write(res)
