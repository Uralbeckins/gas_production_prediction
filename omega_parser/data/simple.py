from enum import Enum

import numpy as np
import pandas as pd


class DataLevel(Enum):
    """Data groups from RESULTS data"""

    model = "model"
    field = "field"
    region = "region"
    group = "group"
    well = "well"
    perforation = "perforation"
    perforation_group = "perforation_group"
    block = "block"
    aquifer = "aquifer"


class DatafileGroups(Enum):
    """Data groups from .DATA file"""

    vfp = "vfp"
    udq = "udq"
    edge = "edge"
    group = "group"
    well = "well"
    perforation = "perforation"

    @classmethod
    def get_file_ext(cls, group) -> str:
        if group.value in ("udq", "vfp"):
            return ".pkl"
        return ".parquet"


class DType(Enum):
    """Some common dtypes"""

    float16 = "float16"
    float32 = "float32"
    int8 = "int8"
    int16 = "int16"
    int32 = "int32"
    uint8 = "uint8"
    uint16 = "uint16"
    uint32 = "uint32"
    bool = "bool"
    string_pyarrow = "string[pyarrow]"
    category = "category"
    object = "object"


"""Dtype name to dtype mapper"""
DTYPES_MAPPER = {
    DType.float16: np.float16,
    DType.float32: np.float32,
    DType.int8: pd.Int8Dtype(),
    DType.int16: pd.Int16Dtype(),
    DType.int32: pd.Int32Dtype(),
    DType.uint8: pd.UInt8Dtype(),
    DType.uint16: pd.UInt16Dtype(),
    DType.uint32: pd.UInt32Dtype(),
    DType.bool: pd.BooleanDtype(),
    DType.string_pyarrow: "string[pyarrow]",
    DType.category: "category",
    DType.object: "object",
}
