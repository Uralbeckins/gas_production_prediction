from dataclasses import dataclass
from datetime import datetime
from typing import List

import numpy as np


@dataclass
class BlockData:

    timestamps: List[datetime]
    features: List[str]
    values: np.ndarray[np.float32]
