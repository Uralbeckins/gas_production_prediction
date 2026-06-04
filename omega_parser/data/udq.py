from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional

import pandas as pd


@dataclass
class UDQData:
    """
    Special dataclass to store UDQ data for all timestamps
    with a fast and easy access to actual expression for each
    UDQ at each timestamps
    """

    _udq_ids_dict: dict = field(default_factory=dict)
    udqs: List[Dict[str, Any]] = field(default_factory=list)
    _all_ids: set = field(default_factory=set)
    udq_ids: pd.DataFrame = None

    def update(
        self, timestamp: datetime, udqs: Optional[Dict[str, Any]] = None
    ) -> None:
        """
        Updates the current udq data with optionally new data from a new
        timestamp - otherwise the UDQ data from previous timestamp is
        prolonged to the new timestamp

        Args:
            timestamp (datetime):
                New timestamp
            udqs (Optional[Dict[str, Any]], optional):
                UDQs defined at the new timestamp. Defaults to None.
        """

        if timestamp not in self._udq_ids_dict:
            self._udq_ids_dict[timestamp] = {id: None for id in self._all_ids}

        if udqs is not None:
            ids = list(udqs.keys())
            self._all_ids.update(ids)

            prev_len = len(self.udqs)
            tables_list = list(udqs.values())
            self.udqs.extend(tables_list)
            new_indices = list(range(prev_len, prev_len + len(tables_list)))

            for table_id, index in zip(ids, new_indices):
                self._udq_ids_dict[timestamp][table_id] = index

    def final_update(self) -> None:
        """
        Transforms accumulated UDQ data to the appropriate format
        """

        if self._udq_ids_dict is not None:
            if not self._udq_ids_dict:
                self.udq_ids = pd.DataFrame(
                    index=pd.Index([], name="dt"),
                    columns=pd.Index(list(self._all_ids), name="UDQ"),
                )
            else:
                self.udq_ids = (
                    pd.DataFrame.from_dict(self._udq_ids_dict, orient="index")
                    .fillna(None)
                    .astype(pd.UInt16Dtype)
                )
            self.udq_ids.ffill(axis=0, inplace=True)
            self._udq_ids_dict = None
