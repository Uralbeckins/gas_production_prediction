"""Query data models for TNavigator simulation event queries.

This module defines the data structures for querying TNavigator simulation
events, including parameter specifications and date validation.
"""

from datetime import datetime
from typing import *

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..logger import logger

DATE_FORMAT: str = "%Y-%M-%d"


class Query(BaseModel):
    """
    Event query specification for TNavigator simulation scenarios.

    Represents a single event query with optional parameter specifications,
    event date, and enablement status. Used to build queries for modifying
    simulation behavior at specific timestamps.

    Attributes:
        event_id (str):
            Identifier of the event to trigger.
        param_name (Optional[str]):
            Name of the parameter to modify.
        param_value (Optional[Union[str, int, float, bool]]):
            Value for the parameter.
        event_date (Union[str, datetime]):
            Date when the event should occur.
        is_enabled (bool):
            Whether the event/parameter should be active.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    event_id: str = Field(
        description="ID of the event",
    )
    param_name: Optional[str] = Field(
        description="Name of the parameter",
        default=None,
    )
    param_value: Optional[Union[str, int, float, bool]] = Field(
        description="Value of the parameter",
        default=None,
    )
    event_date: Union[str, datetime] = Field(
        description="Date of the event",
    )
    is_enabled: bool = Field(
        description="Whether to consider a specific param of the event or the event itself",
        default=True,
    )

    @model_validator(mode="after")
    def validate(self) -> "Query":

        # Check date
        try:
            if isinstance(self.event_date, str):
                self.event_date = datetime.strptime(self.event_date, DATE_FORMAT)
        except Exception:
            msg = f"event_date '{self.event_date}' is not in correct format '{DATE_FORMAT}'"
            logger.error(msg)
            raise ValueError(msg)

        # Check event_id

        return self
