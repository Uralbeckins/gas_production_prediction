from datetime import datetime, timedelta
from typing import *

from pydantic import BaseModel

from ..logger import logger


class Timestamp(BaseModel):
    """
    Class to store the timestamp value.

    Attributes:
        n_iter (int):
            Iteration number
        max_iter (Optional[int], optional):
            Maximum number of iterations.
            Defaults to None.
        format (str):
            Timestamp format
        timestamp (Optional[datetime]):
            Current timestamp. Defaults to None
    """

    n_iter: int = -1
    max_iter: Optional[int] = None
    format: str = "%d %b %Y %H:%M:%S"
    timestamp: Union[None, datetime] = None

    def _validate(self, timestamp: Any) -> datetime:
        """
        Validates a new timestamp value

        Args:
            timestamp (Any):
                Timestamp value

        Returns:
            Union[None, datetime]:
                Validated timestamp

        Raises:
            ValueError:
                Raised in case of invalid timestamp value
            TypeError:
                Raised in case of invalid timestamp format
        """
        if isinstance(timestamp, str):
            try:
                timestamp = datetime.strptime(timestamp, self.format)
            except Exception as e:
                msg = (
                    f"Unable to transform timestamp to datetime due to invalid format. "
                    f"The valid format is {self.format}. "
                    f"Passed timestamp: {timestamp}"
                )
                logger.error(msg)
                raise ValueError(msg)
        elif isinstance(timestamp, datetime):
            pass
        elif isinstance(timestamp, int):
            if not isinstance(self.timestamp, datetime):
                msg = f"Unable to add {timestamp} days to current timestamp since it is not yet initialized (defined)"
                logger.error(msg)
                raise ValueError(msg)
            timestamp = self.timestamp + timedelta(days=timestamp)
        else:
            msg = f"Passed timestamp has an invalid type or format "
            logger.error(msg)
            raise TypeError(msg)

        # Compare with the previous timestamp
        if isinstance(self.timestamp, datetime):
            if timestamp <= self.timestamp:
                msg = (
                    f"New timestamp must be more than the current. "
                    f"Current: '{self.timestamp}', New: '{timestamp}'"
                )
                logger.error(msg)
                raise ValueError(msg)

        return timestamp

    def update(
        self,
        value: Union[str, datetime, int],
        verbose: bool = True,
    ) -> None:
        """
        Update the current timestamp with a new value.

        Args:
            value (Union[str, datetime, int]):
                New timestamp value
            verbose (bool, optional):
                Verbosity level. Defaults to True.
        """
        new_ts = self._validate(value)
        self.n_iter += 1
        self.timestamp = new_ts
        if verbose:
            logger.info(
                f"Timestamp updated to {self.timestamp} (iteration = {self.n_iter})"
            )
