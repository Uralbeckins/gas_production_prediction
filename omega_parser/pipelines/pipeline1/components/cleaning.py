"""Cleaning component for processing TNavigator model data"""

from ....cleaner import Cleaner
from ....logger import get_logger
from .base import BaseComponent

logger = get_logger("omega_parser.pipeline1")


class DatafileCleaningComponent(BaseComponent):
    """
    Component for cleaning TNavigator model data.

    Attributes:
        _config (Dict[str, Any]):
            The raw configuration dictionary.
        config (BaseComponentConfig):
            The component-specific configuration object.
    """

    def _execute(self) -> None:
        """
        Execute the cleaning component's core logic.

        Cleans TNavigator model data for the history scenario and
        all configured scenarios using the omega_parser Cleaner.
        """

        Cleaner().clean(
            data_dir=self.config.data_dir,
            output_dir=self._get_save_path(),
        )
