"""Base class for all components"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import *

from ..logger import logger
from ..settings import BaseComponentConfig, get_component_config


class BaseComponent(ABC):
    """
    Abstract base class for all components in the omega model.

    Attributes:
        _config (Dict[str, Any]):
            The raw configuration dictionary.
        config (BaseComponentConfig):
            The component-specific configuration object.
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        """
        Initialize the component with configuration.

        Args:
            config (Dict[str, Any]):
                Configuration dictionary containing component settings.
        """
        self._config: Dict[str, Any] = config
        self.config = get_component_config(
            config=config,
            class_name=self.__class__.__name__,
        )

    def _get_save_path(self, component_name: Optional[str] = None) -> Path:
        """
        Get the save path for this component or another component.

        Args:
            component_name (Optional[str], optional):
                Optional name of another component.
                If None, returns this component's path.

        Returns:
            Path:
                The full path where the component should save its data.
        """

        if component_name is None:
            path = self.config.base_dir / self.config.save_dir
            as_experiment = self.config.as_experiment
        else:
            path = (
                self.config.base_dir
                / get_component_config(
                    config=self._config, class_name=component_name
                ).save_dir
            )
            as_experiment = get_component_config(
                config=self._config, class_name=component_name
            ).as_experiment

        path.mkdir(exist_ok=True, parents=False)

        if as_experiment:
            path = path / self.config.experiment_name
            path.mkdir(exist_ok=True, parents=False)

        return path

    def run(self) -> None:
        """
        Execute the component's main logic with logging.

        This method checks if the component should be skipped via configuration,
        and if not, executes the _execute method with appropriate logging.
        """
        if self.config.skip:
            logger.info(f"=========== Skipping {self.__class__.__name__}")

        else:
            logger.info(f"==========> Starting {self.__class__.__name__} ...")
            self._execute()
            logger.info(
                f"<========== Finished the execution of {self.__class__.__name__}"
            )

    @abstractmethod
    def _execute(self) -> None:
        """
        Execute the component's core logic.

        This method must be implemented by all subclasses to define
        the component's specific functionality.
        """
        pass
