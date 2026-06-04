"""Parser for RESTART keyword."""

import re
from pathlib import Path
from typing import *

from ...data import ParsedContent, Timestamp
from ...errors import *
from .base import BaseKeywordParser, logger


# @profile
class RESTARTParser(BaseKeywordParser):
    """
    Parser for the RESTART keyword.

    The RESTART keyword specifies restart file information for TNavigator
    simulations, defining the restart file path and iteration
    number for continuing previous simulation runs.
    """

    def _parse_data(self, lines: List[List[Union[str, None]]]) -> Tuple[Path, int]:
        """
        Parse RESTART data to extract restart file information.

        Args:
            lines (List[List[Union[str, None]]]):
                Lines containing RESTART file path and iteration data.

        Returns:
            Tuple[Path, int]:
                Path to the restart file and iteration number to stop at.

        Raises:
            ParsingError:
                If restart data cannot be parsed properly.
        """

        try:
            path = Path(lines[0][0].replace("..\\", "").replace("\\", "/"))
            n_iter_restart = int(lines[0][1])

            if path.suffix == "":
                if self.verbose >= 1:
                    logger.warning(
                        f"Path specified for restart keyword has no suffix (.data suffix will be added): {path}"
                    )
                path = path.with_suffix(".data")

            return path, n_iter_restart
        except Exception as e:
            msg = f"Invalid RESTART file path and n_iter specified: {lines[0]}"
            logger.error(msg)
            raise ParsingError(msg) from e

    def _update(
        self,
        parsed_data: Tuple[Path, int],
        current_data: ParsedContent,
        keywords_order: List[Tuple[str, str, int]],
        section: str,
        keyword: str,
        timestamp: Timestamp,
    ) -> None:
        """
        Update current data with parsed RESTART file content.

        Args:
            parsed_data (Tuple[Path, int]):
                Tuple containing restart file path and iteration number.
            current_data (ParsedContent):
                Current parsed content structure to update.
            keywords_order (List[Tuple[str, str, int]]):
                List of the keywords with the corresponding sections in
                the order of occurrence
            section (str):
                The section where this keyword was found.
            keyword (str):
                Ingored
            timestamp (Timestamp):
                Current timestamp context.

        Raises:
            ParsingError:
                If the restart file cannot be parsed or processed.
        """

        path, n_iter_restart = parsed_data

        try:
            from ..main_parser import MainParser

            if self.verbose >= 1:
                logger.info(f"~~~~~~~~> Parsing RESTART file: {path}")

            # create new timestamp object for RESTART
            restart_timestamp = Timestamp()
            restart_timestamp.max_iter = n_iter_restart

            restart_content = MainParser(
                data_dir=self.data_dir,
                verbose=self.verbose,
                do_cleaning=self.do_cleaning,
            ).read(
                rel_file_path=path,
                timestamp=restart_timestamp,
            )

            # Update main timestamp
            timestamp.timestamp = restart_timestamp.timestamp
            timestamp.n_iter = restart_timestamp.n_iter

            if self.verbose >= 1:
                logger.info(f"<~~~~~~~~ Parsed RESTART file: {path}")

            getattr(current_data, section)[self.config.keyword] = restart_content

        except Exception as e:
            msg = f"The was an error while parsing RESTART file: {path}"
            logger.error(msg)
            raise ParsingError(msg)
