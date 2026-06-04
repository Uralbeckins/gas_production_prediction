"""Parser for INCLUDE keyword."""

from pathlib import Path
from typing import *

from ...data import ParsedContent, Timestamp
from ...errors import *
from .base import BaseKeywordParser, logger


# @profile
class INCLUDEParser(BaseKeywordParser):
    """
    Parser for the INCLUDE keyword.

    The INCLUDE keyword allows inclusion of external files within TNavigator
    simulation files, enabling modular file organization and
    reusability of common configurations.
    """

    def _parse_data(self, lines: List[List[Union[str, None]]]) -> Path:
        """
        Parse INCLUDE data to extract the included file path.

        Args:
            lines (List[List[Union[str, None]]]):
                Lines containing INCLUDE path information.

        Returns:
            Path:
                Path to the included file.

        Raises:
            ParsingError:
                If the include path cannot be parsed or file doesn't exist.
        """

        try:
            return Path(lines[0][0].replace("..\\", "").replace("\\", "/"))
        except Exception as e:
            msg = f"Invalid file path specified in INCLUDE section: {lines[0]}"
            logger.error(msg)
            raise ParsingError(msg)

    def _update(
        self,
        parsed_data: Path,
        current_data: ParsedContent,
        keywords_order: List[Tuple[str, str, int]],
        section: str,
        keyword: str,
        timestamp: Timestamp,
    ) -> None:
        """
        Update current data by parsing the included file.

        Args:
            parsed_data (Path):
                Path to the included file to parse.
            current_data (ParsedContent):
                Current parsed content structure to update.
            keywords_order (List[Tuple[str, str, int]]):
                List of the keywords with the corresponding sections in
                the order of occurrence
            section (str):
                The section where this keyword was found.
            keywords (str):
                Ignored
            timestamp (Timestamp):
                Current timestamp context.

        Raises:
            ParsingError:
                If the included file cannot be parsed.
        """
        try:
            from ..main_parser import MainParser

            if self.verbose >= 1:
                logger.info(f"~~~~> Parsing INCLUDE file: {parsed_data}")
            current_data = MainParser(
                data_dir=self.data_dir,
                verbose=self.verbose,
                do_cleaning=self.do_cleaning,
            ).read(
                rel_file_path=parsed_data,
                content=current_data,
                section=section,
                timestamp=timestamp,
            )
            if self.verbose >= 1:
                logger.info(f"<~~~~ Parsed INCLUDE file: {parsed_data}")
            return timestamp
        except Exception as e:
            msg = f"The was an error while parsing INCLUDE file: {parsed_data}"
            logger.error(msg)
            raise ParsingError(msg) from e
