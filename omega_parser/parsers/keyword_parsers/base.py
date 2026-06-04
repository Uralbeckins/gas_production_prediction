"""Base classes and functionality for keyword-specific parsers."""

from abc import abstractmethod
from datetime import datetime
from typing import *

import pandas as pd

from ...data import ParsedContent, Timestamp
from ...errors import *
from ...logger import get_logger
from ..base import BaseParser

logger = get_logger("omega_parser.keyword_parsers")


# @profile
class BaseKeywordParser(BaseParser):
    """
    Base class for all keyword-specific parsers.

    Provides common functionality for parsing specific keywords within
    TNavigator simulation files, including section validation,
    content management, and data parsing workflows.
    """

    def _check_section(self, section: str):
        """
        Validate that a section is appropriate for this keyword parser.

        Args:
            section (str):
                The section name to validate.

        Raises:
            InvalidSectionError:
                If the section is invalid for this keyword.
        """
        if not isinstance(section, str):
            msg = f"Section must be str, got {type(section)}"
            logger.error(msg)
            raise InvalidSectionError(msg)
        if section not in self.config.valid_sections + ["undefined"]:
            msg = (
                f"Keyword {self.config.keyword} can be only in section(s) "
                f"{self.config.valid_sections}, got '{section}'"
            )
            logger.error(msg)
            raise InvalidSectionError(msg)

    def _get_current_data(
        self,
        content: ParsedContent,
        section: str,
        timestamp: Timestamp,
    ) -> Tuple[ParsedContent, Dict[str, Any]]:
        """
        Get the appropriate data container for the current parsing context.

        Args:
            content (ParsedContent):
                The main parsed content structure.
            section (str):
                The section being parsed.
            timestamp (Timestamp):
                Current timestamp context for SCHEDULE sections.

        Returns:
            Union[ParsedContent, Dict[str, Any]]:
                The appropriate data container for storing parsed results.
        """

        if self.config.keyword in ["INCLUDE", "RESTART"]:
            return content
        elif section == "SCHEDULE":
            if self.config.keyword.lower() in ["dates", "tstep"]:
                return content
            return getattr(content, "SCHEDULE_tmp")
        return getattr(content, section)

    def _parse(
        self,
        content: ParsedContent,
        keyword: str,
        section: str,
        lines: List[List[Union[str, None]]],
        timestamp: Timestamp,
    ) -> None:
        """
        Parse keyword content and update the data structure.

        Args:
            content (ParsedContent):
                The main parsed content structure to update.
            keyword (str):
                Current keyword being processed. May differ from one
                in self.config.keyword (e.g. keyword = ARR_PERMX, but
                self.config.keyword = ARR)
            section (str):
                The section where this keyword was found.
            lines (List[List[Union[str, None]]]):
                Raw splitted lines containing the keyword data.
            timestamp (Timestamp):
                Current timestamp context for SCHEDULE sections.

        Raises:
            ParsingError:
                If parsing or content update fails.
        """
        if self.verbose >= 1:
            logger.info(f"----> Parsing data for keyword '{self.config.keyword}'")

        self._check_section(section)

        try:
            parsed_data = self._parse_data(lines=lines)
        except Exception as e:
            msg = f"There was an error while parsing data for keyword {self.config.keyword} in section {section}"
            logger.error(msg)
            raise ParsingError(msg) from e

        if self.verbose >= 1:
            logger.info(f"<---- Parsed data for keyword '{self.config.keyword}'")

        try:
            current_data = self._get_current_data(
                content=content,
                section=section,
                timestamp=timestamp,
            )
            self._update(
                parsed_data=parsed_data,
                current_data=current_data,
                keywords_order=content.keywords_order,
                section=section,
                keyword=keyword,
                timestamp=timestamp,
            )
        except Exception as e:
            msg = f"There was an error while updating parsed content for keyword {self.config.keyword} in section {section}"
            logger.error(msg)
            raise ContentUpdateError(msg) from e

    def _check_line_is_ending(self, line: List[str], return_flag: bool = False) -> bool:
        if line != ["/"]:
            if return_flag:
                return False
            msg = (
                f"Expected to have '/' at the last line for keyword {self.config.keyword}, "
                f"got {line}"
            )
            logger.error(msg)
            raise ParsingError
        return True

    @abstractmethod
    def _parse_data(self, lines: List[List[Union[str, None]]]) -> Any:
        """
        Parse keyword-specific data from raw lines.

        This method must be implemented by each keyword parser to handle
        the specific data format and structure for that keyword.

        Args:
            lines (List[str]):
                Raw lines containing keyword data to parse.

        Returns:
            Any:
                Parsed data in the appropriate format for this keyword.
        """
        pass

    @abstractmethod
    def _update(
        self,
        parsed_data: Any,
        current_data: Dict[str, Any],
        keywords_order: List[Tuple[str, str, int]],
        section: str,
        keyword: str,
        timestamp: Timestamp,
    ) -> None:
        """
        Update the parsed content with newly parsed keyword data.

        This method must be implemented by each keyword parser to handle
        how the parsed data should be integrated into the overall content
        structure.

        Args:
            parsed_data (Any):
                The data parsed by _parse_data method.
            current_data (Dict[str, Any]):
                Current data container to update.
            keywords_order (List[Tuple[str, str, int]]):
                List of the keywords with the corresponding sections in
                the order of occurrence. Used only for non-schedule sections
            section (str):
                The section where this keyword was found.
            keyword (str):
                Current keyword being processed. May differ from one
                in self.config.keyword (e.g. keyword = ARR_PERMX, but
                self.config.keyword = ARR)
            timestamp (Timestamp):
                Current timestamp context.
        """
        pass

    def _update_template(
        self,
        parsed_data: Any,
        current_data: Dict[str, Any],
        keywords_order: List[Tuple[str, str, int]],
        section: str,
        keyword: str,
        timestamp: Timestamp,
    ) -> None:
        """Template for updating non-schedule data"""

        if keyword not in current_data:
            current_data[keyword] = []
        current_data[keyword].append(parsed_data)
        keywords_order.append((section, keyword, len(current_data[keyword])))

    def _update_template1(
        self,
        parsed_data: Any,
        current_data: Dict[str, Any],
        keywords_order: List[Tuple[str, str, int]],
        section: str,
        keyword: str,
        timestamp: Timestamp,
    ) -> None:
        """Template for updating well data in a dataframe form"""

        if parsed_data.index.nunique() != len(parsed_data):
            msg = f"Found duplicated rows in parsed data for keyword {self.config.keyword}"
            logger.error(msg)
            raise ParsingError(msg)

        if self.config.keyword not in current_data:
            current_data[self.config.keyword] = parsed_data
        else:
            mask = parsed_data.index.isin(current_data[self.config.keyword].index)
            common_index = parsed_data.loc[mask].index
            new_index = parsed_data.loc[~mask].index
            current_data[self.config.keyword].loc[common_index] = parsed_data.loc[
                common_index
            ]
            current_data[self.config.keyword] = pd.concat(
                [current_data[self.config.keyword], parsed_data.loc[new_index]],
                axis=0,
            )

    def _update_template2(
        self,
        parsed_data: Any,
        current_data: Dict[str, Any],
        keywords_order: List[Tuple[str, str, int]],
        section: str,
        keyword: str,
        timestamp: Timestamp,
    ) -> None:
        """Template for updating perforation data in a dataframe form"""

        if self.config.keyword not in current_data:
            current_data[self.config.keyword] = parsed_data
        else:
            wells_new = set(parsed_data.index.unique())
            wells_old = set(current_data[self.config.keyword].index.unique())
            intersection = wells_new & wells_old

            if len(intersection) > 0:
                msg = (
                    f"Found old wells in parsed data for keyword {self.config.keyword} "
                    f"for timestamp {timestamp.timestamp}: {intersection}"
                )
                logger.error(msg)
                raise ParsingError(msg)
            current_data[self.config.keyword] = pd.concat(
                [current_data[self.config.keyword], parsed_data],
                axis=0,
            )
