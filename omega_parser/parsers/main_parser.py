"""Main parser module for TNavigator simulation files."""

import warnings

warnings.filterwarnings("ignore")

import re
from pathlib import Path
from typing import Any, List, Optional, Tuple

from ..data import ParsedContent, Timestamp
from ..errors import InvalidSectionError, ParsingError
from ..logger import get_logger
from ..utils.parser import ParsingUtils
from .base import BaseParser
from .keyword_parsers import get_keyword_parsers

logger = get_logger("omega_parser.main_parser")


# @profile
class MainParser(BaseParser):
    """
    Main parser for TNavigator simulation files (.data, .inc).

    This parser handles the overall structure of TNavigator files, identifying
    sections and keywords, then delegating specific keyword parsing to
    specialized keyword parsers.

    Attributes:
        parsers (Dict[str, BaseParser]):
            Dictionary mapping keywords to their respective parser instances.
    """

    def __init__(self, *args, **kwargs) -> None:
        """
        Initialize the main parser and all keyword parsers.

        Args:
            *args:
                Arguments passed to BaseParser.
            **kwargs:
                Keyword arguments passed to BaseParser.
        """
        super().__init__(*args, **kwargs)

        # Initialize parsing utilities
        self.utils = ParsingUtils()

        # Initialize all available parsers
        self.parsers = get_keyword_parsers(*args, **kwargs)

    def _get_case_insensitive_filename(self, path: Path) -> Optional[Path]:
        """
        Find a file with case-insensitive filename matching.

        Args:
            path (Path):
                The path to search for (case-insensitive).

        Returns:
            Optional[Path]:
                The actual path if found, None otherwise.
        """
        dir_path = path.parent
        target_filename = path.name.lower()

        # Search for files with matching name (case-insensitive)
        for file_path in dir_path.iterdir():
            if file_path.is_file() and file_path.name.lower() == target_filename:
                return file_path

        if self.verbose >= 2:
            logger.warning(f"File not found and will be skipped: {path}")
        return None

    def _read(self, path: Path) -> List[str]:
        """
        Read and decode file content to a list of lines.

        Args:
            path (Path):
                Path to the file to read.

        Returns:
            List[str]:
                List of lines from the file, or empty list if file not found.
        """
        case_insensitive_path = self._get_case_insensitive_filename(path)
        if case_insensitive_path:
            with open(case_insensitive_path, "rb") as f:
                raw_content = f.read()
            decoded_content = raw_content.decode("utf-8", errors="ignore")
            return [line.rstrip().lstrip() for line in decoded_content.splitlines()]
        else:
            return []

    def _parse_keyword_data(
        self,
        lines: List[str],
        keyword: str,
        start_id: int,
        end_id: int,
        content: ParsedContent,
        section: str,
        timestamp: Timestamp,
    ):
        """
        Parse data for a keyword and update content.

        Args:
            lines (List[str]):
                All lines being parsed.
            keyword str):
                Current keyword being processed.
            start_id (int):
                Starting line index for the keyword data.
            end_id (int):
                Ending line index for the keyword data.
            content (ParsedContent):
                ParsedContent object to update.
            section (str):
                Current section name.
            timestamp (Timestamp):
                Current timestamp.
        """

        if (keyword.startswith("ARR")) or (keyword in self.parsers):

            base_kw = keyword
            if keyword.startswith("ARR"):
                base_kw = "ARR"

            # Split and prepare the (TODO: not an optimal way to do it here)
            if self.parsers[base_kw].config.split:
                keyword_lines = []
                for i in range(start_id, end_id + 1):
                    if not self.utils.skip_line(lines[i]):
                        keyword_lines.append(self.utils.split(lines[i]))
            else:
                keyword_lines = lines[start_id : end_id + 1]

            self.parsers[base_kw]._parse(
                content=content,
                keyword=keyword,
                section=section,
                lines=keyword_lines,
                timestamp=timestamp,
            )

        else:
            if self.verbose >= 2:
                logger.warning(f"No parser for {keyword} (lines: {start_id}-{end_id})")

    def _parse(
        self,
        content: Optional[ParsedContent],
        section: Optional[str],
        lines: List[str],
        timestamp: Optional[Timestamp],
    ) -> Optional[ParsedContent]:
        """
        Parse lines of TNavigator data and update content structure.

        Args:
            content (Optional[ParsedContent]):
                Existing ParsedContent object or None to create new.
            section (Optional[str]):
                Current section name or None for default.
            lines (List[str]):
                Lines to parse.
            timestamp (Optional[Timestamp]):
                Current timestamp or None for default.

        Returns:
            Optional[ParsedContent]:
                Updated content.

        Raises:
            TypeError:
                If content is not ParsedContent or None.
            InvalidSectionError:
                If section is invalid.
        """

        # Check lines
        if len(lines) == 0:
            if self.verbose >= 2:
                logger.warning("No data to parse")
            return None

        # Check content
        if content is None:
            content = ParsedContent()
        elif not isinstance(content, ParsedContent):
            msg = f"content must be 'ParsedContent' or None, got {type(content)}"
            logger.error(msg)
            raise TypeError(msg)

        # Check section
        if section is None:
            section = "undefined"
        elif not isinstance(section, str):
            msg = f"section must be str, got {type(section)}"
            logger.error(msg)
            raise InvalidSectionError(msg)
        if section not in self.utils.SECTIONS:
            msg = f"section can be {self.sections}, " f"got '{section}'"
            logger.error(msg)
            raise InvalidSectionError(msg)

        # Check timestamp
        if timestamp is None:
            timestamp = Timestamp()

        # Init aux vars
        keyword = None
        start_id = None
        break_flag = False
        special_treatment_flag = False

        # Parsing lines sequentially
        for i in range(len(lines) + 1):

            # Trigger flag
            triggered = False

            # Default new values
            new_section = section
            new_keyword = keyword
            new_start_id = start_id
            msg = None

            # Check if the last line was passed
            if not triggered:
                if i == len(lines):
                    triggered = True
                    min_verbosity_level = 1
                    msg = "Reached end of file"
                    break_flag = True

            # Clean line
            if not triggered:
                if self.do_cleaning:
                    lines[i] = self.utils.clean(lines[i])

            # Check if it is a new section
            if not triggered:
                _new_section = self.utils._is_get_section(lines[i])
                if _new_section:
                    new_section = _new_section
                    new_keyword = None
                    triggered = True
                    min_verbosity_level = 1
                    msg = f"Detected a new section: {new_section}"
                    special_treatment_flag = False

            # Check if it is an end of section
            if not triggered:
                if self.utils._is_section_end(lines[i]):
                    if self.verbose >= 1:
                        logger.info(f"Detected an end for section '{section}'")
                    break_flag = True
                    special_treatment_flag = False

            # Check if it is a new keyword
            if not triggered:
                if (
                    keyword in self.config.keywords_with_special_treatment
                    and not special_treatment_flag
                ):
                    lines[i], _new_keyword = self.utils._is_get_keyword(
                        lines[i], remove_kw=False
                    )
                else:
                    lines[i], _new_keyword = self.utils._is_get_keyword(lines[i])

                # Temporary solution for SUMMARY(TODO)
                # For now just ignore all keywords in this section
                if section == "SUMMARY":
                    _new_keyword = None

                if _new_keyword:
                    if (
                        keyword in self.config.keywords_with_special_treatment
                        and special_treatment_flag
                    ) or (keyword not in self.config.keywords_with_special_treatment):
                        new_keyword = _new_keyword
                        new_start_id = i
                        triggered = True
                        min_verbosity_level = 2
                        msg = f"Detected a new keyword: {new_keyword}"
                        special_treatment_flag = False

            # Check if the line must be skipped
            if not triggered:
                if self.utils.skip_line(lines[i]):
                    continue

            # Special check for COPY
            if not triggered and keyword in self.config.keywords_with_special_treatment:
                if lines[i].strip() == "/":
                    special_treatment_flag = True

            # Parse the data for the previous keyword
            if triggered and isinstance(keyword, str):
                self._parse_keyword_data(
                    lines=lines,
                    end_id=i - 1,
                    keyword=keyword,
                    start_id=start_id,
                    content=content,
                    section=section,
                    timestamp=timestamp,
                )

            if isinstance(msg, str):
                if self.verbose >= min_verbosity_level:
                    logger.info(msg)

            if (
                isinstance(timestamp.max_iter, int)
                and timestamp.n_iter == timestamp.max_iter
            ):
                if self.verbose >= 1:
                    logger.info("Reached max iterations in SCHEDULE section")
                break_flag = True

            # Update keyword, section and start_id
            section = new_section
            keyword = new_keyword
            start_id = new_start_id

            if break_flag:
                break

        return content

    def read(
        self,
        rel_file_path: Path,
        content: Optional[ParsedContent] = None,
        section: Optional[str] = None,
        timestamp: Optional[Timestamp] = None,
    ) -> Tuple[Optional[ParsedContent], Optional[str]]:
        """
        Read and parse an TNavigator file.

        Args:
            rel_file_path (Path):
                Relative path to the file within data_dir.
            content (Optional[ParsedContent]):
                Existing ParsedContent to update, or None for new.
            section (Optional[str]):
                Section to parse, or None for all sections.
            timestamp (Optional[Timestamp]):
                Initial timestamp, or None for default.

        Returns:
            Tuple[Optional[ParsedContent], Optional[str]]:
                Tuple of (parsed_content, final_timestamp).

        Raises:
            FileNotFoundError:
                If the file cannot be found.
            IOError:
                If there's an error reading the file.
            ParsingError:
                If there's an error parsing the file content.
            Exception:
                For any other unexpected errors.
        """

        try:
            path = Path(self.data_dir, rel_file_path)
            self._check_file_extension(path=path)
            lines = self._read(path)
            content = self._parse(
                content=content,
                section=section,
                lines=lines,
                timestamp=timestamp,
            )
            if self.verbose >= 1:
                logger.info(f"Data from {path} has been parsed")
            return content
        except FileNotFoundError as e:
            msg = f"File {path} not found"
            logger.error(f"{msg}: {e}")
            raise FileNotFoundError(msg) from e
        except IOError as e:
            msg = f"An I/O error occurred while reading file {path}"
            logger.error(f"{msg}: {e}")
            raise IOError(msg) from e
        except ParsingError as e:
            msg = f"A error occurred while parsing file {path}"
            logger.error(f"{msg}: {e}")
            raise ParsingError(msg) from e
        except Exception as e:
            msg = f"An unexpected error occurred while reading file {path}"
            logger.error(f"{msg}: {e}")
            raise Exception(msg) from e


if __name__ == "__main__":
    data_dir = Path(__file__).parent.parent.parent / "data" / "test_data"
    parser = MainParser(
        data_dir=data_dir, verbose=0
    )  # Reduce verbosity for cleaner output

    # Parse a test file
    content = parser.read(rel_file_path="simulation.data")
