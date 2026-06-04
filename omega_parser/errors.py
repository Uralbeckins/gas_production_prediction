"""Custom exception classes for the omega_parser package."""


class ParsingError(Exception):
    """
    Exception raised when parsing operations fail.

    This exception is raised when the parser encounters invalid data formats,
    unsupported file structures, or other parsing-related issues.
    """

    pass


class ContentUpdateError(Exception):
    """
    Exception raised when content update operations fail.

    This exception is raised when attempting to update parsed content
    with invalid data or when content validation fails.
    """

    pass


class InvalidSectionError(Exception):
    """
    Exception raised when an invalid section is specified.

    This exception is raised when attempting to access or modify
    a section that doesn't exist in the parsed content structure.
    """

    pass


class ContextError(Exception):
    """
    Exception raised due to an inappropriate query to the ContextManager.
    """

    pass
