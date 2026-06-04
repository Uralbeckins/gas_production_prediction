"""Event handling module for TNavigator simulation scenario management.

This module provides comprehensive event management capabilities for TNavigator
simulation scenarios, including event templates, parameters validation,
and event registry management. It supports parameterized events with type
checking and value constraints.
"""

import warnings

warnings.filterwarnings("ignore")

from datetime import datetime
from pathlib import Path
from typing import *

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator, validator

from ..logger import logger
from ..utils.common import read_yaml
from .query import DATE_FORMAT, Query

TIMESTAMP_FORMAT: str = "%d %b %Y %H:%M:%S"
TYPE_MAPPING = {
    "int": int,
    "str": str,
    "float": float,
    "bool": bool,
}


class EventParameter(BaseModel):
    """
    Event parameter configuration with type validation and constraints.

    Defines a parameter for an TNavigator simulation event with comprehensive
    validation including data type checking, value constraints, and range
    validation for numeric types.

    Attributes:
        keyword (str):
            Corresponding TNavigator keyword for this parameter.
        param_name (str):
            Name of the parameter in the parsed data.
        param_type (Type[Any]):
            Python data type for the parameter value.
        param_values (Optional[List[Any]]):
            List of valid parameter values.
        param_min (Optional[Union[int, float]]):
            Minimum value for numeric parameters.
        param_max (Optional[Union[int, float]]):
            Maximum value for numeric parameters.
    """

    keyword: str = Field(
        description="Corresponding keyword",
    )
    param_name: str = Field(
        description="Name of the parameter. It must be a column or a key in the parsed data variant for the specified keyword"
    )
    param_type: Type[Any] = Field(
        description="Data type of the value",
    )
    param_values: Optional[List[Any]] = Field(
        description="Valid values for the parameter",
        default=None,
    )
    param_min: Optional[Union[int, float]] = Field(
        description="Min value for the parameter",
        default=None,
    )
    param_max: Optional[Union[int, float]] = Field(
        description="Max value for the parameter",
        default=None,
    )

    @validator("param_type", pre=True)
    def convert_to_type(cls, v):
        if isinstance(v, str):
            if v in TYPE_MAPPING:
                return TYPE_MAPPING[v]
            else:
                msg = f"Unsupported type for param_type: {v}"
                logger.error(msg)
                raise ValueError(msg)
        if v not in [int, float, str, bool]:
            msg = f"Unsupported type for param_type: {v}"
            logger.error(msg)
            raise ValueError(msg)
        return v

    @model_validator(mode="after")
    def validate(self) -> "EventParameter":

        if self.param_type not in [int, float]:
            if self.param_min is not None:
                msg = f"Can not specify param_min if param_type is not either int or float"
                logger.error(msg)
                raise ValueError(msg)
            if self.param_max is not None:
                msg = f"Can not specify param_min if param_type is not either int or float"
                logger.error(msg)
                raise ValueError(msg)

        if self.param_values is not None:
            if not all(isinstance(v, self.param_type) for v in self.param_values):
                msg = f"Some of the param_values do not correspond to specified data type in param_type: {self.param_type}"
                logger.error(msg)
                raise TypeError(msg)
            if self.param_type in [int, float]:
                if (self.param_min is not None) and (
                    not all(v >= self.param_min for v in self.param_values)
                ):
                    msg = f"Some of the param_values are lower than param_min: {self.param_min}"
                    logger.error(msg)
                    raise ValueError(msg)
                if (self.param_max is not None) and (
                    not all(v <= self.param_max for v in self.param_values)
                ):
                    msg = f"Some of the param_values are greater than param_max: {self.param_max}"
                    logger.error(msg)
                    raise ValueError(msg)

        return self

    def validate_value(self, value: Any) -> None:
        """
        Validate a parameter value against configured constraints.

        Args:
            value (Any):
                The value to validate.

        Raises:
            TypeError:
                If value type doesn't match param_type.
            ValueError:
                If value doesn't meet constraints (range, valid values).
        """

        if not isinstance(value, self.param_type):
            msg = (
                f"Passed value '{value}' for parameter {self.param_name} has "
                f"incorrect type {type(value)} (expected: {self.param_type})"
            )
            logger.error(msg)
            raise TypeError(msg)

        if self.param_values is not None:
            if value not in self.param_values:
                msg = (
                    f"Passed value '{value}' for parameter {self.param_name} is not in  "
                    f"valid values: {self.param_values}"
                )
                logger.error(msg)
                raise ValueError(msg)

        if self.param_min is not None:
            if value < self.param_min:
                msg = (
                    f"Passed value '{value}' for parameter {self.param_name} is lower "
                    f"than min value: {self.param_min}"
                )
                logger.error(msg)
                raise ValueError(msg)

        if self.param_max is not None:
            if value > self.param_max:
                msg = (
                    f"Passed value '{value}' for parameter {self.param_name} is greater "
                    f"than max value: {self.param_max}"
                )
                logger.error(msg)
                raise ValueError(msg)


class EventTemplate(BaseModel):
    """
    Template for TNavigator simulation event data.

    Contains the parsed template data for an event, typically loaded from
    TNavigator input files. Provides methods to instantiate the template with
    specific parameter values.

    Attributes:
        template (Dict[str, Union[Dict[str, Any], pd.DataFrame]]):
            Template data mapping keywords to their respective data structures.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    template: Dict[str, Union[Dict[str, Any], pd.DataFrame]]

    @classmethod
    def from_template_file(cls, path: Path) -> "EventTemplate":
        """
        Create EventTemplate from TNavigator template file.

        Args:
            path (Path):
                Path to the TNavigator template file.

        Returns:
            EventTemplate:
                Instance loaded from the template file.

        Raises:
            ValueError:
                If no parsed keywords found in template file.
        """

        from ..parsers.main_parser import MainParser

        parser = MainParser(data_dir=path.parent, verbose=0, do_cleaning=True)
        content = parser.read(rel_file_path=path.name)

        if len(content.undefined) == 0:
            msg = f"No parsed keywords data found for template in {path}"
            logger.error(msg)
            raise ValueError(msg)

        # if len(content.undefined) > 1:
        #     msg = (
        #         f'More than one keywords data found for template in {path}'
        #     )
        #     logger.error(msg)
        #     raise ValueError(msg)

        return cls(template=content.undefined)

    def check_param_name_exists(self, param_name: str) -> None:
        """
        Verify that a parameter name exists in the template.

        Args:
            param_name (str):
                Name of parameter to check.

        Raises:
            ValueError:
                If parameter name not found in template.
        """

        for k in self.template:
            if param_name in self.template[k]:
                return

        msg = f"Parameter {param_name} not found"
        logger.error(msg)
        raise ValueError(msg)

    def get_data(
        self, params: Optional[Dict[str, Union[int, float, str, bool]]] = None
    ) -> Union[Dict[str, Any], pd.DataFrame]:
        """
        Get template data with parameter substitution.

        Args:
            params (Optional[Dict[str, Union[int, float, str, bool]]]):
                Dictionary of parameter names to values for substitution.

        Returns:
            Union[Dict[str, Any], pd.DataFrame]:
                Template data with parameters substituted.
        """

        output = self.template.copy()
        if params is not None:
            for param_name, param_value in params.items():
                for k in output:
                    if param_name in output[k]:
                        output[k][param_name] = param_value
                        break

        return output


class Event(BaseModel):
    """
    TNavigator simulation event configuration.

    Represents a complete event definition with metadata, parameters,
    date constraints, and associated template data. Events can be used
    to modify simulation behavior at specific timestamps.

    Attributes:
        name (str):
            Descriptive name of the event.
        description (str):
            Detailed description of the event purpose.
        file (str):
            Name of the template file containing event data.
        ffill (bool):
            Whether to forward-fill event data through simulation.
        parameters (Optional[Dict[str, EventParameter]]):
            Event parameters configuration.
        date_min (Optional[Union[str, datetime]]):
            Earliest valid date for event.
        date_max (Optional[Union[str, datetime]]):
            Latest valid date for event.
        template (Optional[EventTemplate]):
            Template data instance.
    """

    name: str = Field(
        description="Name of the event",
    )
    description: str = Field(
        description="Description of the event",
    )
    file: str = Field(description="Name of the raw file with the template")
    ffill: bool = Field(
        default=False,
        description=(
            "Whether to expand the event up to the end of the calculation. "
            "Can not be set to True when repeat_freq is provided. Default to False."
        ),
    )
    repeat_freq: Optional[int] = Field(
        ge=1,
        default=None,
        description=(
            "Event repetition frequency in month. Make sure to provide a valid frequency "
            "so that the corresponding timestamps would exist in the baseline context. "
            "Can not be used with ffill = True. Defaults to None - no repetition."
        ),
    )
    parameters: Optional[Dict[str, EventParameter]] = Field(
        description="Parameters for the event as EventParameters",
        default=None,
    )

    date_min: Optional[Union[str, datetime]] = Field(
        description="Minimal possible date for the event",
        default=None,
    )
    date_max: Optional[Union[str, datetime]] = Field(
        description="Maximum possible date for the event",
        default=None,
    )

    # Adds after
    # path: Optional[Path] = Field(
    #     description='Absolute path to template file',
    #     default=None,
    # )
    template: Optional[EventTemplate] = Field(
        description="Template data for the event",
        default=None,
    )

    @model_validator(mode="after")
    def validate(self) -> "Event":

        try:
            if isinstance(self.date_min, str):
                self.date_min = datetime.strptime(self.date_min, DATE_FORMAT)
        except Exception:
            msg = f"date_min '{self.date_min}' is not in correct format '{DATE_FORMAT}'"
            logger.error(msg)
            raise ValueError(msg)

        try:
            if isinstance(self.date_max, str):
                self.date_max = datetime.strptime(self.date_max, DATE_FORMAT)
        except Exception:
            msg = f"date_max '{self.date_max}' is not in correct format '{DATE_FORMAT}'"
            logger.error(msg)
            raise ValueError(msg)

        if isinstance(self.repeat_freq, int) and self.ffill:
            msg = f"Can not simultaneously use repeat_freq as int and ffill==True"
            logger.error(msg)
            raise ValueError(msg)

        return self

    def validate_date(self, date: datetime):
        """
        Validate that a date falls within the event's date constraints.

        Args:
            date (datetime):
                Date to validate.

        Raises:
            ValueError:
                If date is outside the valid range.
        """

        if (self.date_min is not None) and (date < self.date_min):
            msg = f"Date '{date}' is lower than date_min: {self.date_min}"
            logger.error(msg)
            raise ValueError(msg)

        if (self.date_max is not None) and (date > self.date_max):
            msg = f"Date '{date}' is greater than date_max: {self.date_max}"
            logger.error(msg)
            raise ValueError(msg)

    def check_param_names_exist(self):
        """
        Validate that all parameter names exist in the associated template.

        Raises:
            ValueError:
                If any parameter name is not found in template.
        """
        if self.parameters is not None:
            for param_name in self.parameters:
                self.template.check_param_name_exists(param_name=param_name)


class FieldEvents(BaseModel):
    """
    Collection of events for a specific field.

    Manages multiple events associated with a particular field, including
    loading event configurations from schema files and validating event
    templates.

    Attributes:
        field_alias (str):
            Unique identifier for the field.
        schema_dir (Path):
            Directory containing event schema and template files.
        events (Dict[str, Event]):
            Dictionary mapping event IDs to Event instances.
    """

    field_alias: str = Field(
        description="Alias of the field",
    )

    schema_dir: Path = Field(
        description="Path to folder with schema file with template files for events"
    )

    events: Dict[str, Event] = Field(
        description="Dict that maps event_id to its configuration"
    )

    @classmethod
    def from_schema_file(cls, path: Path) -> "FieldEvents":
        """
        Create FieldEvents from a schema file.

        Args:
            path (Path):
                Path to the field events schema YAML file.

        Returns:
            FieldEvents:
                Instance loaded from schema file with templates.
        """

        inst = cls(schema_dir=path.parent, **read_yaml(path=path))

        for event_id in inst.events:
            path = inst.schema_dir / inst.events[event_id].file
            inst.events[event_id].template = EventTemplate.from_template_file(path=path)
            inst.events[event_id].check_param_names_exist()

        return inst


class EventsRegistry(BaseModel):
    """
    Central registry for managing events across multiple fields.

    Provides validation and management capabilities for event queries,
    ensuring consistency and proper parameter handling across different
    field configurations.

    Attributes:
        schema (Dict[str, FieldEvents]):
            Dictionary mapping field aliases to FieldEvents.
    """

    schema: Dict[str, FieldEvents]

    def validate_query(self, field_alias: str, query: pd.DataFrame) -> None:
        """
        Validate an event query against registry constraints.

        Args:
            field_alias (str):
                Field identifier for the query.
            query (pd.DataFrame):
                Query DataFrame with event specifications.

        Raises:
            TypeError:
                If field_alias has incorrect type.
            ValueError:
                If field_alias doesn't exist or query has invalid structure.
        """

        # Validate field_alias

        if not isinstance(field_alias, str):
            msg = f"field_alias must str, got {type(field_alias)}"
            logger.error(msg)
            raise TypeError(msg)

        if field_alias not in self.schema:
            msg = f"field_alias '{field_alias}' does not exist ({list(self.schema.keys())})"
            logger.error(msg)
            raise ValueError(msg)

        # Validate query

        columns = Query.model_json_schema()["properties"]
        if set(query.columns) != set(columns):
            msg = (
                f"Query must only have columns {columns}, got {query.columns.to_list()}"
            )
            logger.error(msg)
            raise ValueError(msg)

        for _, row in query.iterrows():

            # Simple validation of data types
            _ = Query(**row.to_dict())

            # Check if event_id exists
            if row["event_id"] not in self.schema[field_alias].events:
                msg = (
                    f"event_id {row['event_id']} does not exist for "
                    f"field_alias {field_alias}"
                )
                logger.error(msg)
                raise ValueError(msg)

            # Check if param_name exists
            if row["param_name"] is not None:
                if (
                    row["param_name"]
                    not in self.schema[field_alias].events[row["event_id"]].parameters
                ):
                    msg = (
                        f"param_name {row['param_name']} does not exist for "
                        f"event_id {row['event_id']} and field_alias {field_alias}"
                    )
                    logger.error(msg)
                    raise ValueError(msg)

            # Check if param_value is valid
            if row["param_value"] is not None:
                self.schema[field_alias].events[row["event_id"]].parameters[
                    row["param_name"]
                ].validate_value(value=row["param_value"])

            # Check if the date is within specified range
            row["event_date"] = datetime.strptime(row["event_date"], DATE_FORMAT)
            self.schema[field_alias].events[row["event_id"]].validate_date(
                date=row["event_date"],
            )

    @classmethod
    def from_field_events(cls, paths: List[Path]) -> "EventsRegistry":
        """
        Create EventsRegistry from multiple field event schema files.

        Args:
            paths (List[Path]):
                List of paths to field event schema files.

        Returns:
            EventsRegistry:
                Registry instance with all field events loaded.
        """

        schema = {}
        for path in paths:
            field_events = FieldEvents.from_schema_file(path)
            schema[field_events.field_alias] = field_events

        return cls(schema=schema)
