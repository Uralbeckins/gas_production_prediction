"""Utilities to calculate grid properties and not only that"""

import re
from typing import *

import numpy as np
import pandas as pd

from ..logger import logger
from .constant import *


def calculate_xy(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculates x and y coordinate of each vertex of each block
    given the data about the z coordinate and the guiding lines
    for each vertex.

    Args:
        df (pd.DataFrame):
            Input dataFrame with necessary data


    Returns:
        pd.DataFrame:
            Input dataframe with added data about x and y
    """

    data = df.to_dict("list")

    for i in range(1, 9):
        x_col = f"x{i}"
        y_col = f"y{i}"
        z_col = f"z{i}"

        x_mapper = MAPPER[x_col]
        y_mapper = MAPPER[y_col]

        xA = np.array(data[x_mapper["xA"]], dtype=np.float32)
        xB = np.array(data[x_mapper["xB"]], dtype=np.float32)
        yA = np.array(data[y_mapper["yA"]], dtype=np.float32)
        yB = np.array(data[y_mapper["yB"]], dtype=np.float32)
        zA_x = np.array(data[x_mapper["zA"]], dtype=np.float32)
        zB_x = np.array(data[x_mapper["zB"]], dtype=np.float32)
        zA_y = np.array(data[y_mapper["zA"]], dtype=np.float32)
        zB_y = np.array(data[y_mapper["zB"]], dtype=np.float32)
        z_val = np.array(data[z_col], dtype=np.float32)

        scale_x = (z_val - zA_x) / (zB_x - zA_x)
        scale_y = (z_val - zA_y) / (zB_y - zA_y)

        x_calc = xA + (xB - xA) * scale_x
        y_calc = yA + (yB - yA) * scale_y

        mask_xz = (xA == xB) & (zA_x == zB_x)
        mask_yz = (yA == yB) & (zA_y == zB_y)

        x_calc = np.where(mask_xz, xB, x_calc)
        y_calc = np.where(mask_yz, yB, y_calc)

        df[x_col] = x_calc
        df[y_col] = y_calc

    return df


def calculate_block_volume(df: pd.DataFrame) -> np.ndarray:
    """
    Calculates the volume of the block given the (x, y, z) coordinates
    of each vertex. The input dataframe must contain stated data
    for each block, where row represents a different block. The
    dataframe must contain the following columns:
    - x1, ..., x8
    - y1, ..., y8
    - z1, ..., z8

    Args:
        df (pd.DataFrame):
            Input dataFrame with necessary data

    Returns:
        np.ndarray:
            Array with volume data
    """

    def tetrahedron_volume(a, b, c, d):
        ab = b - a
        ac = c - a
        ad = d - a
        return np.abs((ab * np.cross(ac, ad)).sum(axis=1)) / 6.0

    vertices = []
    for j in range(1, 9):
        x = df[f"x{j}"].values
        y = df[f"y{j}"].values
        z = df[f"z{j}"].values
        vertices.append(np.array([x, y, z]).T)

    v1, v2, v3, v4, v5, v6, v7, v8 = vertices

    vol1 = tetrahedron_volume(v1, v2, v4, v8)
    vol2 = tetrahedron_volume(v1, v2, v6, v8)
    vol3 = tetrahedron_volume(v1, v3, v4, v8)
    vol4 = tetrahedron_volume(v1, v5, v6, v8)
    vol5 = tetrahedron_volume(v1, v3, v7, v8)

    return (vol1 + vol2 + vol3 + vol4 + vol5).astype(np.float32)


def calculate_block_size(df: pd.DataFrame) -> np.ndarray:
    """
    Calculates the size of the block along x, y, z given the (x, y, z) coordinates
    of each vertex. The input dataframe must contain stated data
    for each block, where row represents a different block. The
    dataframe must contain the following columns:
    - x1, ..., x8
    - y1, ..., y8
    - z1, ..., z8

    Args:
        df (pd.DataFrame):
            Input dataFrame with necessary data

    Returns:
        np.ndarray:
            Array with block size data and shape (n_blocks, 3)
    """
    res = []
    for i, (gr1, gr2) in {
        "x": ((1, 3, 5, 7), (2, 4, 6, 8)),
        "y": ((1, 2, 5, 6), (3, 4, 7, 8)),
        "z": ((5, 6, 7, 8), (1, 2, 3, 4)),
    }.items():
        res.append(
            np.abs(
                df[[f"{i}{k}" for k in gr1]].values
                - df[[f"{i}{k}" for k in gr2]].values
            ).mean(axis=1)
        )

    return np.array(res, dtype=np.float32).T


def calculate_block_centroid(df: pd.DataFrame) -> np.ndarray:
    """
    Calculates the centroid of the block given the (x, y, z) coordinates
    of each vertex. The input dataframe must contain stated data
    for each block, where row represents a different block. The
    dataframe must contain the following columns:
    - x1, ..., x8
    - y1, ..., y8
    - z1, ..., z8

    Args:
        df (pd.DataFrame):
            Input dataFrame with necessary data

    Returns:
        np.ndarray:
            Array with centroid coordinates data and shape (n_blocks, 3)
    """

    x = df[[f"x{i}" for i in range(1, 9)]].mean(axis=1).values
    y = df[[f"y{i}" for i in range(1, 9)]].mean(axis=1).values
    z = df[[f"z{i}" for i in range(1, 9)]].mean(axis=1).values

    return np.array([x, y, z], dtype=np.float32).T


def create_grid_to_map_converter(
    x1: float, y1: float, x0: float, y0: float, x2: float, y2: float
) -> Callable:
    """
    Creates a function to convert grid coordinates to map coordinates.

    Args:
        x1, y1: Coordinates of a point on the Y-axis of the grid.
        x0, y0: Coordinates of the grid's origin.
        x2, y2: Coordinates of a point on the X-axis of the grid.

    Returns:
        Callable:
            A function that takes grid coordinates (s, t) and returns map coordinates (x, y).
            The function handles both scalar and array inputs.
    """
    # Calculate the axis vectors
    vec_y = np.array([x1 - x0, y1 - y0], dtype=np.float32)
    vec_x = np.array([x2 - x0, y2 - y0], dtype=np.float32)

    # Normalize the axis vectors to unit length
    norm_vec_y = np.linalg.norm(vec_y)
    norm_vec_x = np.linalg.norm(vec_x)
    unit_vec_y = vec_y / norm_vec_y
    unit_vec_x = vec_x / norm_vec_x

    def grid_to_map(
        s: Union[float, np.ndarray], t: Union[float, np.ndarray]
    ) -> np.ndarray:
        """
        Converts grid coordinates (s, t) to map coordinates (x, y).

        Parameters:
            s, t: Grid coordinates. Can be scalars or arrays of the same shape.

        Returns:
            (x, y): Map coordinates. Same shape as inputs if arrays, else scalars.
        """
        # Compute the map coordinates using the affine transformation
        x = x0 + s * unit_vec_x[0] + t * unit_vec_y[0]
        y = y0 + s * unit_vec_x[1] + t * unit_vec_y[1]
        return np.array([x, y], dtype=np.float32).T

    return grid_to_map


class ArithmeticEvaluator:
    """
    Helper class to evaluate expressions specfied
    within ARITHMETIC keyword
    """

    @staticmethod
    def _validate_no_consecutive_backslashes(text: str) -> None:
        """Validate that no consecutive backslashes exist"""
        if bool(re.search(r"\\\\+", text)):
            msg = f"String contains consecutive backslashes: '{text}'"
            logger.error(msg)
            raise ValueError(msg)

    @staticmethod
    def _process_backslashes(s: str) -> str:
        """Handles and removes backslashes that exist"""
        stack = []
        i = 0
        n = len(s)
        while i < n:
            if s[i] != "\\":
                stack.append(s[i])
                i += 1
            else:
                left = stack[-1] if stack else None
                right = s[i + 1] if i + 1 < n else None
                if left == right and not bool(re.match(r"[0-9A-Za-z]", left)):
                    i += 2
                else:
                    i += 1
        return "".join(stack)

    @staticmethod
    def _value_handler(
        value: Union[str, float, np.ndarray],
        df: pd.DataFrame,
    ) -> Union[float, np.ndarray]:
        """
        Adjust input value's type to a proper type for calculation

        Args:
            value (Union[str, float, np.ndarray]):
                Raw value
            df (pd.DataFrame):
                Dataframe to get the values from when value is a column name

        Returns:
            Union[float, np.ndarray]:
                Adjusted value ready for calculation
        """
        if isinstance(value, np.ndarray) or isinstance(value, float):
            return value
        elif isinstance(value, str):
            if value in df.columns:
                return df[value].values
            else:
                return float(value)
        else:
            msg = f"Passed a value with a type that can not be adjusted: {value}"
            logger.error(msg)
            raise ValueError(msg)

    # def eval_simple_expression(df: pd.DataFrame, expr: List[str]):

    #     tmp_names = [chr(i) for i in range(65, 65 + 25)]
    #     i = 0

    #     for j, v in enumerate(expr):
    #         if isinstance(v, str) and (v in df.columns):
    #             locals()[v] = df[v].values
    #         elif isinstance(v, np.ndarray):
    #             locals()[tmp_names[i]] = v
    #             expr[j] = tmp_names[i]
    #             i += 1

    #     res = eval("".join(expr))
    #     if isinstance(res, np.ndarray):
    #         res = res.astype(float)
    #     return res

    def _eval_simple_expression(
        self,
        df: pd.DataFrame,
        expression: List[str],
    ) -> Union[float, np.ndarray]:
        """
        Evaluates an expression without functions, commas and brackets.

        Args:
            df (pd.DataFrame):
                Dataframe to get the values from when some expression
                value is a column name
            expression (List[str]):
                Expression splitted into a list

        Returns:
            Union[float, np.ndarray]:
                Evaluation result
        """

        if len(expression) == 1:
            return self._value_handler(expression[0], df)

        expr = expression.copy()

        priority_list = [[] for _ in range(5)]

        for pos in range(len(expr)):
            if isinstance(expr[pos], str) and (expr[pos] in PRIORITY):
                priority_list[PRIORITY[expr[pos]]].append(pos)

        bounds = [(i, i) for i in range(len(expr))]

        for group in priority_list:
            for pos in group:
                operator = expr[pos]
                right = self._value_handler(expr[pos + 1], df)
                if operator in OPERATORS[1]:
                    res = OPERATORS[1][operator](right)
                    min_pos = bounds[pos][0]
                    max_pos = bounds[pos + 1][1]
                elif pos - 1 >= 0:
                    left = self._value_handler(expr[pos - 1], df)
                    res = OPERATORS[2][operator](left, right)
                    min_pos = bounds[pos - 1][0]
                    max_pos = bounds[pos + 1][1]
                elif operator == "-":
                    res = OPERATORS[2][operator](0, right)  # 0 - ...
                    min_pos = bounds[pos][0]
                    max_pos = bounds[pos + 1][1]
                else:
                    msg = f"Operator {operator} (pos = {pos}) can not be handled in the given expression: {expr}"
                    logger.error(msg)
                    raise ValueError(msg)

                if isinstance(res, np.ndarray):
                    res = res.astype(float)

                bounds[min_pos] = (min_pos, max_pos)
                bounds[max_pos] = (min_pos, max_pos)
                expr[min_pos] = res
                expr[max_pos] = res

        return expr[0]

    def _evaluator(
        self,
        df: pd.DataFrame,
        expr: List[str],
        func_name: str = None,
    ) -> Union[float, np.ndarray]:
        """
        Evaluates an expression without brackets.

        Args:
            df (pd.DataFrame):
                Dataframe to get the values from when some expression
                value is a column name
            expression (List[str]):
                Expression splitted into a list
            func_name (Optinal[str], optional):
                Name of a function to be applied at the end.
                If None, than no function is applied. Defaults to None.

        Returns:
            Union[float, np.ndarray]:
                Evaluation result
        """

        if func_name in FUNCTIONS[3]:
            return FUNCTIONS[3][func_name](
                self._eval_simple_expression(expression=[expr[0]], df=df),
                self._eval_simple_expression(expression=[expr[2]], df=df),
                self._eval_simple_expression(expression=expr[4:], df=df),
            )
        elif func_name in FUNCTIONS[2]:
            return FUNCTIONS[2][func_name](
                self._eval_simple_expression(expression=[expr[0]], df=df),
                self._eval_simple_expression(expression=expr[2:], df=df),
            )
        elif func_name in FUNCTIONS[1]:
            return FUNCTIONS[1][func_name](
                self._eval_simple_expression(expression=expr, df=df)
            )
        elif func_name in FUNCTIONS[0]:
            return FUNCTIONS[0][func_name]()
        elif func_name in FUNCTIONS[-1]:
            msg = f"Handler for function {func_name} is not yet implemented"
            logger.error(msg)
            raise NotImplementedError(msg)
        else:
            return self._eval_simple_expression(expression=expr, df=df)

    def eval(self, df: pd.DataFrame, expression: str):
        """
        Evaluates an expression like "VAR = <expression>". The result
        of <expression> is assigned to column VAR in dataframe df.
        In case of expression like "VAR(a:b,c:d,e:f) = ..."
        the column VAR is modified only where x in [a, b], y in [c, d], z in [e, f]
        (x, y, z must be a part of Multindex in the dataframe)

        Args:
            df (pd.DataFrame):
                Dataframe to get the values from when some expression
                value is a column name
            expression (str):
                Expression as a string
        """

        # Remove whitespaces
        expr = re.sub(r"\s+", "", expression)

        # For now raise an error if THEN is in the string (TODO: handle it)
        if "THEN" in expr and "ENDIF" in expr:
            msg = "IF-THEN-ELSEIF-ELSE-ENDIF construction can not be handled yet"
            logger.error(msg)
            raise ValueError(msg)

        # Check if there are not consecutive backlashes
        self._validate_no_consecutive_backslashes(expr)

        # Handle backlashes
        expr = self._process_backslashes(expr)

        # Split apart the variable and the expression
        expr = re.split(SPLIT_PATTERN3, expr)
        var = expr[0]

        # Preprocess expression
        expr = expr[1]
        expr = [v for v in re.split(SPLIT_PATTERN, expr) if len(v) > 0]

        # Handle variable
        var = re.split(SPLIT_PATTERN2, var)
        mask = np.ones(len(df)).astype(bool)
        if len(var) > 1:
            for i, axis in {
                1: "x",
                2: "y",
                3: "z",
            }.items():
                if len(var[i]) > 0:
                    min_v, max_v = var[i].split(":")
                    if len(min_v) > 0:
                        mask &= df.index.get_level_values(axis) >= int(min_v)
                    if len(max_v) > 0:
                        mask &= df.index.get_level_values(axis) <= int(max_v)
            var = var[0]

        # Evaluation
        stack = []
        for v in expr:
            if v == "(":
                stack.append(v)
            elif v == ")":
                expr_list = []
                while True:
                    if (not isinstance(stack[-1], np.ndarray)) and (stack[-1] == "("):
                        stack.pop()
                        break
                    else:
                        expr_list.append(stack.pop())
                expr_list = expr_list[::-1]
                func_name = None
                if len(stack) > 0 and re.match(r"[A-Z]+", stack[-1]):
                    func_name = stack.pop()
                stack.append(self._evaluator(df, expr_list, func_name))
            elif v == ",":
                expr_list = []
                while True:
                    if (not isinstance(stack[-1], np.ndarray)) and (
                        stack[-1] in ["(", ","]
                    ):
                        break
                    else:
                        expr_list.append(stack.pop())
                expr_list = expr_list[::-1]
                stack.append(self._evaluator(df, expr_list))
                stack.append(",")
            else:
                stack.append(v)
        res = self._evaluator(df, stack[::-1])
        if not isinstance(res, np.ndarray):
            res = np.ndarray([res])

        # Assign the result to a column in the dataframe
        df.loc[mask, var] = res[mask]
