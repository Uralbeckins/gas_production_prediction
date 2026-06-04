"""Интерполятор таблиц PVDG, PVTW, ROCKTAB, SGFN, SWFN."""

from copy import deepcopy
from fractions import Fraction
from typing import Dict, Optional

import numpy as np
import pandas as pd


class Interpolator:
    """
    Считает значения величин по таблицам, которые интерполируются.
    Старается сохранить максимальную точность.
    После инициализации работает за O(n) операций на запрос для PVTW и
    за O(n*log(k)) операций на запрос для PVDG, ROCKTAB, SGFN, SWFN,
    где n - длина запрашиваемого вектора, k - длина соответствующей таблицы.
    Нельзя применять для значений NoneType!
    """

    def __init__(self, tables: Dict[str, pd.DataFrame]) -> None:
        """
        Конструктор.
        tables: ключи - названия таблиц (PVDG; PVTW; ROCKTAB; SGFN; SWFN),
        значения - таблицы (столбцы должны идти в том же порядке,
        как в data-файлах, последний столбец - регион);
        return: None
        """
        self._func_table: Dict[str, str] = {}
        self._preprocessing(tables=deepcopy(tables))
        self._interpolate()

    def __repr__(self) -> str:
        """
        Строковое представление класса.
        return: представление класса
        """
        return "\n".join(
            (
                f"Таблицы: {self._tables}",
                f"Соответствие таблицам аргументов функций: {self._args}",
                f"Соответствие функций таблицам: {self._func_table}",
            )
        )

    def compute(
        self, values: pd.Series, function: str, regions: pd.Series
    ) -> pd.Series:
        """
        Вычисление значения интерполированной функции.
        values: значение аргумента функции;
        function: название функции (возможные прописаны в self._func_table);
        regions: номер региона (соответствует значениям values);
        return: значение функции
        """
        tabs = self._tables[self._func_table[function]]
        if function == "BW":
            return regions.map(tabs["2*BW"]) / (
                1
                + (
                    regions.map(tabs["cW"]) * values
                    + regions.map(tabs["1-cW*pref"])
                )
                ** 2
            )
        if function == "μW":
            return regions.map(tabs["μW_k"]) * values + regions.map(
                tabs["μW_b"]
            )
        dataframe = pd.DataFrame(
            {"regions": np.array(regions), "values": np.array(values)}
        )
        results = np.empty(len(regions), dtype=float)
        arg = self._args[self._func_table[function]]
        for region, group in dataframe.groupby("regions"):
            data = tabs[region]
            indexes = data[arg].searchsorted(v=group["values"])
            results[group.index] = (
                data[f"{function}_k"][indexes] * group["values"]
                + data[f"{function}_b"][indexes]
            )
        return pd.Series(results, index=values.index)

    def _preprocessing(self, tables: Dict[str, pd.DataFrame]) -> None:
        """
        Предобработка таблиц.
        tables: ключи - названия таблиц (PVDG; PVTW; ROCKTAB; SGFN; SWFN),
        значения - таблицы (столбцы должны идти в том же порядке,
        как в data-файлах, последний столбец - регион);
        return: None
        """
        data_cols = {
            "PVDG": ["pG", "BG", "μG", "PVTNUM"],
            "PVTW": ["pref", "BW", "cW", "μW", "Cv", "PVTNUM"],
            "ROCKTAB": ["p", "mPORO", "mPERM", "PERMY", "PERMZ", "ROCKNUM"],
            "SGFN": ["SG", "krG", "PcOG", "SATNUM"],
            "SWFN": ["SW", "krW", "PcGW", "SATNUM"],
        }
        self._args = {name: arg for name, (arg, *_) in data_cols.items()}
        self._tables = {}
        for name, data in tables.items():
            columns = data_cols[name]
            data.columns = columns
            self._tables[name] = [
                group.drop(columns=columns[-1]).reset_index(drop=True)
                for _, group in data.groupby(columns[-1])
            ]
        for name, tabs in self._tables.items():
            for data in tabs:
                data[:] = data.applymap(self._to_fraction)
                if name == "PVDG":
                    data["1_BG"] = 1 / data["BG"]
                    data["1_(BG*μG)"] = 1 / (data["BG"] * data["μG"])

    def _interpolate(self) -> None:
        """
        Вычисление интерполяционных функций.
        return: None
        """
        for name in self._tables:
            if name != "PVTW":
                self._linear_compute(name=name)
        self._pvtw_compute()

    def _linear_compute(self, name: str) -> None:
        """
        Вычисление линейной интерполяции столбцов таблицы name.
        name: название модифицируемой таблицы;
        return: None
        """
        for region, data in enumerate(self._tables[name]):
            arg, *cols = data.columns
            size = len(data)
            data.loc[size, arg] = np.inf
            for col in cols:
                if data[col].isnull().all():
                    continue
                self._func_table[col] = name
                data[f"{col}_k"] = (data[col].shift(1) - data[col]) / (
                    data[arg].shift(1) - data[arg]
                )
                data[f"{col}_b"] = data[col] - data[f"{col}_k"] * data[arg]
                for coef in (f"{col}_k", f"{col}_b"):
                    data.loc[0, coef] = data.loc[1, coef]
                    data.loc[size, coef] = data.loc[size - 1, coef]
            self._tables[name][region] = {
                col: data[col].fillna(1).to_numpy(dtype=float)
                for col in data.columns
            }
        self._tables[name].insert(0, None)

    def _pvtw_compute(self) -> None:
        """
        Вычисление функций BW(p) и μW(p).
        return: None
        """
        self._func_table["BW"] = "PVTW"
        self._func_table["μW"] = "PVTW"
        for data in self._tables["PVTW"]:
            data["2*BW"] = 2 * data["BW"]
            data["1-cW*pref"] = 1 - data["cW"] * data["pref"]
            data["μW_k"] = data["Cv"] * data["μW"]
            data["μW_b"] = data["μW"] * (1 - data["Cv"] * data["pref"])
            data.drop(columns=["BW", "μW", "Cv"], inplace=True)
        self._tables["PVTW"] = {
            col: pd.Series(
                {
                    region: float(data.loc[0, col])
                    for region, data in enumerate(self._tables["PVTW"], 1)
                }
            )
            for col in ("2*BW", "cW", "1-cW*pref", "μW_k", "μW_b")
        }

    @staticmethod
    def _to_fraction(value: Optional[float]) -> Optional[Fraction]:
        """
        Перевод чисел в тип Fraction.
        value: число;
        return: число типа Fraction или pd.NA
        """
        if pd.isna(value):
            return pd.NA
        return Fraction(str(value))
