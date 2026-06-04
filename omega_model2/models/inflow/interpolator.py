"""Интерполятор таблиц PVDG, PVTW, ROCKTAB, SGFN, SWFN."""

from copy import deepcopy
from fractions import Fraction
from types import ModuleType
from typing import Any, Dict, Optional, Tuple, TypeAlias

import numpy as np
import numpy as cp
import pandas as pd

IntArray: TypeAlias = np.ndarray | cp.ndarray
FloatArray: TypeAlias = np.ndarray | cp.ndarray
Mapper: TypeAlias = Tuple[
    Tuple[IntArray, FloatArray] | Tuple[IntArray, FloatArray, FloatArray]
]

# Индексы таблиц
PVDG, PVTW, ROCKTAB = 0, 1, 2
SGFN, SWFN = 3, 4
# Индексы столбцов в итоговых таблицах
ARG = 0
KRP_K, KRP_B = 2, 3
MULTPORO_K, MULTPORO_B = 2, 3
MULTPERM_K, MULTPERM_B = 5, 6
INV_BG_K, INV_BG_B = 2, 3
INV_BG_MG_K, INV_BG_MG_B = 5, 6
MW_K, MW_B = 8, 9
BW = 1
# Для подсчета значения квадратного трехчлена в знаменателе BW(p)
COEF0, COEF1, COEF2 = 7, 6, 5
# Для подсчета значения квадратного трехчлена равного 1/BW(p)
COEF3, COEF4, COEF5 = 12, 11, 10


class Interpolator:
    """
    Считает значения величин по таблицам, которые интерполируются.
    Старается сохранить максимальную точность.
    После инициализации работает за O(n) операций на запрос для PVTW и
    за O(n*log(k)) операций на запрос для PVDG, ROCKTAB, SGFN, SWFN,
    где n - длина запрашиваемого вектора, k - длина соответствующей таблицы.
    Нельзя применять для значений NoneType и Inf!
    """

    def __init__(
        self,
        tables: Dict[str, pd.DataFrame],
        data: Dict[str, Any],
        device: str,
    ) -> None:
        """
        Конструктор.
        tables: ключи - названия таблиц (PVDG; PVTW; ROCKTAB; SGFN; SWFN),
        значения - таблицы (столбцы должны идти в том же порядке,
        как в data-файлах, последний столбец - регион);
        data: ключи - названия мнемоник, значения - данные;
        device: процессор для вычислений (CPU или GPU);
        return: None
        """
        self._lib = cp if device == "GPU" else np
        # Порядок столбцов в таблицах
        self._cols = (
            (
                "PVDG",
                [
                    "pG",
                    "1/BG",
                    "1/BG_k",
                    "1/BG_b",
                    "1/(BG*μG)",
                    "1/(BG*μG)_k",
                    "1/(BG*μG)_b",
                ],
            ),
            (
                "PVTW",
                [
                    "pref",
                    "BW",
                    "cW",
                    "μW",
                    "Cv",
                    "a1",  # BW(p)=BW/(a1*p^2+b1*p+c1)
                    "b1",
                    "c1",
                    "μW_k",
                    "μW_b",
                    "a2",  # 1/BW(p)=a2*p^2+b2*p+c2
                    "b2",
                    "c2",
                ],
            ),
            (
                "ROCKTAB",
                [
                    "p",
                    "mPORO",
                    "mPORO_k",
                    "mPORO_b",
                    "mPERM",
                    "mPERM_k",
                    "mPERM_b",
                ],
            ),
            (
                "SGFN",
                [
                    "SG",
                    "krG",
                    "krG_k",
                    "krG_b",
                    "PcOG",
                    "PcOG_k",
                    "PcOG_b",
                ],
            ),
            (
                "SWFN",
                [
                    "SW",
                    "krW",
                    "krW_k",
                    "krW_b",
                    "PcGW",
                    "PcGW_k",
                    "PcGW_b",
                ],
            ),
        )
        self._sg_sw: Dict[str, FloatArray] = {}
        self._preprocessing(tables=deepcopy(tables))
        self._interpolate(data=data)

    def __repr__(self) -> str:
        """
        Строковое представление класса.
        return: представление класса
        """
        device = "GPU" if self._lib is cp else "CPU"
        return "\n".join(
            (
                f"Порядок столбцов в таблицах: {self._cols}",
                f"Процессор для вычислений: {device}",
                f"Соответствие PVTNUM троек (индексы региона, PVDG, PVTW): "
                f"{self._pvt_mapper}",
                f"Соответствие SATNUM троек (индексы региона, SGFN, SWFN): "
                f"{self._sat_mapper}",
                f"Соответствие ROCKNUM пар (индексы региона, ROCKTAB): "
                f"{self._rock_mapper}",
                f"Точки в SGFN и SWFN: {self._sg_sw}",
            )
        )

    def inv_bg_mg(
        self,
        pressure: FloatArray,
        result: FloatArray,
    ) -> None:
        """
        Вычисление обратного произведения объемного коэффициента газа
        на вязкость газа.
        pressure: давление, по которому идет расчет
        (размерность n_connections*n_scenarios или n_blocks*n_scenarios);
        result: 1/(BG*μG) - запись
        (размерность n_connections*n_scenarios или n_blocks*n_scenarios);
        return: None
        """
        self._linear_for_vector(
            pressure,
            result,
            self._pvt_mapper,
            INV_BG_MG_K,
            INV_BG_MG_B,
        )

    def inv_bg(
        self,
        pressure: FloatArray,
        result: FloatArray,
    ) -> None:
        """
        Вычисление обратного объемного коэффициента газа.
        pressure: давление, по которому идет расчет
        (размерность n_wells*n_scenarios или n_connections*n_scenarios,
        или n_blocks*n_scenarios);
        result: 1/BG - запись
        (размерность n_wells*n_scenarios или n_connections*n_scenarios,
        или n_blocks*n_scenarios);
        return: None
        """
        self._linear_for_vector(
            pressure,
            result,
            self._pvt_mapper,
            INV_BG_K,
            INV_BG_B,
        )

    def inv_bw(
        self,
        pressure: FloatArray,
        result: FloatArray,
    ) -> None:
        """
        Вычисление обратного объемного коэффициента воды.
        pressure: давление, по которому идет расчет
        (размерность n_connections*n_scenarios или n_blocks*n_scenarios);
        result: 1/BW - запись
        (размерность n_connections*n_scenarios или n_blocks*n_scenarios);
        return: None
        """
        for index, _, pvtw in self._pvt_mapper:
            pressure_gr = pressure[index]
            result[index] = (
                pvtw[0, COEF5] * pressure_gr + pvtw[0, COEF4]
            ) * pressure_gr + pvtw[0, COEF3]

    def bw(
        self,
        pressure: FloatArray,
        result: FloatArray,
    ) -> None:
        """
        Вычисление объемного коэффициента воды.
        pressure: давление, по которому идет расчет
        (размерность n_wells*n_scenarios или n_connections*n_scenarios,
        или n_blocks*n_scenarios);
        result: BW - запись
        (размерность n_wells*n_scenarios или n_connections*n_scenarios,
        или n_blocks*n_scenarios);
        return: None
        """
        for index, _, pvtw in self._pvt_mapper:
            pressure_gr = pressure[index]
            result[index] = pvtw[0, BW] / (
                (pvtw[0, COEF2] * pressure_gr + pvtw[0, COEF1]) * pressure_gr
                + pvtw[0, COEF0]
            )

    def mw(
        self,
        pressure: FloatArray,
        result: FloatArray,
    ) -> None:
        """
        Вычисление вязкости воды.
        pressure: давление, по которому идет расчет
        (размерность n_connections*n_scenarios или n_blocks*n_scenarios);
        result: μW - запись
        (размерность n_connections*n_scenarios или n_blocks*n_scenarios);
        return: None
        """
        for index, _, pvtw in self._pvt_mapper:
            result[index] = pvtw[0, MW_K] * pressure[index] + pvtw[0, MW_B]

    def multporo(
        self,
        pressure: FloatArray,
        result: FloatArray,
    ) -> None:
        """
        Вычисление множителя пористости.
        pressure: давление, по которому идет расчет
        (размерность n_connections*n_scenarios или n_blocks*n_scenarios);
        result: mPORO - запись
        (размерность n_connections*n_scenarios или n_blocks*n_scenarios);
        return: None
        """
        self._linear_for_vector(
            pressure,
            result,
            self._rock_mapper,
            MULTPORO_K,
            MULTPORO_B,
        )

    def multperm(
        self,
        pressure: FloatArray,
        result: FloatArray,
    ) -> None:
        """
        Вычисление множителя проводимости (уплотнения породы).
        pressure: давление, по которому идет расчет
        (размерность n_connections*n_scenarios или n_blocks*n_scenarios);
        result: mPERM - запись
        (размерность n_connections*n_scenarios или n_blocks*n_scenarios);
        return: None
        """
        self._linear_for_vector(
            pressure,
            result,
            self._rock_mapper,
            MULTPERM_K,
            MULTPERM_B,
        )

    def get_lib(self) -> ModuleType:
        """
        Используемая библиотека.
        return: numpy или cupy
        """
        return self._lib

    def get_sg_sw(self) -> Dict[str, FloatArray]:
        """
        Точки SGFN и SWFN (krG_max, krW_max, sgcr, swcr, sg_max, sw_max).
        return: словарь точек SGFN и SWFN
        """
        return self._sg_sw

    def get_mapper(self, region_type: str) -> Mapper:
        """
        Соответствие индексов groupby по региону и таблицы.
        region_type: тип региона (PVTNUM, SATNUM, ROCKNUM);
        return: кортеж регионов из (индексы региона, таблицы)
        """
        if region_type == "PVTNUM":
            return self._pvt_mapper
        if region_type == "SATNUM":
            return self._sat_mapper
        return self._rock_mapper

    def _preprocessing(self, tables: Dict[str, pd.DataFrame]) -> None:
        """
        Предобработка таблиц.
        tables: ключи - названия таблиц (PVDG, PVTW, ROCKTAB, SGFN, SWFN),
        значения - таблицы (столбцы должны идти в том же порядке,
        как в data-файлах, последний столбец - регион);
        return: None
        """
        tab_cols = {
            "PVDG": ["pG", "BG", "μG", "PVTNUM"],
            "PVTW": ["pref", "BW", "cW", "μW", "Cv", "PVTNUM"],
            "ROCKTAB": ["p", "mPORO", "mPERM", "PERMY", "PERMZ", "ROCKNUM"],
            "SGFN": ["SG", "krG", "PcOG", "SATNUM"],
            "SWFN": ["SW", "krW", "PcGW", "SATNUM"],
        }
        self._tables = {}
        for name, tab in tables.items():
            columns = tab_cols[name]
            tab.columns = columns
            self._tables[name] = [
                group.drop(columns=columns[-1]).reset_index(drop=True)
                for _, group in tab.groupby(columns[-1], sort=False)
            ]
        ascontiguousarray = self._lib.ascontiguousarray
        for name, tabs in self._tables.items():
            if name in ("SGFN", "SWFN"):
                fld = name[1]
                self._sg_sw[f"kr{fld}_max"] = ascontiguousarray(
                    (0, *(tab[f"kr{fld}"].iloc[-1] for tab in tabs))
                )
                self._sg_sw[f"s{fld.lower()}cr"] = ascontiguousarray(
                    (
                        0,
                        *(
                            tab[f"S{fld}"][tab[f"kr{fld}"] <= 1e-6].iloc[-1]
                            for tab in tabs
                        ),
                    )
                )
                self._sg_sw[f"s{fld.lower()}_max"] = ascontiguousarray(
                    (0, *(tab[f"S{fld}"].iloc[-1] for tab in tabs))
                )
            for tab in tabs:
                for col in tab.columns:
                    tab[col] = tab[col].map(self.to_fraction)
                if name == "PVDG":
                    tab["1/BG"] = 1 / tab["BG"]
                    tab["1/(BG*μG)"] = 1 / (tab["BG"] * tab["μG"])
                    tab.drop(columns=["BG", "μG"], inplace=True)

    def _interpolate(self, data: Dict[str, Any]) -> None:
        """
        Вычисление интерполяционных функций.
        data: ключи - названия мнемоник, значения - данные;
        return: None
        """
        ascontiguousarray, cols = self._lib.ascontiguousarray, self._cols
        for name, _ in cols:
            if name != "PVTW":
                self._linear_compute(name=name)
        self._pvtw_compute()
        pvdg_cols = cols[PVDG][1]
        pvtw_cols = cols[PVTW][1]
        rock_cols = cols[ROCKTAB][1]
        sgfn_cols = cols[SGFN][1]
        swfn_cols = cols[SWFN][1]
        self._pvt_mapper = tuple(
            (
                ascontiguousarray(i),
                ascontiguousarray(pvdg[pvdg_cols].to_numpy(dtype=float)),
                ascontiguousarray(pvtw[pvtw_cols].to_numpy(dtype=float)),
            )
            for pvdg, pvtw, i in zip(
                self._tables["PVDG"],
                self._tables["PVTW"],
                data["PVTNUM_MAPPER"],
            )
        )
        self._rock_mapper = tuple(
            (
                ascontiguousarray(i),
                ascontiguousarray(rock[rock_cols].to_numpy(dtype=float)),
            )
            for rock, i in zip(
                self._tables["ROCKTAB"],
                data["ROCKNUM_MAPPER"],
            )
        )
        self._sat_mapper = tuple(
            (
                ascontiguousarray(i),
                ascontiguousarray(sgfn[sgfn_cols].to_numpy(dtype=float)),
                ascontiguousarray(swfn[swfn_cols].to_numpy(dtype=float)),
            )
            for sgfn, swfn, i in zip(
                self._tables["SGFN"],
                self._tables["SWFN"],
                data["SATNUM_MAPPER"],
            )
        )
        del self._tables

    def _linear_compute(self, name: str) -> None:
        """
        Вычисление линейной интерполяции столбцов таблицы name.
        name: название модифицируемой таблицы;
        return: None
        """
        for tab in self._tables[name]:
            arg, *cols = tab.columns
            size = len(tab)
            tab.loc[size, arg] = self._lib.inf
            denominator = tab[arg].shift(1) - tab[arg]
            for col in cols:
                if tab[col].isnull().all():
                    continue
                tab[f"{col}_k"] = (tab[col].shift(1) - tab[col]) / denominator
                tab[f"{col}_b"] = tab[col] - tab[f"{col}_k"] * tab[arg]
                for coef in (f"{col}_k", f"{col}_b"):
                    coef = tab.columns.get_loc(coef)
                    tab.iloc[0, coef] = tab.iloc[1, coef]
                    tab.iloc[size, coef] = tab.iloc[size - 1, coef]

    def _pvtw_compute(self) -> None:
        """
        Вычисление коэффициентов функций BW(p) и μW(p).
        return: None
        """
        # BW(p)=BW/(a1*p^2+b1*p+c1); 1/BW(p)=a2*p^2+b2*p+c2
        for tab in self._tables["PVTW"]:
            tab["μW_k"] = tab["Cv"] * tab["μW"]
            tab["μW_b"] = tab["μW"] * (1 - tab["Cv"] * tab["pref"])
            temp = tab["cW"] * tab["pref"]
            tab["a1"] = tab["cW"] ** 2 / 2
            tab["b1"] = tab["cW"] * (1 - temp)
            tab["c1"] = 1 - temp + temp**2 / 2
            tab["a2"] = tab["a1"] / tab["BW"]
            tab["b2"] = tab["b1"] / tab["BW"]
            tab["c2"] = tab["c1"] / tab["BW"]

    @staticmethod
    def krp(
        saturation: FloatArray | float,
        table: FloatArray,
    ) -> FloatArray | float:
        """
        Вычисление ОФП.
        saturation: табличная насыщенность
        (размерность n_connections или n_blocks или 1);
        table: таблица SGFN или SWFN для нужного региона;
        return: ОФП (размерность n_connections или n_blocks или 1);
        """
        i = table[:, ARG].searchsorted(v=saturation)
        return table[i, KRP_K] * saturation + table[i, KRP_B]

    @staticmethod
    def to_fraction(value: Optional[float]) -> Optional[Fraction]:
        """
        Перевод чисел в тип Fraction.
        value: число;
        return: число типа Fraction или None
        """
        if pd.isna(value):
            return None
        return Fraction(str(value))

    @staticmethod
    def _linear_for_vector(
        vector_input: FloatArray,
        vector_output: FloatArray,
        mapper: Mapper,
        i_k: int,
        i_b: int,
    ) -> None:
        """
        Вычисление линейной интерполяции некоторой величины.
        vector_input: величина, по которой идет расчет
        (размерность n_wells*n_scenarios или n_connections*n_scenarios,
        или n_blocks*n_scenarios);
        vector_output: вектор записи
        (размерность n_wells*n_scenarios или n_connections*n_scenarios,
        или n_blocks*n_scenarios);
        mapper: кортеж регионов из (индексы региона, PVDG, PVTW) или
        (индексы региона, ROCKTAB);
        i_k: индекс столбца коэффициента k;
        i_b: индекс столбца коэффициента b;
        return: None
        """
        for index, table, *_ in mapper:
            arg = vector_input[index]
            i = table[:, ARG].searchsorted(v=arg)
            vector_output[index] = table[i, i_k] * arg + table[i, i_b]
