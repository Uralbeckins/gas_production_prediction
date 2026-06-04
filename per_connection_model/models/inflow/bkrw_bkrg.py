"""Масштабированная ОФП."""

from typing import Dict, Tuple

import numpy as np
import pandas as pd

from .interpolator import Interpolator


class BlockKrPhase:
    """
    Вычисляет масштабированную ОФП по двум точкам (есть KRG, KRGR, KRW, KRWR).
    Работает за O(n*log(k)) операций на запрос,
    где n - длина запрашиваемого вектора, k - длина SGFN или SWFN таблицы.
    Нельзя применять для значений NoneType!
    """

    def __init__(self, interpolator: Interpolator, data: pd.DataFrame) -> None:
        """
        Конструктор.
        interpolator: интерполятор таблиц PVDG, PVTW, ROCKTAB, SGFN, SWFN;
        data: таблица со столбцами SATNUM, SWL, SWCR, SGL, SGCR, SGU, SWU,
        KRG, KRGR, KRW, KRWR по блокам;
        return: None
        """
        self._interpolator = interpolator
        self._fluids: Dict[str, Dict[str, Tuple[float]]] = {"G": {}, "W": {}}
        for fluid, points in self._fluids.items():
            table = interpolator._tables[f"S{fluid}FN"][1:]
            points["kr_max"] = (0, *(tab[f"kr{fluid}"][-2] for tab in table))
            points["s_cr"] = (
                0,
                *(
                    tab[f"S{fluid}"][tab[f"kr{fluid}"] <= 1e-6][-1]
                    for tab in table
                ),
            )
            points["s_max"] = (0, *(tab[f"S{fluid}"][-2] for tab in table))
        self._sat_scalable_to_table(data=data)
        for fluid in self._fluids:
            self._kr_sr(fluid=fluid, data=data)

    def __repr__(self) -> str:
        """
        Строковое представление класса.
        return: представление класса
        """
        return "\n".join(
            (
                f"Интерполятор: {self._interpolator}",
                f"Компоненты флюида: {self._fluids}",
            )
        )

    def bkr_phase(self, fluid: str, data: pd.DataFrame) -> pd.Series:
        """
        Вертикальное масштабирование.
        fluid: тип флюида (G или W);
        data: таблица со столбцами SG, SW, SATNUM, SWCR, SGCR, SGU_, SWU_, KRG,
        KRGR, KRW, KRWR, SG_k, SG_b, SW_k, SW_b, SRG, SRW, krG(SRG), krW(SRW) по блокам;
        return: масштабированная ОФП
        """
        result = pd.Series(index=data.index)
        # Если KRG = 0 или KRW = 0 => BKRG = 0 или BKRW = 0 везде
        mask_0 = data[f"KR{fluid}"] == 0
        result[mask_0] = 0
        mask_1 = (data[f"SR{fluid}"] <= data[f"S{fluid}CR"]) | (
            data[f"kr{fluid}(SR{fluid})"] == 0
        )
        mask_2 = data[f"S{fluid}"] < data[f"SR{fluid}"]
        s_max = self._fluids[fluid]["s_max"]
        s_cr = self._fluids[fluid]["s_cr"]
        kr_max = self._fluids[fluid]["kr_max"]
        for region, group in data[~mask_0].groupby("SATNUM"):
            # Если sg_max = sgcr => BKRG = 0 везде (krG = 0 везде в таблице)
            # Если sw_max = swcr => BKRW = 0 везде (krW = 0 везде в таблице)
            if s_max[region] == s_cr[region]:
                result[group.index] = 0
                continue
            # Если SRG <= SGCR или krG(SRG) = krg_max или krG(SRG) = 0 => BKRG = krG(SG) * KRG / krg_max
            # Если SRW <= SWCR или krW(SRW) = krw_max или krW(SRW) = 0 => BKRW = krW(SW) * KRW / krw_max
            mask = mask_1 | (data[f"kr{fluid}(SR{fluid})"] == kr_max[region])
            result[group[mask].index] = (
                self._kr_phase(fluid=fluid, data=group[mask])
                * group.loc[mask, f"KR{fluid}"]
                / kr_max[region]
            )
            # Если SG < SRG => BKRG = krG(SG) * KRGR / krG(SRG),
            # иначе BKRG = KRGR + (KRG - KRGR) * (krG(SG) - krG(SRG)) / (krg_max - krG(SRG))
            # Если SW < SRW => BKRW = krW(SW) * KRWR / krW(SRW),
            # иначе BKRW = KRWR + (KRW - KRWR) * (krW(SW) - krW(SRW)) / (krw_max - krW(SRW))
            mask_3 = mask_2 & (~mask)
            result[group[mask_3].index] = (
                self._kr_phase(fluid=fluid, data=group[mask_3])
                * group.loc[mask_3, f"KR{fluid}R"]
                / group.loc[mask_3, f"kr{fluid}(SR{fluid})"]
            )
            mask_4 = (~mask_2) & (~mask)
            result[group[mask_4].index] = group.loc[mask_4, f"KR{fluid}R"] + (
                group.loc[mask_4, f"KR{fluid}"]
                - group.loc[mask_4, f"KR{fluid}R"]
            ) * (
                self._kr_phase(fluid=fluid, data=group[mask_4])
                - group.loc[mask_4, f"kr{fluid}(SR{fluid})"]
            ) / (
                kr_max[region] - group.loc[mask_4, f"kr{fluid}(SR{fluid})"]
            )
        return result

    def _sat_scalable_to_table(self, data: pd.DataFrame) -> None:
        """
        Предобработка для перевода масштабированной насыщенности в табличную.
        data: таблица со столбцами SATNUM, SWCR, SGCR, SGU, SWU по блокам;
        return: None
        """
        # Если sg_max = sgcr => BKRG = 0 везде (krG = 0 везде в таблице)
        # Если sw_max = swcr => BKRW = 0 везде (krW = 0 везде в таблице)
        # Если SGU = SGCR или SWU = SWCR => _sat_to_table не вызывается
        # SGU_ = max(SGU, SGCR), SWU_ = max(SWU, SWCR)
        # _sat_to_table(SG) = sgcr + (SG - SGCR) * (sg_max - sgcr) / (SGU - SGCR)
        # _sat_to_table(SW) = swcr + (SW - SWCR) * (sw_max - swcr) / (SWU - SWCR)
        for fluid in self._fluids:
            data[f"S{fluid}U_"] = np.maximum(
                data[f"S{fluid}U"], data[f"S{fluid}CR"]
            )
        for region, group in data.groupby("SATNUM"):
            sgcr = self._fluids["G"]["s_cr"][region]
            swcr = self._fluids["W"]["s_cr"][region]
            for fluid, points in self._fluids.items():
                diff_t = points["s_max"][region] - points["s_cr"][region]
                diff_scaled = group[f"S{fluid}U_"] - group[f"S{fluid}CR"]
                mask = diff_scaled != 0
                data.loc[group.index[mask], f"S{fluid}_k"] = (
                    diff_t / diff_scaled[mask]
                )
                data.loc[group.index[mask], f"S{fluid}_b"] = (
                    points["s_cr"][region]
                    - group.loc[mask, f"S{fluid}CR"]
                    * data.loc[group.index[mask], f"S{fluid}_k"]
                )
                # _sat_to_table(SRG) = 1 - swcr, _sat_to_table(SRW) = 1 - sgcr
                if diff_t != 0:
                    data.loc[group.index, f"SR{fluid}"] = (
                        group[f"S{fluid}CR"]
                        + (1 - sgcr - swcr) * diff_scaled / diff_t
                    )

    def _kr_phase(self, fluid: str, data: pd.DataFrame) -> pd.Series:
        """
        Корректировка горизонтального масштабирования.
        fluid: тип флюида (G или W);
        data: таблица со столбцами SG, SW, SATNUM, SWCR, SGCR, SGU_, SWU_,
        SG_k, SG_b, SW_k, SW_b по блокам;
        return: табличное значение krG или krW
        """
        mask_1 = data[f"S{fluid}"] <= data[f"S{fluid}CR"]
        mask_3 = data[f"S{fluid}"] >= data[f"S{fluid}U_"]
        mask_2 = (~mask_1) & (~mask_3)
        result = pd.Series(index=data.index)
        result[mask_1] = 0
        for region, group in data.groupby("SATNUM"):
            result[group[mask_2].index] = self._interpolator.compute(
                values=self._sat_to_table(fluid=fluid, data=group[mask_2]),
                function=f"kr{fluid}",
                regions=group.loc[mask_2, "SATNUM"],
            )
            result[group[mask_3].index] = self._fluids[fluid]["kr_max"][region]
        return result

    def _kr_sr(self, fluid: str, data: pd.DataFrame) -> None:
        """
        Горизонтальное масштабирование для SR.
        fluid: тип флюида (G или W);
        data: таблица со столбцами SATNUM, SWCR, SGCR, SGU_, SWU_,
        SRG, SRW по блокам;
        return: None
        """
        # _sat_to_table(SRG) = 1 - swcr, _sat_to_table(SRW) = 1 - sgcr
        mask_1 = data[f"SR{fluid}"] <= data[f"S{fluid}CR"]
        mask_3 = data[f"SR{fluid}"] >= data[f"S{fluid}U_"]
        mask_2 = (~mask_1) & (~mask_3)
        if fluid == "G":
            s_cr = self._fluids["W"]["s_cr"]
        else:
            s_cr = self._fluids["G"]["s_cr"]
        kr_max = self._fluids[fluid]["kr_max"]
        data.loc[mask_1, f"kr{fluid}(SR{fluid})"] = 0
        for region, group in data.groupby("SATNUM"):
            data.loc[group[mask_2].index, f"kr{fluid}(SR{fluid})"] = (
                self._interpolator.compute(
                    values=pd.Series([1 - s_cr[region]]),
                    function=f"kr{fluid}",
                    regions=pd.Series([region]),
                )[0]
            )
            data.loc[group[mask_3].index, f"kr{fluid}(SR{fluid})"] = kr_max[
                region
            ]

    @staticmethod
    def _sat_to_table(fluid: str, data: pd.DataFrame) -> pd.Series:
        """
        Горизонтальное масштабирование
        (перевод масштабированной насыщенности в табличную).
        fluid: тип флюида (G или W);
        data: таблица со столбцами SG, SW, SG_k, SG_b, SW_k, SW_b по блокам;
        return: табличная насыщенность
        """
        return data[f"S{fluid}_k"] * data[f"S{fluid}"] + data[f"S{fluid}_b"]
