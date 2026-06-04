"""Масштабированная ОФП."""

from .interpolator import Any, Dict, FloatArray, Interpolator, np

# Индексы таблиц (P - фаза)
SPU, SPCR = 0, 1
KRP, KRPR = 2, 3
SP_K, SP_B = 4, 5
SRP = 6
# Для газа если krG(SRG)==krg_max или krG(SRG)==0 =>
# KRP_K1=KRP_K2=KRG/krg_max; KRP_B1=KRP_B2=0
# иначе KRP_K1=KRGR/krG(SRG); KRP_B1=0;
# KRP_K2=(KRG-KRGR)/(krg_max-krG(SRG)); KRP_B2=KRGR-KRP_K2*krG(SRG)
# Для воды аналогично
KRP_K1, KRP_B1 = 7, 8
KRP_K2, KRP_B2 = 9, 10
# Индексы флюидов
GAS, WAT = 0, 1


class BlockKrPhase:
    """
    Вычисляет масштабированную ОФП по двум точкам (есть KRG, KRGR, KRW, KRWR).
    Работает за O(n*log(k)) операций на запрос,
    где n - длина запрашиваемого вектора, k - длина SGFN или SWFN таблицы.
    Нельзя применять для значений NoneType и Inf!
    Применяется для всех блоков пласта или для всех блоков с перфорациями!
    """

    def __init__(
        self,
        interpolator: Interpolator,
        data: Dict[str, Any],
    ) -> None:
        """
        Конструктор.
        interpolator: интерполятор таблиц PVDG, PVTW, ROCKTAB, SGFN, SWFN;
        data: ключи - названия мнемоник, значения - данные;
        return: None
        """
        self._interpolator = interpolator
        self._lib = interpolator.get_lib()
        # Порядок столбцов в основных таблицах
        self._cols = (
            [
                "SGU",
                "SGCR",
                "KRG",
                "KRGR",
                "SG_k",
                "SG_b",
                "SRG",
                "krG_k1",
                "krG_b1",
                "krG_k2",
                "krG_b2",
            ],
            [
                "SWU",
                "SWCR",
                "KRW",
                "KRWR",
                "SW_k",
                "SW_b",
                "SRW",
                "krW_k1",
                "krW_b1",
                "krW_k2",
                "krW_b2",
            ],
        )
        self._data(data=data)
        self._mapper()
        self._prepare_to_table()
        self._krp_coefficients()

    def __repr__(self) -> str:
        """
        Строковое представление класса.
        return: представление класса
        """
        device = "CPU" if self._lib is np else "GPU"
        return "\n".join(
            (
                f"Порядок столбцов в основных таблицах: {self._cols}",
                f"Процессор для вычислений: {device}",
                f"Основные таблицы: {self._table}",
                f"Соответствие SATNUM пятерок (индексы региона, SGFN, krG_max,"
                f" sg_max, sgcr): {self._sat_mapper[GAS]}",
                f"Соответствие SATNUM пятерок (индексы региона, SWFN, krW_max,"
                f" sw_max, swcr): {self._sat_mapper[WAT]}",
            )
        )

    def bkr_phase_1(
        self,
        saturation: FloatArray,
        result: FloatArray,
        fluid: int,
    ) -> None:
        """
        Вертикальное масштабирование.
        saturation: насыщенность, по которой идет расчет
        (размерность n_connections или n_blocks);
        result: ОФП - запись (размерность n_connections или n_blocks);
        fluid: индекс флюида (0 - газ, 1 - вода);
        return: None
        """
        table = self._table[fluid]
        mask_2 = saturation >= table[:, SPU]
        mask_1 = (saturation > table[:, SPCR]) & (~mask_2)
        sat_table = table[:, SP_K] * saturation + table[:, SP_B]
        for index, tab, krp_max, *_ in self._sat_mapper[fluid]:
            i_1 = index[mask_1[index]]
            result[i_1] = self._interpolator.krp(
                saturation=sat_table[i_1],
                table=tab,
            )
            result[index[mask_2[index]]] = krp_max
        # Для газа (для воды аналогично)
        # krG(SRG)==krg_max или krG(SRG)==0 =>
        # => BKRG=krG(SG)*KRG/krg_max;
        # SG<SRG => BKRG=krG(SG)*KRGR/krG(SRG),
        # иначе BKRG=KRGR+(KRG-KRGR)*(krG(SG)-krG(SRG))/(krg_max-krG(SRG))
        result[:] = self._lib.where(
            saturation < table[:, SRP],
            result * table[:, KRP_K1] + table[:, KRP_B1],
            result * table[:, KRP_K2] + table[:, KRP_B2],
        )

    def bkr_phase(
        self,
        saturation: FloatArray,
        result: FloatArray,
        fluid: int,
    ) -> None:
        """
        Вертикальное масштабирование.
        saturation: насыщенность, по которой идет расчет
        (размерность n_connections*n_scenarios или n_blocks*n_scenarios);
        result: ОФП - запись
        (размерность n_connections*n_scenarios или n_blocks*n_scenarios);
        fluid: индекс флюида (0 - газ, 1 - вода);
        return: None
        """
        table = self._table[fluid]
        mask_2 = saturation >= table[:, SPU, None]
        mask_1 = (saturation > table[:, SPCR, None]) & (~mask_2)
        sat_table = table[:, SP_K, None] * saturation + table[:, SP_B, None]
        for variant in range(saturation.shape[1]):
            for index, tab, krp_max, *_ in self._sat_mapper[fluid]:
                i_1 = index[mask_1[index, variant]]
                result[i_1, variant] = self._interpolator.krp(
                    saturation=sat_table[i_1, variant],
                    table=tab,
                )
                result[index[mask_2[index, variant]]] = krp_max
        # Для газа (для воды аналогично)
        # krG(SRG)==krg_max или krG(SRG)==0 =>
        # => BKRG=krG(SG)*KRG/krg_max;
        # SG<SRG => BKRG=krG(SG)*KRGR/krG(SRG),
        # иначе BKRG=KRGR+(KRG-KRGR)*(krG(SG)-krG(SRG))/(krg_max-krG(SRG))
        result[:] = self._lib.where(
            saturation < table[:, SRP, None],
            result * table[:, KRP_K1, None] + table[:, KRP_B1, None],
            result * table[:, KRP_K2, None] + table[:, KRP_B2, None],
        )

    def _data(self, data: Dict[str, Any]) -> None:
        """
        Сохранение постоянных данных в основные таблицы.
        data: ключи - названия мнемоник, значения - данные;
        return: None
        """
        cols = (
            ("SGU", "SGCR", "KRG", "KRGR"),
            ("SWU", "SWCR", "KRW", "KRWR"),
        )
        lib = self._lib
        self._table = tuple(
            lib.ascontiguousarray(
                lib.column_stack(
                    [lib.asarray(data[col]) for col in cols[fluid]]
                    + [
                        lib.zeros(
                            shape=(
                                len(data["SGU"]),
                                len(self._cols[fluid]) - len(cols[fluid]),
                            )
                        )
                    ]
                )
            )
            for fluid in (GAS, WAT)
        )

    def _mapper(self) -> None:
        """
        Сохранение соответствий SATNUM пятерок (индексы региона, SGFN, krG_max,
        sg_max, sgcr) и (индексы региона, SWFN, krW_max, sw_max, swcr).
        return: None
        """
        points = self._interpolator.get_sg_sw()
        groups = self._interpolator.get_mapper(region_type="SATNUM")

        def filtered(fluid, fluid_str):
            # Для газа (для воды аналогично)
            # KRG==0 или sg_max==sgcr => BKRG=0
            mask = self._table[fluid][:, KRP] != 0
            sp_max = points[f"s{fluid_str.lower()}_max"]
            spcr = points[f"s{fluid_str.lower()}cr"]
            krp_max = points[f"kr{fluid_str}_max"]
            for region, (index, *_) in enumerate(groups, 1):
                if sp_max[region] == spcr[region]:
                    mask[index] = False
            return tuple(
                (
                    index[mask[index]],
                    sgfn if fluid == GAS else swfn,
                    krp_max[region],
                    sp_max[region],
                    spcr[region],
                )
                for region, (index, sgfn, swfn) in enumerate(groups, 1)
            )

        self._sat_mapper = (filtered(GAS, "G"), filtered(WAT, "W"))

    def _prepare_to_table(self) -> None:
        """
        Предобработка для перевода масштабированной насыщенности в табличную.
        return: None
        """
        # Для газа (для воды аналогично)
        # SG~(SG)=sgcr+(SG-SGCR)*(sg_max-sgcr)/(SGU-SGCR);
        # SGU=max(SGU,SGCR); SG~(SRG)=1-swcr; SW~(SRW)=1-sgcr
        for fluid in (GAS, WAT):
            table = self._table[fluid]
            table[:, SPU] = self._lib.maximum(table[:, SPU], table[:, SPCR])
            diff_sc = table[:, SPU] - table[:, SPCR]
            mask = diff_sc != 0
            for (i, _, _, sp_max, spcr), (_, _, _, _, spcr2) in zip(
                self._sat_mapper[fluid], self._sat_mapper[1 - fluid]
            ):
                diff_tab = sp_max - spcr
                i_m = i[mask[i]]
                table[i_m, SP_K] = diff_tab / diff_sc[i_m]
                table[i_m, SP_B] = spcr - table[i_m, SPCR] * table[i_m, SP_K]
                table[i, SRP] = (
                    table[i, SPCR] + (1 - spcr - spcr2) * diff_sc[i] / diff_tab
                )

    def _krp_coefficients(self) -> None:
        """
        Вывод коэффициентов для krG(SG) и krW(SW).
        return: None
        """
        # Для газа если krG(SRG)==krg_max или krG(SRG)==0 =>
        # KRP_K1=KRP_K2=KRG/krg_max; KRP_B1=KRP_B2=0
        # иначе KRP_K1=KRGR/krG(SRG); KRP_B1=0;
        # KRP_K2=(KRG-KRGR)/(krg_max-krG(SRG)); KRP_B2=KRGR-KRP_K2*krG(SRG)
        # Для воды аналогично
        for fluid in (GAS, WAT):
            table = self._table[fluid]
            srp = table[:, SRP]
            mask = (srp >= table[:, SPU]) | (srp <= table[:, SPCR])
            for (index, tab, krp_max, *_), (_, _, _, _, spcr) in zip(
                self._sat_mapper[fluid], self._sat_mapper[1 - fluid]
            ):
                # SG~(SRG)=1-swcr; SW~(SRW)=1-sgcr
                krp_srp = self._interpolator.krp(
                    saturation=1 - spcr,
                    table=tab,
                )
                is_edge = mask[index] | (krp_srp == 0) | (krp_srp == krp_max)
                i = index[is_edge]
                table[i, KRP_K1] = table[i, KRP] / krp_max
                table[i, KRP_K2] = table[i, KRP_K1]
                i = index[~is_edge]
                krpr = table[i, KRPR]
                table[i, KRP_K1] = krpr / krp_srp
                table[i, KRP_K2] = (table[i, KRP] - krpr) / (krp_max - krp_srp)
                table[i, KRP_B2] = krpr - table[i, KRP_K2] * krp_srp
