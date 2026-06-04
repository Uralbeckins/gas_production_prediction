"""
Уравнение притока (P-P для газа и воды).
Сбиты полностью коэффициент проводимости (CTFAC), учет D-фактора (CDFAC) и
ОФП газа (BKRG или CRPG) и воды (BKRW или CRPW) для двухточечного
масштабирования (есть KRG, KRGR, KRW, KRWR).
Еще нужно до конца сбить множитель уплотнения породы (CRTMULT), плотность
на интервале перфорации (CCDEN), давление на интервале перфорации (CPR)
и подготовить для балансировщика уравнения зависимостей CGPR (WGPR)
от WBHP с аналитическими градиентами для максимального ускорения.
Обязательно запустить конструктор перед запуском всего расчета (до прогноза
на первый шаг на пласте).
В будущем чтобы использовать уравнение притока в балансировщике, требуется
сначала вызвать метод preprocessing.
"""

from copy import deepcopy
from fractions import Fraction
from typing import Callable, Dict, Tuple, TypeAlias

from omega_parser.utils.common import save_pkl, Path

from .bkrw_bkrg import BlockKrPhase
from .integrator import InverseIntegrator
from .interpolator import FloatArray, IntArray, Interpolator, cp, np, pd

BoolArray: TypeAlias = np.ndarray | cp.ndarray

GAS, WAT = 0, 1


class Inflow:
    """
    Вычисляет соотношения забойного давления и дебита газа и воды скважины.
    Нельзя применять для значений NoneType и Inf!
    """

    def __init__(
        self,
        tables: Dict[str, pd.DataFrame],
        device: str,
        cumsum_func: Callable[[FloatArray, str], FloatArray],
    ) -> None:
        """
        Конструктор.
        tables: ключи - названия таблиц (PVDG; PVTW; ROCKTAB; SGFN; SWFN;
        GRAVITY), значения - таблицы (столбцы должны идти в том же порядке,
        как в data-файлах, последний столбец - регион);
        device: процессор для вычислений (CPU или GPU);
        cumsum_func: кумулятивная сумма по скважинам, принимает массив и
        направление расчета (forward или backward);
        return: None
        """
        self._tables = deepcopy(tables)
        self._tables.pop("GRAVITY")
        self._interpolator: Interpolator
        self._integrator: InverseIntegrator
        self._bkrp: BlockKrPhase
        self._device = device
        self._lib = cp if device == "GPU" else np
        self._cumsum_func = cumsum_func

    def __repr__(self) -> str:
        """
        Строковое представление класса.
        return: представление класса
        """
        return "\n".join(
            (
                f"Таблицы: {self._tables}",
                f"Процессор для вычислений: {self._device}",
                f"Интерполятор: {self._interpolator}",
                f"Интегратор: {self._integrator}",
                f"ОФП: {self._bkrp}",
            )
        )

    def prepare_data(
        self,
        conn_data: Dict[str, FloatArray | IntArray],
        const_data: Dict[str, FloatArray | IntArray | Tuple[IntArray]],
        time_idx: int,
    ) -> None:
        """
        Подготовка интерполятора, интегратора, ОФП и подсчет CRTMULT
        (вызывается до первого прогноза).
        conn_data: ключи - мнемоники, значения - таблицы с данными по
        перфорациям на все временные шаги (размер n_connections*n_time),
        мнемоники DTIME = t_i - t_{i-1} (прошло дней с прошлого шага), BSGAS,
        BSWAT, CBP, CBP_PRED_INFLOW(t_i) = (CBP(t_i) +
        + (CBP(t_i) - CBP(t_{i-1})) / DTIME(t_i) * DTIME(t_{i+1})), CRTMULT,
        CTFAC, CTFACROC, ln(2*CEFR/CDIAM)+CSKIN, CDFAC, CPR, CPHT, CCDEN,
        CGPR, CWPR, CU#CSTAT, BKRG, BKRW, CDRD, 1/BW(CBP), μW(CBP), UP_SUM,
        INTEGRAL, CTFACROC*BKRG, CTFACROC*BKRW/(BW(CBP)*μW(CBP)), CGPR_INFLOW,
        CWPR_INFLOW, CPR_CCDEN, 1/BG(CPR_CCDEN), BW(CPR_CCDEN), CGPR_CUM,
        CWPR_CUM;
        const_data: ключ - мнемоника, значение - постоянные величины (PVTNUM,
        PVTNUM_MAPPER, SATNUM, SATNUM_MAPPER, ROCKNUM, ROCKNUM_MAPPER, SWL,
        SWCR, SGL, SGCR, SGU, SWU, KRG, KRGR, KRW, KRWR, CBP_INIT, WGDN, WWDN,
        Z (координата по Z центра масс блока), FIRST_CONN (индекс строки с
        верхней перфорацией скважины), CPHT_GH = g*DZ, где g = 0.0000980665,
        DZ_j = Z_j - Z_{j-1}, Z_j - это Z координата центра масс блока с j-й
        перфорацией (нумерация сверху с 0), Z_{-1} = WBHRD);
        time_idx: индекс времени;
        return: None
        """
        self._interpolator = Interpolator(
            tables=self._tables, data=const_data, device=self._device
        )
        self._integrator = InverseIntegrator(
            table=self._tables["PVDG"],
            interpolator=self._interpolator,
            max_pressure=Fraction(1000),
        )
        self._bkrp = BlockKrPhase(
            interpolator=self._interpolator,
            data=const_data,
        )
        self._crtmult(
            conn_data=conn_data,
            const_data=const_data,
            time_idx=time_idx,
        )

    def preprocessing(
        self,
        conn_data: Dict[str, FloatArray | IntArray],
        const_data: Dict[str, FloatArray | IntArray | Tuple[IntArray]],
        time_idx: int,
    ) -> None:
        """
        Вычисление CTFACROC*BKRG, CTFACROC*BKRW/(BW(CBP)*μW(CBP)), UP_SUM.
        UP_SUM нужен для вычисления интеграла.
        conn_data: ключи - мнемоники, значения - таблицы с данными по
        перфорациям на все временные шаги (размер n_connections*n_time),
        мнемоники DTIME = t_i - t_{i-1} (прошло дней с прошлого шага), BSGAS,
        BSWAT, CBP, CBP_PRED_INFLOW(t_i) = (CBP(t_i) +
        + (CBP(t_i) - CBP(t_{i-1})) / DTIME(t_i) * DTIME(t_{i+1})), CRTMULT,
        CTFAC, CTFACROC, ln(2*CEFR/CDIAM)+CSKIN, CDFAC, CPR, CPHT, CCDEN,
        CGPR, CWPR, CU#CSTAT, BKRG, BKRW, CDRD, 1/BW(CBP), μW(CBP), UP_SUM,
        INTEGRAL, CTFACROC*BKRG, CTFACROC*BKRW/(BW(CBP)*μW(CBP)), CGPR_INFLOW,
        CWPR_INFLOW, CPR_CCDEN, 1/BG(CPR_CCDEN), BW(CPR_CCDEN), CGPR_CUM,
        CWPR_CUM;
        const_data: ключ - мнемоника, значение - постоянные величины (PVTNUM,
        PVTNUM_MAPPER, SATNUM, SATNUM_MAPPER, ROCKNUM, ROCKNUM_MAPPER, SWL,
        SWCR, SGL, SGCR, SGU, SWU, KRG, KRGR, KRW, KRWR, CBP_INIT, WGDN, WWDN,
        Z (координата по Z центра масс блока), FIRST_CONN (индекс строки с
        верхней перфорацией скважины), CPHT_GH = g*DZ, где g = 0.0000980665,
        DZ_j = Z_j - Z_{j-1}, Z_j - это Z координата центра масс блока с j-й
        перфорацией (нумерация сверху с 0), Z_{-1} = WBHRD);
        time_idx: индекс времени;
        return: None
        """
        ctfacroc = conn_data["CTFACROC"][:, time_idx]
        ctfacroc[:] = (
            conn_data["CRTMULT"][:, time_idx] * conn_data["CTFAC"][:, time_idx]
        )
        time_next = time_idx + 1
        if time_next < conn_data["CRTMULT"].shape[1]:
            self._crtmult(
                conn_data=conn_data,
                const_data=const_data,
                time_idx=time_next,
            )
        bkrg = conn_data["BKRG"][:, time_idx]
        bkrw = conn_data["BKRW"][:, time_idx]
        self._bkrp.bkr_phase_1(
            saturation=conn_data["BSGAS"][:, time_idx],
            result=bkrg,
            fluid=GAS,
        )
        self._bkrp.bkr_phase_1(
            saturation=conn_data["BSWAT"][:, time_idx],
            result=bkrw,
            fluid=WAT,
        )
        cbp = conn_data["CBP"][:, time_idx]
        inv_bw = conn_data["1/BW(CBP)"][:, time_idx]
        mw = conn_data["μW(CBP)"][:, time_idx]
        self._interpolator.inv_bw(pressure=cbp, result=inv_bw)
        self._interpolator.mw(pressure=cbp, result=mw)
        conn_data["CTFACROC*BKRG"][:, time_idx] = ctfacroc * bkrg
        conn_data["CTFACROC*BKRW/(BW(CBP)*μW(CBP))"][:, time_idx] = (
            ctfacroc * bkrw * inv_bw / mw
        )
        up_sum = conn_data["UP_SUM"][:, time_idx]
        self._integrator.up_sum(cbp=cbp, result=up_sum)

    def compute_cgpr_cwpr(
        self,
        data: Dict[str, FloatArray | IntArray],
        const_data: Dict[str, FloatArray | IntArray | Tuple[IntArray]],
        time_idx: int,
    ) -> None:
        """
        Вычисление дебитов газа и воды в поверхностных условиях по забойному
        давлению.
        data: ключи - мнемоники, значения - таблицы с данными по перфорациям и
        скважинам на все временные шаги (размер n_connections*n_time),
        мнемоники DTIME = t_i - t_{i-1} (прошло дней с прошлого шага), BSGAS,
        BSWAT, CBP, CBP_PRED_INFLOW(t_i) = (CBP(t_i) +
        + (CBP(t_i) - CBP(t_{i-1})) / DTIME(t_i) * DTIME(t_{i+1})), CRTMULT,
        CTFAC, CTFACROC, ln(2*CEFR/CDIAM)+CSKIN, CDFAC, CPR, CPHT, CCDEN,
        CGPR, CWPR, CU#CSTAT, BKRG, BKRW, CDRD, 1/BW(CBP), μW(CBP), UP_SUM,
        INTEGRAL, CTFACROC*BKRG, CTFACROC*BKRW/(BW(CBP)*μW(CBP)), CGPR_INFLOW,
        CWPR_INFLOW, CPR_CCDEN, 1/BG(CPR_CCDEN), BW(CPR_CCDEN), CGPR_CUM,
        CWPR_CUM, WSTAT, WBHP;
        const_data: ключ - мнемоника, значение - постоянные величины (PVTNUM,
        PVTNUM_MAPPER, SATNUM, SATNUM_MAPPER, ROCKNUM, ROCKNUM_MAPPER, SWL,
        SWCR, SGL, SGCR, SGU, SWU, KRG, KRGR, KRW, KRWR, CBP_INIT, WGDN, WWDN,
        Z (координата по Z центра масс блока), FIRST_CONN (индекс строки с
        верхней перфорацией скважины), CPHT_GH = g*DZ, где g = 0.0000980665,
        DZ_j = Z_j - Z_{j-1}, Z_j - это Z координата центра масс блока с j-й
        перфорацией (нумерация сверху с 0), Z_{-1} = WBHRD);
        time_idx: индекс времени;
        return: None
        """
        mask = self._lib.isin(data["WSTAT"][:, time_idx], [1, 2, 4])
        cpr, cphtprev = data["CPR"][:, time_idx], data["CPHT"][:, time_idx - 1]
        cpr[mask] = data["WBHP"][mask, time_idx] + cphtprev[mask]
        cdrd = data["CDRD"][:, time_idx]
        cdrd[:] = data["CBP"][:, time_idx] - cpr
        up_sum = data["UP_SUM"][:, time_idx]
        cgpr = data["CGPR_INFLOW"][:, time_idx]
        cwpr = data["CWPR_INFLOW"][:, time_idx]
        mask &= data["CU#CSTAT"][:, time_idx] == 1
        integral = data["INTEGRAL"][:, time_idx]
        self._integrator.integral(cpr=cpr, up_sum=up_sum, result=integral)
        cgpr[mask] = data["CTFACROC*BKRG"][mask, time_idx] * integral[mask]
        cwpr[mask] = (
            data["CTFACROC*BKRW/(BW(CBP)*μW(CBP))"][mask, time_idx]
            * cdrd[mask]
        )
        mask &= data["CDFAC"][:, time_idx] != 0
        sign_cdrd = self._lib.sign(cdrd[mask])
        cdfac = data["CDFAC"][mask, time_idx]
        ctfac_denominator = data["ln(2*CEFR/CDIAM)+CSKIN"][mask, time_idx]
        cgpr[mask] = (
            sign_cdrd
            * (
                -ctfac_denominator
                + (
                    ctfac_denominator**2
                    + 4 * cdfac * ctfac_denominator * cgpr[mask] * sign_cdrd
                )
                ** 0.5
            )
            / (2 * cdfac)
        )
        self._cpht(conn_data=data, const_data=const_data, time_idx=time_idx)

    def _crtmult(
        self,
        conn_data: Dict[str, FloatArray | IntArray],
        const_data: Dict[str, FloatArray | IntArray | Tuple[IntArray]],
        time_idx: int,
    ) -> None:
        """
        Вычисление множителя уплотнения породы CRTMULT (сбит не полностью,
        нужно доработать, здесь учитывается только вариант с прогнозированием
        с помощью градиента CBP).
        conn_data: ключи - мнемоники, значения - таблицы с данными по
        перфорациям на все временные шаги (размер n_connections*n_time),
        мнемоники DTIME = t_i - t_{i-1} (прошло дней с прошлого шага), BSGAS,
        BSWAT, CBP, CBP_PRED_INFLOW(t_i) = (CBP(t_i) +
        + (CBP(t_i) - CBP(t_{i-1})) / DTIME(t_i) * DTIME(t_{i+1})), CRTMULT,
        CTFAC, CTFACROC, ln(2*CEFR/CDIAM)+CSKIN, CDFAC, CPR, CPHT, CCDEN,
        CGPR, CWPR, CU#CSTAT, BKRG, BKRW, CDRD, 1/BW(CBP), μW(CBP), UP_SUM,
        INTEGRAL, CTFACROC*BKRG, CTFACROC*BKRW/(BW(CBP)*μW(CBP)), CGPR_INFLOW,
        CWPR_INFLOW, CPR_CCDEN, 1/BG(CPR_CCDEN), BW(CPR_CCDEN), CGPR_CUM,
        CWPR_CUM;
        const_data: ключ - мнемоника, значение - постоянные величины (PVTNUM,
        PVTNUM_MAPPER, SATNUM, SATNUM_MAPPER, ROCKNUM, ROCKNUM_MAPPER, SWL,
        SWCR, SGL, SGCR, SGU, SWU, KRG, KRGR, KRW, KRWR, CBP_INIT, WGDN, WWDN,
        Z (координата по Z центра масс блока), FIRST_CONN (индекс строки с
        верхней перфорацией скважины), CPHT_GH = g*DZ, где g = 0.0000980665,
        DZ_j = Z_j - Z_{j-1}, Z_j - это Z координата центра масс блока с j-й
        перфорацией (нумерация сверху с 0), Z_{-1} = WBHRD);
        time_idx: индекс времени;
        return: None
        """
        time_prev = time_idx - 1
        cbp_prev = conn_data["CBP"][:, time_prev]
        cbp_prev_prev = conn_data["CBP"][:, time_idx - 2]
        dtime_cur = conn_data["DTIME"][:, time_idx]
        dtime_prev = conn_data["DTIME"][:, time_prev]
        cbp_pred_prev = conn_data["CBP_PRED_INFLOW"][:, time_prev]
        crtmult_cur = conn_data["CRTMULT"][:, time_idx]
        # Формула через градиент
        cbp_pred_prev[:] = (
            cbp_prev + (cbp_prev - cbp_prev_prev) * dtime_cur / dtime_prev
        )
        # Формула без градиента
        # cbp_pred_prev[:] = cbp_prev
        self._interpolator.multperm(
            pressure=cbp_pred_prev - const_data["CBP_INIT"], result=crtmult_cur
        )

    def _cpht(
        self,
        conn_data: Dict[str, FloatArray | IntArray],
        const_data: Dict[str, FloatArray | IntArray | Tuple[IntArray]],
        time_idx: int,
    ) -> None:
        """
        Вычисление гидростатической поправки на интервале перфорации (сбита
        относительно верхних перфораций при известных плотностях, нужно
        доработать CPHT верхних перфораций и CCDEN).
        conn_data: ключи - мнемоники, значения - таблицы с данными по
        перфорациям на все временные шаги (размер n_connections*n_time),
        мнемоники DTIME = t_i - t_{i-1} (прошло дней с прошлого шага), BSGAS,
        BSWAT, CBP, CBP_PRED_INFLOW(t_i) = (CBP(t_i) +
        + (CBP(t_i) - CBP(t_{i-1})) / DTIME(t_i) * DTIME(t_{i+1})), CRTMULT,
        CTFAC, CTFACROC, ln(2*CEFR/CDIAM)+CSKIN, CDFAC, CPR, CPHT, CCDEN,
        CGPR, CWPR, CU#CSTAT, BKRG, BKRW, CDRD, 1/BW(CBP), μW(CBP), UP_SUM,
        INTEGRAL, CTFACROC*BKRG, CTFACROC*BKRW/(BW(CBP)*μW(CBP)), CGPR_INFLOW,
        CWPR_INFLOW, CPR_CCDEN, 1/BG(CPR_CCDEN), BW(CPR_CCDEN), CGPR_CUM,
        CWPR_CUM;
        const_data: ключ - мнемоника, значение - постоянные величины (PVTNUM,
        PVTNUM_MAPPER, SATNUM, SATNUM_MAPPER, ROCKNUM, ROCKNUM_MAPPER, SWL,
        SWCR, SGL, SGCR, SGU, SWU, KRG, KRGR, KRW, KRWR, CBP_INIT, WGDN, WWDN,
        Z (координата по Z центра масс блока), FIRST_CONN (индекс строки с
        верхней перфорацией скважины), CPHT_GH = g*DZ, где g = 0.0000980665,
        DZ_j = Z_j - Z_{j-1}, Z_j - это Z координата центра масс блока с j-й
        перфорацией (нумерация сверху с 0), Z_{-1} = WBHRD);
        time_idx: индекс времени;
        return: None
        """
        lib = self._lib
        cpr_ccden = conn_data["CPR_CCDEN"][:, time_idx]
        # print("--" * 100)
        # print(f"cpr_ccden: {cpr_ccden.min(), cpr_ccden.max()}")
        cpr = conn_data["CPR"][:, time_idx]
        # print(f"cpr: {cpr.min(), cpr.max()}")
        ccden = conn_data["CCDEN"][:, time_idx]
        # print(f"ccden: {ccden.min(), ccden.max()}")
        cpht = conn_data["CPHT"][:, time_idx]
        # print(f"cpht: {cpht.min(), cpht.max()}")
        cpr_ccden[:] = cpr
        # print(f"cpr_ccden: {cpr_ccden.min(), cpr_ccden.max()}")
        mask = cpr[const_data["FIRST_CONN"]] <= 0
        cpr_ccden[mask] = lib.maximum(
            conn_data["CBP"][const_data["FIRST_CONN"], time_idx][mask] - 20,
            1.0,
        )
        # print(f"cpr_ccden: {cpr_ccden.min(), cpr_ccden.max()}")
        inv_bg = conn_data["1/BG(CPR_CCDEN)"][:, time_idx]
        # print(f"inv_bg: {inv_bg.min(), inv_bg.max()}")
        bw = conn_data["BW(CPR_CCDEN)"][:, time_idx]
        # print(f"bw: {bw.min(), bw.max()}")
        self._interpolator.inv_bg(pressure=cpr_ccden, result=inv_bg)
        self._interpolator.bw(pressure=cpr_ccden, result=bw)
        # print(f"inv_bg: {inv_bg.min(), inv_bg.max()}")
        # print(f"bw: {bw.min(), bw.max()}")
        cgpr = conn_data["CGPR_CUM"][:, time_idx]
        cwpr = conn_data["CWPR_CUM"][:, time_idx]
        # print(f"cgpr_cum: {cgpr.min(), cgpr.max()}")
        # print(f"cwpr_cum: {cwpr.min(), cwpr.max()}")
        cgpr[:] = lib.abs(
            self._cumsum_func(
                conn_data["CGPR_INFLOW"][:, time_idx], direction="backward"
            )
        )
        cwpr[:] = lib.abs(
            self._cumsum_func(
                conn_data["CWPR_INFLOW"][:, time_idx], direction="backward"
            )
        )
        # print(f"cgpr_cum: {cgpr.min(), cgpr.max()}")
        # print(f"cwpr_cum: {cwpr.min(), cwpr.max()}")
        ccden_denominator = cgpr / inv_bg + cwpr * bw
        # print(
        #     f"ccden_denominator: {ccden_denominator.min(), ccden_denominator.max()}"
        # )
        mask = ccden_denominator == 0
        ccden[:] = (
            const_data["WGDN"] * cgpr + const_data["WWDN"] * cwpr
        ) / ccden_denominator
        # print(f"ccden: {ccden.min(), ccden.max()}")
        ccden[mask] = const_data["WGDN"][mask] * inv_bg[mask]
        # print(f"ccden: {ccden.min(), ccden.max()}")
        # save_pkl(path=Path("ccden.pkl"), data=ccden)
        # save_pkl(path=Path("CPHT_GH.pkl"), data=const_data["CPHT_GH"])
        cpht[:] = self._cumsum_func(
            ccden * const_data["CPHT_GH"], direction="forward"
        )
        # print(f"cpht: {cpht.min(), cpht.max()}")
