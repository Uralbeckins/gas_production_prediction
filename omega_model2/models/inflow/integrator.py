"""Интегратор считает интегралы от 1/(BG*μG)."""

from .interpolator import FloatArray, Fraction, IntArray, Interpolator, np, pd

# Индексы столбцов в итоговой таблице
PRESSURE, CUMULATIVE = 0, 2
# Для подсчета значения квадратного трехчлена, являющегося площадью трапеции
COEFFICIENT0, COEFFICIENT1, COEFFICIENT2 = 5, 4, 3


class InverseIntegrator:
    """
    Считает интегралы от 1/(BG*μG) и их производные по WBHP (для E1 моделей).
    Старается сохранить максимальную точность.
    После инициализации работает за O(n*log(k)) операций на запрос,
    где n - длина запрашиваемого вектора, k - длина PVDG таблицы.
    Нельзя применять для значений NoneType и Inf!
    """

    def __init__(
        self,
        table: pd.DataFrame,
        interpolator: Interpolator,
        max_pressure: Fraction = Fraction(1000),
    ) -> None:
        """
        Конструктор.
        table: PVDG таблица (столбцы должны идти в том же порядке,
        как в data-файлах, последний столбец - регион);
        interpolator: интерполятор таблиц PVDG, PVTW, ROCKTAB, SGFN, SWFN;
        max_pressure: максимальное (невозможное) давление в барах;
        return: None
        """
        self._interpolator = interpolator
        self._lib = interpolator.get_lib()
        # Порядок столбцов в таблицах
        self._cols = ["pG", "1/(BG*μG)", "cumulative", "a", "b", "c"]
        self._preprocessing(table=table.copy())
        for i, tab in enumerate(self.table):
            start = self._add_table(
                table=tab,
                max_pressure=max_pressure,
                is_start=True,
            )
            end = self._add_table(
                table=tab,
                max_pressure=max_pressure,
                is_start=False,
            )
            self.table[i] = pd.concat([start, tab, end], ignore_index=True)
        self._cumulative_areas()
        self._add_coefficients()
        self._prepare_table()

    def __repr__(self) -> str:
        """
        Строковое представление класса.
        return: представление класса
        """
        device = "CPU" if self._lib is np else "GPU"
        return "\n".join(
            (
                f"Порядок столбцов в таблицах: {self._cols}",
                f"Процессор для вычислений: {device}",
                f"Соответствие PVTNUM пар (индексы региона, PVDG): "
                f"{self._pvt_mapper}",
            )
        )

    def up_sum(
        self,
        cbp: FloatArray,
        result: FloatArray,
    ) -> None:
        """
        Верхняя кумулятивная сумма за вычетом площади верхней трапеции.
        Метод вызывается перед подсчетом интеграла (self.integral).
        Нужен для исключения пересчета величины при балансировке наземной сети.
        cbp: давление CBP (размерность n_connections*n_scenarios);
        result: UP_SUM - запись (размерность n_connections*n_scenarios);
        return: None
        """
        for index, pvdg in self._pvt_mapper:
            pressure = cbp[index]
            last = pvdg[:, PRESSURE].searchsorted(v=pressure)
            result[index] = pvdg[last, CUMULATIVE] - self._trapezoid(
                pressure=pressure, i=last, table=pvdg
            )

    def integral(
        self,
        cpr: FloatArray,
        up_sum: FloatArray,
        result: FloatArray,
    ) -> None:
        """
        Интеграл 1/(BG*μG) в пределах от CPR до CBP, CPR = WBHP + CPHTPREV,
        где WBHP - переменная.
        cpr: давление CPR (размерность n_connections*n_scenarios);
        up_sum: верхняя кумулятивная сумма за вычетом площади верхней трапеции,
        UP_SUM (размерность n_connections*n_scenarios);
        result: INTEGRAL - запись (размерность n_connections*n_scenarios);
        return: None
        """
        for index, pvdg in self._pvt_mapper:
            pressure = cpr[index]
            first = pvdg[:, PRESSURE].searchsorted(v=pressure)
            result[index] = (
                self._trapezoid(pressure=pressure, i=first, table=pvdg)
                - pvdg[first, CUMULATIVE]
            )
        result += up_sum

    def diff(
        self,
        pressure: FloatArray,
        result: FloatArray,
    ) -> None:
        """
        Производная по WBHP от интеграла 1/(BG*μG) в пределах от CPR до CBP,
        CPR = WBHP + CPHTPREV, где WBHP - переменная.
        pressure: давление CPR (размерность n_connections*n_scenarios);
        result: DIFF_INTEGRAL - запись (размерность n_connections*n_scenarios);
        return: None
        """
        self._interpolator.inv_bg_mg(pressure=pressure, result=result)
        result *= -1

    def _preprocessing(self, table: pd.DataFrame) -> None:
        """
        Предобработка таблицы.
        table: PVDG таблица (столбцы должны идти в том же порядке,
        как в data-файлах, последний столбец - регион);
        return: None
        """
        table.columns = ["pG", "BG", "μG", "PVTNUM"]
        for col in table.columns:
            table[col] = table[col].map(self._interpolator.to_fraction)
        self.table = [grp for _, grp in table.groupby("PVTNUM", sort=False)]
        for data in self.table:
            data["1/(BG*μG)"] = 1 / (data["BG"] * data["μG"])
            data.drop(columns=["BG", "μG", "PVTNUM"], inplace=True)

    def _cumulative_areas(self) -> None:
        """
        Подсчет кумулятивных площадей (интегралов) методом трапеций.
        return: None
        """
        for table in self.table:
            cum_sum = (
                (table["1/(BG*μG)"] + table["1/(BG*μG)"].shift(1))
                * (table["pG"] - table["pG"].shift(1))
                / 2
            )
            cum_sum.iloc[0] = Fraction(0)
            table["cumulative"] = np.cumsum(cum_sum)

    def _add_coefficients(self) -> None:
        """
        Вычисление коэффициентов a, b, c для подсчета площади трапеции.
        S = (y + y_r) * (p_r - p) / 2;
        y = (y_r - y_l) * (p - p_r) / (p_r - p_l) + y_r;
        => S = a*p^2 + b*p + c = (a*p + b)*p + c
        return: None
        """
        for table in self.table:
            p_l, p_r = table["pG"].shift(1), table["pG"]
            y_l, y_r = table["1/(BG*μG)"].shift(1), table["1/(BG*μG)"]
            table["a"] = (y_l - y_r) / (2 * (p_r - p_l))
            table["b"] = -y_r - 2 * table["a"] * p_r
            table["c"] = p_r * (y_r + table["a"] * p_r)

    def _prepare_table(self) -> None:
        """
        Приведение таблиц к массивам.
        return: None
        """
        ascontiguousarray = self._lib.ascontiguousarray
        self._pvt_mapper = tuple(
            (
                ascontiguousarray(i),
                ascontiguousarray(table[self._cols].to_numpy(dtype=float)),
            )
            for (i, *_), table in zip(
                self._interpolator.get_mapper(region_type="PVTNUM"), self.table
            )
        )
        del self.table

    @staticmethod
    def _add_table(
        table: pd.DataFrame, max_pressure: Fraction, is_start: bool
    ) -> pd.DataFrame:
        """
        Для 1/(BG*μG) выводит начальные или конечные значения в table.
        table: интерполяционная таблица;
        max_pressure: максимальное (невозможное) давление в барах;
        is_start: в начале ли ищутся давления и значения функций?
        return: искомые давления и значения функций
        """
        result = {}
        if is_start:
            i_0, i_1 = 0, 1
        else:
            i_0, i_1 = len(table) - 2, len(table) - 1
        pressure = table.columns.get_loc("pG")
        inv_bg_mg = table.columns.get_loc("1/(BG*μG)")
        p_0, p_1 = table.iloc[i_0, pressure], table.iloc[i_1, pressure]
        y_0, y_1 = table.iloc[i_0, inv_bg_mg], table.iloc[i_1, inv_bg_mg]
        coef_k = (y_1 - y_0) / (p_1 - p_0)
        coef_b = y_0 - coef_k * p_0
        result["pG"] = [-max_pressure if is_start else max_pressure]
        result["1/(BG*μG)"] = [coef_k * result["pG"][0] + coef_b]
        return pd.DataFrame(result)

    @staticmethod
    def _trapezoid(
        pressure: FloatArray,
        i: IntArray,
        table: FloatArray,
    ) -> FloatArray:
        """
        Вычисление площадей трапеций.
        S = a*p^2 + b*p + c = (a*p + b)*p + c
        pressure: давление;
        i: индексы для table;
        table: рассматриваемая таблица;
        return: площади трапеций
        """
        return (
            table[i, COEFFICIENT2] * pressure + table[i, COEFFICIENT1]
        ) * pressure + table[i, COEFFICIENT0]
