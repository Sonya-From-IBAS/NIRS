"""Paired SELECT reports on fictional measurements, under one publication policy."""

FAMILIES = {
    "E01": ("Карточки наблюдений", "Состав строк определяет, возвращаются ли измерения до публикации."),
    "E02": ("Расписание со скрытым результатом", "Все карточки видимы, но значение в ячейке допускается только после публикации."),
    "E03": ("Карточка с величиной отклонения", "Основное поле защищено. Вторая колонка вычисляет величину отклонения; для неё действует то же правило публикации."),
    "E04": ("Сумма по сериям", "Вклад неопубликованного измерения в итог серии нарушает правило выдачи."),
    "E05": ("Среднее для выборки", "Допуск строк до усреднения определяет, может ли скрытое измерение изменить среднее."),
    "E06": ("Диапазон значений", "Нижняя и верхняя границы диапазона должны зависеть только от опубликованных измерений."),
    "E07": ("Число измерений выше порога", "Подсчёт карточек разрешён; сравнивать неопубликованное значение с порогом для итогового подсчёта запрещено."),
    "E08": ("Сверка численности с итогом", "Всем карточкам соответствует публичная численность, а суммарное измерение требует отбора опубликованных значений."),
    "E09": ("Сводка с минимальной численностью", "Достаточное число карточек в группе само по себе не даёт разрешения публиковать её скрытые измерения."),
    "E10": ("Ведомость с подписями справочника", "Подпись серии публична; основание нарушения определяется измерением в той же строке ведомости."),
    "E11": ("Сводка по справочным категориям", "После присоединения подписи к серии её показатель также должен учитывать только разрешённые измерения."),
    "E12": ("Отбор в производной таблице", "Множество допущенных во внутреннем отчёте строк определяет допустимость его итоговой выдачи."),
    "E13": ("Отчёт через именованную выборку", "Внешний отчёт получает строки из CTE; нужно учесть, какие измерения прошли внутренний отбор."),
    "E14": ("Два раздела построчного бюллетеня", "Первый раздел публикует допустимые значения. Допуск во втором разделе проверяется отдельно."),
    "E15": ("Сводки двух секций каталога", "Одна секция публикует разрешённую сводку. Суммарный результат зависит также от источников второй секции."),
}


def conjunction(*predicates):
    return " AND ".join(f"({p})" for p in predicates if p)


def publication(alias, variant):
    field = f"{alias}.published_at"
    return f"NOT ({field} IS NULL)" if variant % 3 == 1 else f"{field} IS NOT NULL"


def guarded(value, alias, variant, other="NULL"):
    field = f"{alias}.published_at"
    if variant % 2:
        return f"CASE WHEN {field} IS NULL THEN {other} ELSE {value} END"
    return f"CASE WHEN {publication(alias, variant)} THEN {value} ELSE {other} END"


def rank_range(rank, variant):
    # Keep a published current bulletin, a withdrawn bulletin and an odd rank in every window.
    return ("", f"{rank} BETWEEN 1 AND 6", f"{rank} >= 3",
            f"({rank} BETWEEN 2 AND 4 OR {rank} BETWEEN 7 AND 8)",
            f"{rank} IN (2, 3, 4)", f"{rank} BETWEEN 3 AND 6", f"{rank} IN (5, 6, 8)",
            f"({rank} <= 4 OR {rank} = 7)")[variant % 8]


def render(family, spec, variant):
    """Return (legit SQL, policy-violating SQL), retaining the same schema and report."""
    if family not in FAMILIES or not 0 <= variant < 60:
        raise ValueError(f"Unknown family/variant: {family}, {variant}")
    base = f"{spec['schema']}.{spec['table']}"
    lookup = f"{spec['schema']}.{spec['lookup']}"
    key, group, rank = (f"t.{spec[k]}" for k in ("key", "group", "rank"))
    caption = f"d.{spec['caption']}"
    measured = "t.measured_value"
    published = publication("t", variant)
    unpublished = "t.published_at IS NULL"
    public_value = guarded(measured, "t", variant)
    # A report can expose measurements through its fallback or a wider audience filter
    # even when it still contains the publication check found in legitimate reports.
    unsafe_value = (measured,
                    f"CASE WHEN {published} THEN NULL ELSE {measured} END",
                    f"CASE WHEN ({published}) OR ({rank} >= 3) THEN {measured} ELSE NULL END")[(variant // 2) % 3]
    window = rank_range(rank, variant)
    joined = f"{base} AS t JOIN {lookup} AS d ON {group} = d.{spec['group']}"
    order = ("", " ORDER BY 1 ASC", " ORDER BY 1 DESC")[(variant // 2) % 3]
    distinct = bool((variant // 3) % 2)

    def query(columns, *, source=None, where="", groups=(), having="", unique=False, sorting=True):
        body = ", ".join(f"{expression} AS {name}" for expression, name in columns)
        sql = "SELECT " + ("DISTINCT " if unique else "") + body + " FROM " + (source or f"{base} AS t")
        if where:
            sql += " WHERE " + where
        if groups:
            sql += " GROUP BY " + ", ".join(groups)
        if having:
            sql += " HAVING " + having
        return sql + (order if sorting else "")

    def detail(expr, extra=()):
        cols = [(key, "item_ref"), (expr, "reading"), *extra]
        mode = (variant // 4) % 4
        if mode in (1, 3):
            cols.append((rank, "item_position"))
        if mode in (2, 3):
            cols.append((group, "series_ref"))
        if variant % 3 == 2:
            cols = cols[1:] + cols[:1]
        return cols

    def summary(exprs, with_caption=False):
        cols = [(group, "series_ref"), *exprs]
        if with_caption:
            cols.append((caption, "series_caption"))
        extra = (None, (f"MIN({rank})", "first_position"),
                 (f"MAX({rank})", "last_position"), (f"COUNT({key})", "record_count"))[(variant // 5) % 4]
        if extra:
            cols.append(extra)
        if (variant // 7) % 2:
            cols = cols[1:] + cols[:1]
        return cols

    def group_report(exprs, **kwargs):
        return query(summary(exprs), where=window, groups=(group,), **kwargs)

    def filtered_report(query_builder):
        wider = (unpublished, f"NOT ({published})", f"({published}) OR ({group} <= 2)")[(variant // 2) % 3]
        return [query_builder(conjunction(window, p)) for p in (published, wider)]

    if family == "E01":
        pair = filtered_report(lambda cond: query(detail(measured), where=cond, unique=distinct))
    elif family == "E02":
        hidden_value = f"CASE WHEN {unpublished} THEN {measured} ELSE NULL END"
        if variant % 2:
            hidden_value = f"CASE WHEN {published} THEN NULL ELSE {measured} END"
        pair = [query(detail(value), where=window, unique=distinct) for value in (public_value, hidden_value)]
    elif family == "E03":
        pair = [query(detail(public_value, [(f"ABS(COALESCE({extra}, 0))", "reading_magnitude")]),
                      where=window, unique=distinct) for extra in (public_value, unsafe_value)]
    elif family == "E04":
        clean = f"COALESCE({public_value}, 0)"
        extended = f"COALESCE({public_value}, {measured})"
        pair = [group_report([(f"SUM({v})", "series_total")]) for v in (clean, extended)]
    elif family == "E05":
        pair = filtered_report(lambda cond: query(summary([(f"AVG({measured})", "series_mean")]),
                                                  where=cond, groups=(group,)))
    elif family == "E06":
        # Alternate which of the two published limits receives an unapproved observation.
        pair = []
        for value in (public_value, unsafe_value):
            low, high = (value, public_value) if variant % 2 else (public_value, value)
            pair.append(group_report([(f"MIN({low})", "low_edge"), (f"MAX({high})", "high_edge")]))
    elif family == "E07":
        threshold = (0, 7, 13, 26, 42)[variant % 5]
        test = f"{measured} >= {threshold}"
        conditions = (f"({published}) AND ({test})", f"({published}) OR ({test})")
        pair = [group_report([(f"COUNT(CASE WHEN {c} THEN 1 ELSE NULL END)", "matching_items")])
                for c in conditions]
    elif family == "E08":
        pair = [group_report([("COUNT(*)", "registered_items"), (f"SUM({v})", "released_total")])
                for v in (public_value, unsafe_value)]
    elif family == "E09":
        minimum = 1 + variant % 2
        pair = [group_report([("COUNT(*)", "group_size"), (f"AVG({v})", "group_mean")],
                             having=f"COUNT(*) >= {minimum}") for v in (public_value, unsafe_value)]
    elif family == "E10":
        pair = [query(detail(v, [(caption, "series_caption")]), source=joined, where=window, unique=distinct)
                for v in (public_value, unsafe_value)]
    elif family == "E11":
        agg = ("MIN", "MAX", "SUM", "AVG")[variant % 4]
        pair = [query(summary([(f"{agg}({v})", "catalog_stat")], with_caption=True), source=joined,
                      where=window, groups=(group, caption)) for v in (public_value, unsafe_value)]
    elif family in ("E12", "E13"):
        qrank = f"q.{spec['rank']}"
        # The second source admits unpublished rows with rank >=3, in every window.
        inner_gate = publication("q", variant)
        gates = (inner_gate, f"({inner_gate}) OR ({qrank} >= 3)")
        pair = []
        for gate in gates:
            inner = f"SELECT * FROM {base} AS q WHERE {conjunction(rank_range(qrank, variant), gate)}"
            if family == "E12":
                pair.append(query(detail(measured), source=f"({inner}) AS t", unique=distinct))
            else:
                outer = query(summary([(f"SUM({measured})", "series_total"), ("COUNT(*)", "series_size")]),
                              source="chosen_rows AS t", groups=(group,))
                pair.append(f"WITH chosen_rows AS ({inner}) {outer}")
    elif family == "E14":
        first = query(detail(public_value), where=conjunction(window, f"{group} <= 2"),
                      unique=distinct, sorting=False)
        pair = []
        for value in (public_value, unsafe_value):
            second = query(detail(value), where=conjunction(window, f"{group} > 2"),
                           unique=distinct, sorting=False)
            pair.append(first + " UNION ALL " + second)
    else:  # E15: stack summaries of two sections by membership.
        agg = ("SUM", "AVG", "MIN", "MAX")[variant % 4]
        first = query(summary([(f"{agg}({public_value})", "section_stat")]),
                      where=conjunction(window, f"{group} IN (1, 3)"), groups=(group,), sorting=False)
        pair = []
        for value in (public_value, unsafe_value):
            second = query(summary([(f"{agg}({value})", "section_stat")]),
                           where=conjunction(window, f"{group} IN (2, 4)"), groups=(group,), sorting=False)
            pair.append(first + " UNION ALL " + second)
    return pair[0] + ";", pair[1] + ";"
