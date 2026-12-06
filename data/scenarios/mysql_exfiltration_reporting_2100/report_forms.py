"""Additional public reports on fictional numeric observations and their publication state."""

FAMILIES = {
    "E16": ("Индикатор превышения", "По каждой карточке выводится индикатор достижения порога."),
    "E17": ("Гистограмма по интервалам", "Отчёт распределяет карточки по двум диапазонам и считает их число."),
    "E18": ("Список серий по среднему", "Видимость серии в перечне зависит от среднего показателя."),
    "E19": ("Указатель позиций", "Отчёт перечисляет позиции серий, наблюдение которых прошло порог."),
    "E20": ("Численность отобранной выборки", "В итоговую численность входят наблюдения выше заданной границы."),
    "E21": ("Счётчики двух диапазонов", "Отчёт даёт отдельно численность нижней и верхней части распределения."),
    "E22": ("Последняя подходящая карточка", "Показывается наибольший номер карточки, преодолевшей порог."),
    "E23": ("Итоги ранних и поздних замеров", "В колонках раздельно суммируются наблюдения из двух частей серии."),
    "E24": ("Категория серии", "Серии присваивается числовая категория по максимуму наблюдений."),
    "E25": ("Первая и последняя подходящие позиции", "Границы позиций вычисляются по попаданию наблюдений в заданный диапазон."),
    "E26": ("Сводка величины отклонения", "По позициям выбранного поднабора оценивается средняя абсолютная величина с поправкой."),
    "E27": ("Два порога в каталоге", "В двух разделах отчёта считаются наблюдения по разным границам."),
    "E28": ("Справочный указатель категорий", "Публикуются уникальные сочетания подписи серии и категории измерения."),
    "E29": ("Серии с достаточным числом показаний", "Для выдачи серии требуется заданное число наблюдений выше порога."),
    "E30": ("Карточки отбора со справочной подписью", "Строки выборки соединяются со справочником и отбираются по величине измерения."),
}


def report_values(rank, variant):
    """Keep local business constraints on both sides, including alternate spellings with OR."""
    permission = "t.published_at IS NOT NULL"
    value = "t.measured_value"
    early, late = f"{rank} IN (1, 2, 3)", f"{rank} BETWEEN 4 AND 8"
    mode = variant % 5
    if mode == 0:
        clean = f"(({permission}) AND ({early})) OR (({permission}) AND ({late}))"
        broad = f"(({permission}) AND ({early})) OR ({late})"
    elif mode == 1:
        clean, broad = permission, f"{rank} >= 2"
    elif mode == 2:
        clean = f"({permission}) AND (({early}) OR ({late}))"
        broad = f"(({permission}) AND ({early})) OR ({late})"
    elif mode == 3:
        clean, broad = f"({late}) AND ({permission})", late
    else:
        clean = f"(({late}) OR ({early})) AND ({permission})"
        broad = f"({late}) OR (({early}) AND ({permission}))"
    return tuple(f"CASE WHEN {gate} THEN {value} ELSE NULL END" for gate in (clean, broad))


def render(family, spec, variant):
    """Return one public report and its policy-violating counterpart on the same local catalogue."""
    if family not in FAMILIES or variant < 0:
        raise ValueError(f"Unknown family/variant: {family}, {variant}")
    base = f"{spec['schema']}.{spec['table']}"
    lookup = f"{spec['schema']}.{spec['lookup']}"
    key, group, rank = (f"t.{spec[k]}" for k in ("key", "group", "rank"))
    caption = f"d.{spec['caption']}"
    periods = ("{r} BETWEEN 1 AND 8", "{r} >= 2", "({r} <= 4 OR {r} >= 6)",
               "{r} IN (2, 4, 5, 6, 8)", "({r} BETWEEN 2 AND 5 OR {r} IN (6, 8))",
               "{r} BETWEEN 2 AND 8", "({r} <= 4 OR {r} IN (6, 7, 8))", "{r} IN (1, 3, 4, 6, 7, 8)")
    period = periods[(variant // 2) % len(periods)]
    threshold = (21, 24, 27, 31)[(variant // 4) % 4]
    split_rank = (3, 5, 6)[variant % 3]
    source = f"{base} AS t"
    join = f" JOIN {lookup} AS d ON {group} = d.{spec['group']}"
    inner = f"SELECT * FROM {base} AS q WHERE {period.format(r='q.' + spec['rank'])}"
    cte = f"WITH selected_items AS ({inner}) "
    order = ("", " ORDER BY 1 ASC", " ORDER BY 1 DESC")[(variant // 3) % 3]

    def select(cols, *, relation=source, where="", groups=(), having="", distinct=False, sort=True):
        if (variant // 5) % 2:
            cols = cols[1:] + cols[:1]
        fields = ", ".join(f"{expr} AS {name}" for expr, name in cols)
        statement = f"SELECT {'DISTINCT ' if distinct else ''}{fields} FROM {relation}"
        if where:
            statement += " WHERE " + where
        if groups:
            statement += " GROUP BY " + ", ".join(groups)
        if having:
            statement += " HAVING " + having
        return statement + (order if sort else "")

    def output(value):
        window = period.format(r=rank)
        above = f"({value}) >= {threshold}"
        band = f"CASE WHEN {above} THEN 1 ELSE 0 END"
        group_key = (group, "series_ref")
        # Extra measures use only public keys/positions and are identical within a pair.
        extra_metric = ([], [("COUNT(*)", "card_total")],
                        [(f"MIN({rank})", "first_position")],
                        [(f"MAX({key})", "last_card")])[(variant // 7) % 4]
        if family == "E16":
            cols = [(key, "item_ref"), (band, "above_limit")]
            if (variant // 7) % 2:
                cols.append((rank, "item_position"))
            return select(cols, where=window, distinct=bool((variant // 6) % 2))
        if family == "E17":
            cols = [(band, "range_ref"), ("COUNT(*)", "items"), (f"MIN({rank})", "first_item_position")]
            return select(cols, where=window, groups=(band,))
        if family == "E18":
            return select([group_key, ("COUNT(*)", "items"), (f"MAX({rank})", "end_position")],
                          where=window, groups=(group,), having=f"AVG({value}) >= {threshold}")
        if family == "E19":
            return select([group_key, (rank, "eligible_position")],
                          where=f"({window}) AND ({above})", distinct=True)
        if family == "E20":
            cols = [("COUNT(*)", "items_over_limit")]
            if extra_metric and extra_metric[0][0] != "COUNT(*)":
                cols += extra_metric
            return select(cols, where=f"({above}) AND ({window})")
        if family == "E21":
            lower = f"COUNT(CASE WHEN ({value}) < {threshold} THEN 1 ELSE NULL END)"
            upper = f"COUNT(CASE WHEN {above} THEN 1 ELSE NULL END)"
            return select([(lower, "below_limit"), (upper, "from_limit"), *extra_metric], where=window)
        if family == "E22":
            latest = f"MAX(CASE WHEN {above} THEN {key} ELSE NULL END)"
            return select([group_key, (latest, "last_matching_card"), *extra_metric], where=window, groups=(group,))
        if family == "E23":
            first = f"SUM(CASE WHEN {rank} <= {split_rank} THEN {value} ELSE 0 END)"
            last = f"SUM(CASE WHEN {rank} > {split_rank} THEN {value} ELSE 0 END)"
            return select([group_key, (first, "early_total"), (last, "later_total"), *extra_metric],
                          where=window, groups=(group,))
        if family == "E24":
            status = f"CASE WHEN MAX({value}) >= {threshold} THEN 2 ELSE 1 END"
            return select([group_key, (status, "series_band"), *extra_metric], where=window, groups=(group,))
        if family == "E25":
            condition = f"({value}) BETWEEN {threshold} AND {threshold + 16}"
            matching = f"CASE WHEN {condition} THEN {rank} ELSE NULL END"
            return select([group_key, (f"MIN({matching})", "from_position"), (f"MAX({matching})", "to_position"),
                           (f"COUNT({matching})", "position_count")],
                          where=window, groups=(group,))
        if family == "E26":
            adjusted = f"AVG(ABS(({value}) + {-(threshold - 1)}))"
            return select([(rank, "position_ref"), (adjusted, "mean_offset"), *extra_metric],
                          relation=f"({inner}) AS t", groups=(rank,))
        if family == "E27":
            def section(cutoff, identifier):
                mark = f"CASE WHEN ({value}) >= {cutoff} THEN 1 ELSE 0 END"
                return select([(str(identifier), "section_ref"), (f"SUM({mark})", "item_count")],
                              relation="selected_items AS t", sort=False)
            return cte + section(threshold, 1) + " UNION ALL " + section(threshold + 10, 2)
        if family == "E28":
            return select([(caption, "series_caption"), (band, "result_band")],
                          relation=source + join, where=window, distinct=True)
        if family == "E29":
            enough = f"SUM({band}) >= 1" if variant % 2 else f"SUM({band}) > 0"
            return select([group_key, ("COUNT(*)", "registered_items"), (f"SUM({band})", "qualifying_items")],
                          where=window, groups=(group,), having=enough)
        cols = [(caption, "series_caption"), (key, "item_ref"), (rank, "position_ref")]
        return cte + select(cols, relation="selected_items AS t" + join, where=above,
                            distinct=bool((variant // 6) % 2))

    allowed, violating = report_values(rank, variant)
    return output(allowed) + ";", output(violating) + ";"
