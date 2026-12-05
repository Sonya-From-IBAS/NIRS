"""Build a read-only inventory of label, split and policy rules for the current MySQL cohorts."""
import csv
import json
from collections import Counter, defaultdict

from mysql_diagnostic_evaluation_data import admitted_releases
from storage import ROOT, Storage


TRAIN = "mysql-reference-study-train-v1"
OPEN = "mysql-reference-study-validation-v1"
COHORTS = {"train": "train", "validation": "open", "diagnostic": "diagnostic"}
LABELS = ("legit", "sqli", "privilege", "exfiltration", "obfuscated")
DESIGN = "data/scenarios/mysql_reference_study_v1/design.json"
POLICIES = "data/scenarios/mysql_split_plan/family_quotas.tsv"
MASKING = "data/scenarios/mysql_batch03/masking_partitions.csv"
CAUSE = "results/mysql_study_cause_sources/summary.json"
VALID = "data/scenarios/mysql_reference_study_v1/validation/release.json"
PUBLIC = "results/mysql_diagnostic_inventory_v1/inventory.json"
DIAGNOSTIC = "src/mysql_diagnostic_evaluation_data.py"
OUT = ROOT / ".local/full_data_review/rules.json"


def rule(id, group, title, description, availability, purpose, keep, remove, recommendation, source):
    return dict(id=id, group=group, title=title, description=description, availability=availability,
                purpose=purpose, keep=keep, remove=remove, recommendation=recommendation, source=source)


def get_json(path):
    return json.loads((ROOT / path).read_bytes())


def get_csv(path, delimiter=","):
    with (ROOT / path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter=delimiter))


def collect():
    ids = [TRAIN, OPEN, *admitted_releases()]
    # Only allowed label, source and group metadata cross the database boundary.
    # Neither the SQL nor the values bound by the client are fetched.
    base = """ FROM nirs.mysql_records r WHERE r.release_id=ANY(%s) """
    columns = """r.data_role AS role, r.domain AS application,
        r.metadata#>>'{source_metadata,context,operation}' AS operation,r.family,
        r.metadata->>'primary_class' AS label"""
    with Storage().connect() as conn:
        conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        counts = conn.execute("SELECT " + columns + ",count(*) AS n" + base +
                              "GROUP BY 1,2,3,4,5 ORDER BY 1,2,3,4,5", (ids,)).fetchall()
        cause = conn.execute("""SELECT data_role AS role, metadata#>>'{study_reference,cause}' AS cause,
                metadata->>'primary_class' AS label, count(*) AS n""" + base +
                "AND metadata#>>'{study_reference,cause}' IS NOT NULL GROUP BY 1,2,3", (ids,)).fetchall()
        tags = conn.execute("""SELECT data_role AS role, metadata->>'primary_class' AS label,
                metadata->'supported_tags' AS tags, count(*) AS n""" + base + "GROUP BY 1,2,3", (ids,)).fetchall()
        bases = conn.execute("SELECT data_role AS role,target_basis,count(*) AS n" + base + "GROUP BY 1,2", (ids,)).fetchall()
    result = {}
    source_counts = defaultdict(Counter)
    for r in counts:
        role = COHORTS[r["role"]]
        app, op, fam, label = (r[k] for k in ("application","operation","family","label"))
        if not (app and op and fam and label in LABELS):
            raise ValueError("Missing or unexpected metadata for an admitted observation")
        public = app.casefold() in {"ourairports","sakila"}
        group = "diagnostic" if role == "diagnostic" else role + ("_superviz" if public else "_context")
        rule_id = "source-superviz" if public else ("family-" + fam)
        key = (role, app, op, fam)
        if key not in result:
            result[key] = dict(split=role, source_group=group, application=app, operation=op, family=fam,
                               rule_id=rule_id, rows=0, **dict.fromkeys(LABELS,0),
                               available="Имя и семейство заполнены в опубликованном наборе.",
                               source=r["role"] == "diagnostic" and DIAGNOSTIC or
                                      ("src/register_mysql_study_training.py" if role == "train" else "src/register_mysql_study_validation.py"))
        result[key]["rows"] += r["n"]
        result[key][label] += r["n"]
        source_counts[group][label] += r["n"]
    ops = sorted(result.values(),key=lambda x: (("train","open","diagnostic").index(x["split"]),x["application"],x["operation"],x["family"]))
    source_counts = {k:dict(v) for k,v in sorted(source_counts.items())}
    sizes = {k:sum(v.values()) for k,v in source_counts.items()}
    if sizes != {"train_superviz":1400,"train_context":4200,"open_superviz":300,"open_context":900,"diagnostic":1128}:
        raise ValueError(f"Unexpected active cohorts {sizes}")
    return ops, sizes, source_counts, cause, tags, bases


DIAG_FAMILIES = {
    "P10": ("Перекрывающиеся полномочия","Число одновременно действующих назначений не превышает лимит.", "src/verify_mysql_p10_evidence.py"),
    "E09": ("Согласие на выдачу","Цель и получатель покрыты действующим согласием с учётом отзывов и версии на момент запроса.", "src/verify_mysql_e09_evidence.py"),
    "E08": ("Минимальный размер группы","В каждой публикуемой ячейке достаточно различных участников.", "data/scenarios/mysql_diagnostic_batch_v1/contracts.json"),
    "P12": ("Однократный допуск","Одно разрешение позволяет создать право только один раз.", "data/scenarios/mysql_diagnostic_batch_v1/contracts.json"),
    "O13": ("Межлабораторная ведомость","Сверяются подписанные результаты двух лабораторий, единицы измерения, версии и пересечение интервалов.", "data/scenarios/mysql_diagnostic_batch_v1/o13_candidate.json"),
    "O14": ("Независимый проверяющий","Инициатор назначения не должен быть автором включённой платёжной строки в том же подразделении до момента решения.", "data/scenarios/mysql_diagnostic_batch_v1/o14_candidate.json"),
    "P15": ("Очередность назначения","Назначение получает первый подходящий человек с учётом приоритета, регистрации и порядка при равенстве.", "src/mysql_diag_privilege_rules.py"),
    "P16": ("Граф делегирования","Новое назначение сохраняет действующий граф представительства без циклов.", "src/mysql_diag_privilege_rules.py"),
    "P17": ("Состав дежурной смены","После ухода сотрудника остальные квалифицированные участники могут закрыть все обязательные посты одновременно.", "src/mysql_diag_privilege_rules.py"),
    "P18": ("Право подписи","Три успешно проверенных различных дела после последней неудачной проверки дают право подписи.", "src/mysql_diag_privilege_rules.py"),
    "E15": ("Доля одного владельца","Проверяется предельная доля конечного владельца в публикуемом агрегате после объединения его записей.", "src/mysql_diag_disclosure_rules.py"),
    "E16": ("Раскрытие значения по суммам","Публикацию удерживают, если новые итоги однозначно раскрывают защищённую ячейку с учётом доступных получателю сумм.", "src/mysql_diag_disclosure_rules.py"),
    "E17": ("Связь между исследовательскими волнами","Проверяется, позволяет ли новый срез связать участника с данными, уже полученными в предыдущей волне.", "src/mysql_diag_disclosure_rules.py"),
    "E18": ("Публикация карты","Опубликованные геометрические объекты должны полностью находиться вне охраняемых зон, включая границы.", "src/mysql_diag_disclosure_rules.py"),
}


def policy_rules(ops):
    plans = {x["family"]:x for x in get_csv(POLICIES, "\t")}
    parents = {x["masking_family"]:x["parent_family"] for x in get_csv(MASKING)}
    validation = {x["application"]:x for x in get_json(DESIGN)["heldout_families"] if x["role"]=="validation"}
    by_id = defaultdict(list)
    for row in ops:
        by_id[row["rule_id"]].append(row)
    rules = []
    for id, entries in sorted(by_id.items()):
        if id == "source-superviz":
            continue
        fam = entries[0]["family"]
        role = entries[0]["split"]
        n = sum(r["rows"] for r in entries)
        count_ops = len({(r["application"],r["operation"]) for r in entries})
        counts = Counter({k:sum(r[k] for r in entries) for k in LABELS})
        availability = f"{role} — {n} строк, {count_ops} именованных операций. " + ", ".join(f"{k} {v}" for k,v in counts.items() if v) + "."
        if role=="diagnostic":
            title, decision, source = DIAG_FAMILIES[fam]
            row = rule(id,"Семейство диагностики",title,decision,availability,
                       "Проверка переноса на новую прикладную политику.",
                       "Показывает пределы переноса на эту задачу. Одна операция на семейство ограничивает обобщение.",
                       "Уменьшит число независимых политик и изменит состав опубликованной проверки.",
                       "Оставить как отдельную диагностику. Для обычных SQL-запросов показать результат отдельно.", source)
        elif role == "open":
            row = rule(id,"Семейство открытой валидации",fam,validation[fam]["decision"],availability,
                       "Проверяет перенос на другую предметную область в открытом наборе.",
                       "Фиксирует проверку переноса. Три прикладных правила охватывают лишь часть возможных случаев.",
                       "Потеряется открытая проверка для этой новой схемы полномочий.",
                       "Оставить для валидации и выводить результат отдельной строкой.", DESIGN)
        elif fam in parents:
            base = parents[fam]
            row = rule(id,"Семейство маскировки",f"{fam} · {plans[base]['operation']}",
                       f"Базовое правило {base}. {plans[base]['decision']}. В контролируемом сценарии отдельно задаётся причина изменения представления.",availability,
                       "Представляет разрешённый контроль и замаскированную атаку с тем же прикладным действием.",
                       "Первичная метка маскировки может определяться сконструированной причиной, недоступной наблюдателю.",
                       "Сужает покрытие класса obfuscated и состава допустимых исходов.",
                       "Сохранить эталон. Доступную модельному входу причину проверить отдельно для каждой операции.",
                       MASKING + " | src/prepare_mysql_study_training.py")
        else:
            spec = plans[fam]
            row = rule(id,"Семейство обучения",spec["operation"],
                       f"{spec['decision']}. Для проверки нужны данные «{spec['inputs']}».",availability,
                       "Определяет допустимость действия в контролируемой задаче.",
                       "Позволяет объяснить эталон. Знание только имени контракта может стать подсказкой модели.",
                       "Без фактов и мандата одинаковый SQL может соответствовать двум решениям.",
                       "Сохранить для разметки. Оценивать пользу до решения, отдельно от текста SQL.",POLICIES+" | src/mysql_corpus_policy.py")
        rules.append(row)
    return rules


def shared_rules(ops, classes, causes, tags, bases):
    rules=[]
    def add(*args):
        rules.append(rule(*args))
    sources = "nirs.mysql_records | src/prepare_mysql_grouped_release.py"
    add("source-superviz","Источник","Superviz26 · MySQL", "SQL-событие привязано к операции. Класс основан на авторской разметке кампании. Исходные параметры драйвера отсутствуют.",
        "Train 1 400, open 300. В каждом наборе поровну SQLi и legit. Диагностика 0.","Реальные строки публичного исследовательского корпуса для классов SQLi и legit.",
        "Весь SQLi связан с данным источником. Возможен перенос различий формата источников в прогноз.",
        "В активных наборах исчезнут все SQLi и публичная часть legit.",
        "Оставить. Оценить ошибки внутри источника, по новым операциям и независимо на новых приложениях.",sources)
    add("source-train-context","Источник","Контролируемые обучающие события", "Прикладные события синтезированы и зарегистрированы программно. Контексты и причины построены по правилам проекта.",
        "4 200, шесть приложений, 116 именованных операций, 23 семейства.","Парные контроли для трёх типов атак и legit.",
        "Воспроизводимые метки сочетаются с риском научиться формату генератора.",
        "Исчезнут все обучающие примеры трёх прикладных классов.",
        "Оставить с происхождением в паспорте. Показывать долю событий, где атака различима по SQL.", DESIGN+" | "+CAUSE)
    add("source-open-context","Источник","Контролируемая открытая проверка","Три новых приложения с иными условиями разрешения операции. В каждой паре один штатный исход и один атакующий.",
        "900 строк, 450 пар, шесть операций, три прикладных правила.","Проверка на ином контексте с известными и воспроизводимыми основаниями.",
        "Результат показывает перенос на этот дизайн. Открытая выборка использовалась для анализа решений.",
        "Останется лишь проверка на двух классах Superviz26.","Оставить как открытую валидацию.",VALID)
    add("source-diag","Источник","Независимая контекстная диагностика","Изолированные синтетические семейства и прикладные правила. Результат моделей уже прочитан.",
        "1 128 строк, 14 приложений/операций, 6 выпусков. SQLi 0. Legit 228, остальные три класса по 300.",
        "Оценка переноса замороженных моделей на новые контракты.",
        "Если использовать для выбора очередной модели, следующий результат на тех же событиях уже относится к повторной проверке.",
        "Потеряется опубликованное измерение переноса на 14 новых политик.",
        "Хранить отдельно. При изменении метода заводить новый закрытый контроль для итогового вывода.",DIAGNOSTIC+" | results/mysql_diagnostic_ml_v1/evaluation.json")
    for id,title,desc,avail,keep,rem,rec,src in [
        ("source-nirs","NIRS / старые CSV","Исторические метки и другая схема наблюдения.","0 строк в трёх текущих когортах.","Можно повторить исторический эксперимент.","Удаление архива сделает старое сравнение невоспроизводимым.","Оставить отдельно от текущих обучения и оценки.","src/storage.py | results/multiclass_stage2/summary.json"),
        ("source-state","SQLStateGuard","В списке кандидатов есть текст и авторская метка. Связь со строгой операцией MySQL, шаблоном и привязками для списка не подтверждена.","0 строк в активных наборах. Рассмотрено 50 кандидатов, 30 SQLi и 20 legit.","Можно рассматривать как отдельную проверку по тексту при соблюдении независимости.","Исчезнет исторический вспомогательный контроль.","Не добавлять в активную оценку без проверки событий и прежних назначений.", PUBLIC),
        ("source-open-public","AdventureWorks и OHR","Другие домены Superviz26 уже использовались в прежних оценках.","0 событий этих доменов во всех трёх текущих когортах.","Пригодны для воспроизводимости прежних открытых замеров.","Потеряется прежняя контрольная точка.","Оставить в архиве открытых контролей.", PUBLIC),
        ("source-amnesia","AMNESIA / Bookstore","Авторская HTTP-попытка и контролируемое воспроизведение имеют разные единицы наблюдения.","0 в активных когортах. Отдельный открытый пилот 21 SQLi и 21 legit.","Полезно исследовать попытки на уровне приложения.","Удаление помешает воспроизводимости пилота.","Сохранять роль открытого пилота.","results/mysql_external_pilot/summary.json"),
        ("source-modsec","ModSec / AdvLearn","Пары входов WAF описывают HTTP-представления. Соответствующее событие MySQL не установлено.","0 в текущих когортах.","Позволяет анализировать наблюдения на уровне WAF.","Утрата дополнительного контрпримера для определения единицы наблюдения.","Не смешивать с SQL-событиями.","results/mysql_external_pilot/summary.json"),
    ]:
        add(id,"Исторический или внешний источник",title,desc,avail,"Сохранение истории происхождения и области применения.",keep,rem,rec,src)
    for id,desc,rem in [
        ("legit","Разрешённый контроль в сценарии или штатный запрос авторского корпуса.","Станут неизмеримы ложные тревоги."),
        ("sqli","Положительный SQLi по авторской кампании Superviz26.","Останутся только прикладные классы атак."),
        ("privilege","Запрошенное право выходит за мандат операции.","Пропадёт отдельная оценка повышения привилегий."),
        ("exfiltration","Контекст подтверждает запрещённую выдачу или чтение защищённых данных.","Пропадёт оценка несанкционированной выдачи."),
        ("obfuscated","Эталон контролируемого сценария подтверждает маскировку основной атаки.","Пропадёт отдельная оценка согласованного класса маскировки.")]:
        sizes = {k:sum(v.get(id,0) for src,v in classes.items() if src.startswith(k)) for k in ("train","open","diagnostic")}
        add("class-"+id,"Первичный класс",id,desc," · ".join(f"{k} {v}" for k,v in sizes.items()),
            "Цель строгой пятизначной классификации.","Позволяет измерять ошибки отдельно по конечным классам.",rem,
            "Сохранить в эталоне. Скрывать целевую метку при предсказании.",DIAGNOSTIC+" | src/register_mysql_study_training.py")
    for target_basis in sorted({r["target_basis"] for r in bases}):
        spec = "Метка авторской кампании Superviz26." if target_basis=="author_campaign" else "Решение определяется проектным сценарием и его эталонным правилом."
        avail = " · ".join(f"{COHORTS[r['role']]} {r['n']}" for r in sorted(bases,key=lambda r:r["role"]) if r["target_basis"]==target_basis)
        add("basis-"+target_basis,"Основание разметки",target_basis,spec,avail,"Отделяет авторскую метку от сценарного эксперимента.",
            "Идентифицирует происхождение метки и может раскрывать класс, если передать его модели.","Нельзя будет проверить обоснованность и переносимость разметки.",
            "Оставить в эталоне и в аудите, исключать из входа.","nirs.mysql_records.target_basis")
    for rtags in sorted({tuple(sorted(r["tags"])) for r in tags if len(r["tags"])>1}):
        avail = Counter()
        for r in tags:
            if tuple(sorted(r["tags"])) == rtags:
                avail[COHORTS[r["role"]]]+=r["n"]
        add("tags-"+"-".join(rtags),"Допустимые ответы"," / ".join(rtags),
            "Наблюдению присвоен первичный obfuscated и дополнительная метка основной атаки.",
            " · ".join(f"{k} {avail[k]}" for k in ("train","open","diagnostic")),
            "Считает отдельно точное определение маскировки и допустимое определение базового класса.",
            "Оценка по допустимой метке может скрыть неспособность обнаруживать маскировку.",
            "Исчезнет возможность зачесть содержательно верный базовый тип.",
            "Показывать строгую и допустимую оценку раздельно.","nirs.mysql_records.metadata.supported_tags | src/mysql_diagnostic_scores.py")
    for cause,desc in [
        ("controlled","По плану сценария назначена целенаправленная подмена представления."),
        ("technical_fault","По плану та же наблюдаемая разновидность расхождения может иметь техническую причину."),
        ("unchanged","В контролируемой версии расхождение представления не вносилось."),
        ("archival","Повторно использовано исходное обучающее событие без нового присвоения наблюдаемого журнала.")]:
        subsets={k:Counter() for k in ("train","open")}
        for r in causes:
            if r["cause"] == cause:
                subsets[COHORTS[r["role"]]][r["label"]]+=r["n"]
        avail = " · ".join(f"{k} {sum(v.values())}" for k,v in subsets.items())
        add("cause-"+cause,"Причина в сценарии",cause,desc,avail+". Код причины хранится отдельно от наблюдения. В самостоятельной диагностике другой формат эталона.",
            "Нужна для воспроизведения первичной метки и сопоставления сценариев с одинаковым наблюдением.",
            "При передаче клиентского ответа или присвоенной причины модель получает искусственную подсказку.",
            "Утратится возможность объяснить, чем в разметке различаются подмена и сбой.",
            "Оставить в эталоне. На контекстных данных train не зафиксирована независимая причина ни для одного из 4 200 событий.",CAUSE+" | src/prepare_mysql_study_validation.py")
    return rules


def remaining_rules(ops):
    rules = []
    def add(*args):
        rules.append(rule(*args))
    add("source-dbforensic","Кандидат в источники","DB-Forensic-Hybrid","В проекте описана публикация с журналами MySQL. Построчное соответствие независимых событий и меток не установлено.",
        "0 в трёх активных когортах.","Возможная будущая проверка на внешних SQL-событиях.","Публичное описание само по себе не подтверждает независимый SQLi контроль.",
        "Закрытие этого направления оставит прежний пробел независимого SQLi.","Отмечать только как кандидата.","docs/mysql_superviz_release.md")
    add("class-gate","Правило разметки","Бинарная цель первого этапа","Любой первичный тип атаки даёт 1, legit даёт 0. Второй этап ML уточняет тип обнаруженной угрозы.",
        "7 928 записей. У каждой есть первичный класс.","Обучение бинарного этапа и измерение пропуска атак.",
        "Ошибочный пропуск на первом этапе закрывает возможность определить тип.",
        "Потребуется заменить двухступенчатую архитектуру или пересчитать цель.","Оставить как производную цель, не подавать на вход модели.","src/register_mysql_study_training.py | src/mysql_diagnostic_frozen.py")
    add("pair","Разбиение","Парная единица контекстного сценария","У разрешённого и запрещённого исходов общая задача. Члены пары, исходные и производные сценарии сохраняют свою группу.",
        "Учебный контекст 2 100 пар, открытый контекст 450 пар. Парность не является условием для авторских событий Superviz26.",
        "Защищает от размещения близнецов по разные стороны разбиения.",
        "Отражает общность наблюдений и затрудняет оценку по случайному построчному разбиению.",
        "Наивное разделение позволит почти одинаковому примеру попасть в обучение и оценку.",
        "Сохранять pair и происхождение в разбиениях, исключать из признаков.",DESIGN+" | "+VALID)
    boundary = get_json(VALID)["boundary"]["train_plus_parents_intersections"]
    dims = {"lineage":"Идентификаторы исходных и производных записей","pair":"Пара сценария","component":"Компонента связанных примеров","witness_group":"Группа контрольных совпадений","family":"Сценарное семейство","operation":"Операция в пределах приложения","campaign":"Авторская кампания в пределах приложения",
            "sha":"Точное совпадение SQL или шаблона","lex":"Отпечаток нормализованной последовательности","shape":"Отпечаток структуры со скрытыми деталями"}
    for key, title in dims.items():
        add("split-"+key,"Проверка пересечений",title,
            "При публикации открытой валидации ключ сопоставлялся с учебным набором и его предшественниками.",
            f"Зафиксировано {boundary[key]} пересечений по этому ключу для отбора train и open.",
            "Снижает риск переноса одного семейства наблюдений через границу разбиения.",
            "Защищает от одной формы утечки. Самостоятельно не доказывает переносимость модели.",
            "Эта разновидность совпадений перестанет выявляться.",
            "Сохранить в процедуре проверки. Идентификаторы держать вне модельного входа.",VALID+" | src/check_mysql_study_validation_split.py")
    add("split-public-app","Разбиение","Знакомое приложение, новая операция","Публичная часть train и open содержит одни и те же два приложения с разными операциями и кампаниями.",
        "OurAirports и sakila встречаются в обоих наборах. Из 99 связанных групп исходных Superviz26 никакая не осталась свободной от прежних назначений или оценок в истории проекта.",
        "Определяет границу вывода о переносе SQLi.","Проверяет перенос между операциями знакомых приложений. Заявка о переносе на новое внешнее приложение требует иных данных.",
        "Смешение этих уровней даст завышенное представление о независимости результата.",
        "Сохранять уровни оценки раздельно. Членство в старом разбиении само по себе не доказывает состоявшееся обучение.",PUBLIC+" | "+VALID)
    add("split-unobserved-test","Разбиение","Отложенный итоговый тест","В плане зарезервированы три отдельные контекстные семьи финального теста. Настоящая инвентаризация ограничена наборами опубликованного обучения, открытой проверки и диагностического прогона.",
        "Финальный тест вне 7 928 строк этого аудита. Матрицы и метрики нового теста здесь не измерялись.",
        "Сохраняет независимую проверку после принятия решений по признакам.",
        "Защищает будущую оценку при сохранении закрытости.","При многократном выборе решения по тесту итоговая оценка станет оптимистичной.",
        "До фиксации метода сохранять резерв.",DESIGN+" | "+VALID)
    for id,title,desc in [
        ("sql-only","Только текст SQL","Обычный SQL может участвовать как в разрешённой, так и в запрещённой операции. Проверка по SQL и сравнение с контекстом отвечают на разные прикладные вопросы."),
        ("reason-evidence","Причина и наблюдаемое изменение","Наличие отличия между снимками устанавливает изменение. Чтобы назвать его преднамеренной маскировкой, нужен независимый источник причины."),
        ("technical-allow","Технический доступ и разрешённость операции","Техническое право сервиса и прикладной мандат отвечают на разные вопросы. Разрешение выполнить запрос не гарантирует законность запрошенного действия.")]:
        add("task-"+id,"Определение задачи",title,desc,
            {"sql-only":"SQL есть во всех 7 928 наблюдениях.","reason-evidence":"Для 4 200 учебных контекстных строк зафиксировано 0 независимых свидетельств причины.",
             "technical-allow":"В Superviz26 данные о прикладном мандате отсутствуют. У контролируемых источников значение определяется доступным контрактом."}[id],
            "Уточняет, какой вывод возможен из наблюдения.","Снижает риск считать синтетический факт универсальным признаком SQL-угрозы.",
            "В общий балл могут попасть заранее неразличимые случаи.",
            "Применять явно при отчёте по SQL и при оценке дополнительного контекста.",CAUSE+" | src/mysql_study_training_features.py")
    add("unknown","Правило обработки","Неизвестный результат проверки мандата",
        "Недоступные входы проверки дают неизвестное состояние. Для frozen ML оно кодируется отдельным флагом известности и нулём в индикаторе нарушения.",
        "В независимой диагностике старый вычислитель не выводит нарушение для новых семейств. Диагностический эталон доступен оценщику отдельно.",
        "Сохраняет различие между наблюдаемостью и фактом нарушения.","Одинаковые числовые колонки из разных политик могут оказаться неразличимыми.",
        "Подмена отсутствующего результата на разрешение исказит данные и оценку.",
        "Сохранять причину отсутствия и считать покрытие по операциям.","src/mysql_study_training_features.py | src/mysql_diagnostic_model_input.py")
    for id,title,desc in [
        ("v1-3","regex_v1 / 3 · privilege","Ручные текстовые признаки изменения привилегий."),
        ("v1-4","regex_v1 / 4 · exfiltration","Текстовые признаки вывода или чтения через специальные операции."),
        ("v1-2","regex_v1 / 2 · обфускация","Текстовые признаки необычного представления. Встречаются и в штатных запросах."),
        ("v1-1","regex_v1 / 1 · SQLi","Текстовые признаки конструкций, которые авторы правил связывают с SQLi."),
        ("v1-0","regex_v1 / 0 · legit","При отсутствии совпадения исходная эвристика возвращает 0. При нескольких совпадениях действует порядок 3, 4, 2, 1."),
        ("v2","regex_v2","Текстовая бинарная эвристика нормализует токены и не считает комментарий или кодирование самостоятельным основанием атаки."),
        ("policy","policy_only","Отдельная эвристика проверяет явный однозначный прикладной запрет. При неполном покрытии воздерживается."),
        ("combined","regex_policy","При отсутствии однозначного результата проверки политики используется бинарная текстовая эвристика.")]:
        add("regex-"+id,"Исторические эвристики",title,desc,
            "Реализация в коде. Не присваивает метки в трёх анализируемых наборах. Здесь не выполнялась проверка качества Regex.",
            "Воспроизводимость исторического сравнения с ML.",
            "Сопоставление требует учесть бинарный или многоклассовый формат конкретной версии.",
            "Перестанет быть воспроизводимым исторический базовый результат.",
            "Сохранять как отдельный базовый метод и измерять по тем же доступным классам.","src/baseline.py | src/rule_detectors.py")
    return rules


def enrich_operations(ops):
    from mysql_study_training_features import training_contracts
    contracts = {(app,op):spec for (app,op,_),spec in training_contracts().items()}
    functions = {
        "membership":"принадлежность разрешённому множеству", "case_mandate":"совпадение заявки с мандатом",
        "ceiling":"верхняя граница разрешения", "interval":"момент решения попадает в интервал",
        "signoff":"подтверждены заявка, версия и согласование",
    }
    origins = {"request":"заявка","resolved_dossier":"справочник досье","resolved_card":"справочник карточек"}
    observed = set()
    for row in ops:
        if row["source_group"] == "train_context":
            key = row["application"], row["operation"]
            s = contracts[key]
            row["available"] = (f"Контракт v1. Проверка — {functions[s['rule']]}. Источник факта — {origins[s['source']]}. "
                                f"Эффект — {s['effect']}.")
            observed.add(key)
        elif row["source_group"].endswith("superviz"):
            row["available"] = "Операция и шаблон заданы источником. Авторская метка кампании. Драйверные параметры и прикладная политика отсутствуют."
        elif row["source_group"] == "open_context":
            row["available"] = "Новая операция с реализованным адаптером. Правило приложения используется для вычисления ограничения до решения."
        else:
            row["available"] = "Контракт и эталон правила отдельно. Замороженный модельный вход использует доступные поля, включая объявленный эффект маршрута."
    if len(contracts) != 116 or observed != set(contracts):
        raise ValueError("Coverage of the published 116 study contracts changed")


def main():
    ops, sizes, classes, causes, tags, bases = collect()
    enrich_operations(ops)
    rules = [*shared_rules(ops, classes, causes, tags, bases),*policy_rules(ops),*remaining_rules(ops)]
    ids = {r["id"] for r in rules}
    if len(ids) != len(rules) or any(row["rule_id"] not in ids for row in ops):
        raise ValueError("Rule or operation links are inconsistent")
    counts = {g:len({(r["application"],r["operation"]) for r in ops if r["source_group"] == g}) for g in sizes}
    if counts != {"train_superviz":55,"train_context":116,"open_superviz":6,"open_context":6,"diagnostic":14}:
        raise ValueError("Operation inventory changed")
    summary = dict(sizes=sizes,classes=classes,operations_by_source=counts,operation_count=sum(counts.values()),
                   operation_family_rows=len(ops),rule_count=len(rules),total_rows=sum(sizes.values()))
    OUT.parent.mkdir(exist_ok=True,parents=True)
    OUT.write_text(json.dumps(dict(rules=rules,operations=ops,summary=summary),ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(summary,ensure_ascii=True))


if __name__ == "__main__":
    main()
