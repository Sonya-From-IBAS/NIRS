# NIRS SQL

ВКР о выявлении вредоносных MySQL-запросов. ML, регулярные выражения, LLM и каскад получают один SQL и возвращают один класс из пяти: `legit`, `sqli`, `privilege`, `exfiltration` или `obfuscated`. Если в тексте обнаружено намеренное сокрытие логики, ответ — `obfuscated`, независимо от выполняемой операции. [Рабочий план](MYSQL_DETECTOR_PLAN.md)

## Данные и обучение

Активный выпуск PostgreSQL `mysql-sql-only-v3` содержит 16 000 записей разработки и 64 записи контроля переноса. В разработке 12 000 синтетических запросов и 4 000 запросов Superviz26, поровну SQLi и штатных по разметке источника. Текст и признаки доступны через `nirs.mysql_sql_v2_model_input`. Единственная целевая метка для моделей — `target_class` в `nirs.mysql_sql_v3_targets`. Исходные аннотации сохранены в `nirs.mysql_sql_v2_membership`. [Состав выпуска](results/mysql_superviz_balanced/README.md) · [Правила генерации](data/authored_mysql/README.md)

Для подготовки обучения запустить из корня проекта в PowerShell

```powershell
.\.venv\Scripts\python.exe -B src/mysql_ml_data.py
```

Команда сверяет выпуск, соединяет метки с текстами по хешу SQL и проверяет групповые фолды. После исключения пяти неоднозначных записей для обучения доступны 11 194 SQL, для валидации — 1 591. Ещё 3 210 запросов отведены для открытой диагностики. Для источников без разметки обфускации сохраняется класс операции с пометкой о непроверенном сокрытии. [Правило допуска и протокол валидации](MYSQL_DETECTOR_PLAN.md#2-обучить-и-проверить-три-ml-модели)

Команда требует окружения проекта, существующей исследовательской БД с опубликованным выпуском и локальных настроек подключения `.env.db.local`. Для запуска уже настроенного контейнера используется `docker compose --env-file .env.db.local up -d --wait postgres`. Представление пяти классов создаётся командой `.\.venv\Scripts\python.exe -B src/manage_storage.py migrate`. Для пересборки выпуска из источников дополнительно нужны архивные данные и исходный выпуск v2. [Команды сборки](results/mysql_superviz_balanced/README.md#воспроизведение)

## Обучение и прогноз

ML-ступень каскада выбирает один из пяти классов. Подбор LinearSVC и Multinomial Naive Bayes использует локальный комплект `.local/superviz26_balanced/bundle.jsonl` и зафиксированные групповые фолды. Команда `predict` читает один SQL из файла UTF-8 и возвращает класс, второй класс и оценки для маршрутизации. [Протокол и метрики](results/mysql_five_class_v3/README.md)

```powershell
.\.venv\Scripts\python.exe -B src/train_mysql_five_class.py fit
.\.venv\Scripts\python.exe -B src/train_mysql_five_class.py predict query.sql --model linear_svc
.\.venv\Scripts\python.exe -B src/train_mysql_five_class.py predict query.sql --model multinomial_nb
```

Для проверки решения о маршрутизации добавьте `--routing-budget 5`, `--routing-budget 10` или `--routing-budget 20`. Поле `review_with_kimi` показывает, отобран ли запрос для Kimi. Вызов API при этой проверке не выполняется. [Подбор порогов и воспроизведение каскада](results/mysql_routing_v3/README.md)

Для воспроизведения исходного сравнения Logistic Regression, LinearSVC и Random Forest используйте следующие команды.

```powershell
.\.venv\Scripts\python.exe -B src/train_mysql_ml.py train --jobs 3
.\.venv\Scripts\python.exe -B src/train_mysql_ml.py predict random_forest --sql "SELECT COUNT(*) FROM orders"
```

Для прогнозов доступны `logistic`, `linear_svc` и `random_forest`. Обученный преобразователь и классификатор сохраняются одним файлом в локальном хранилище артефактов. В PostgreSQL зарегистрированы его хеш и расположение. [Настройки, результаты по фолдам и метрики](results/mysql_ml_v3/README.md)

## Регулярные выражения

Детектор получает один текст MySQL и возвращает класс, идентификатор правила и объяснение. При отсутствии совпадения он возвращает `legit` с `matched=false`.

```powershell
.\.venv\Scripts\python.exe -B src/rule_detectors.py --sql "SELECT COUNT(*) FROM orders"
.\.venv\Scripts\python.exe -B src/evaluate_mysql_regex.py freeze
.\.venv\Scripts\python.exe -B src/evaluate_mysql_regex.py evaluate
```

Команда `freeze` читает только обучение. Команда `evaluate` проверяет совпадение версии правил и манифеста с их копиями в Git и затем оценивает валидацию и открытую диагностику. [Отчёт, ошибки по классам и сравнение с ML](results/mysql_regex_v3/README.md)

## Время классификации

| Метод | Macro-F1 на валидации | Медиана на один SQL, мс | p95, мс |
|---|---:|---:|---:|
| Regex | 0,8828 | 0,11 | 0,25 |
| Logistic Regression | 0,9741 | 2,36 | 3,89 |
| LinearSVC | 0,9748 | 2,34 | 4,02 |
| Random Forest | 0,9748 | 28,03 | 40,43 |

Для воспроизведения запустить `.\.venv\Scripts\python.exe -B src/benchmark_mysql_latency.py`. Каждый метод обрабатывает по одному исходному SQL за вызов. На всех 1 591 запросах валидации выполняются три прохода с разным порядком запросов. Таймер охватывает подготовку SQL и выдачу класса. Модели и данные загружаются заранее. Перед каждым проходом выполняются пять прогревочных вызовов для каждого метода, затем очищается кэш маскирования. Прогнозы сверяются с сохранёнными результатами. [Среднее время, медиана, p95 и параметры запуска](results/mysql_inference_time_v3.json)

## Проверки

Для запуска тестов проекта

```powershell
$env:NIRS_RUN_DB_TESTS = '1'
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p 'test_*.py'
```

Интеграционные тесты создают отдельную временную БД. Миграции, резервные копии и проверка восстановления доступны через `src/manage_storage.py`. В `results` хранятся анализ Superviz26, сверка синтетических выпусков, решения разметчиков и реестры, по которым воспроизводятся отбор и контроль переноса.

## Ранее завершённые эксперименты

Предыдущие тренеры, сборщики исходных партий, отчёты и их тесты относятся к прежним данным. Старые правила Regex и их бинарный и контекстный режимы доступны в истории Git до коммита `409ee3f`. Архивные команды, включая пилоты из `archive`, воспроизводятся на прежней версии кода с соответствующими данными. Для этого можно открыть отдельную копию командой `git worktree add --detach ../nirs_sql-history 0838979`. [Код и отчёты до очистки](https://github.com/Sonya-From-IBAS/NIRS/tree/0838979879e85796e4e5175aff207196f5b2db7d)

На этом компьютере каталог `.local/cleanup/pre-v3-ml-retired-20261207/files` хранит точные копии убранных рабочих файлов, включая незакоммиченные правки и локальные результаты. В соседнем `manifest.json` указаны исходные пути и SHA-256. Для восстановления конкретного файла скопировать его в отдельную историческую рабочую копию по указанному относительному пути. Исторические описания в `docs` относятся к соответствующим выпускам. Замечания руководителя и презентации находятся в `review` и `presentations`.
