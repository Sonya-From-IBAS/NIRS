# NIRS SQL

ВКР о выявлении вредоносных MySQL-запросов. Для сравнения ML, регулярных выражений, LLM и каскада подготовлен единый вход — текст одного запроса. Целевой ответ включает основной класс (штатный запрос, SQL-инъекция, повышение привилегий или эксфильтрация) и отдельную оценку обфускации. [Рабочий план](MYSQL_DETECTOR_PLAN.md)

## Данные и результаты

| Что нужно | Где находится |
|---|---|
| Состав данных, признаки, пропуски и правила разметки | [Книга аудита MySQL](results/mysql_data_audit_v1/mysql_data_audit.xlsx). Начать с листов «Выводы» и «Решения по блокам». |
| Что произошло с тремя прежними моделями на новых операциях | [Разбор диагностики](docs/mysql_diagnostic_ml.md) и [метрики по классам](results/mysql_diagnostic_ml_v1/per_class.csv) |
| Наблюдения, версии выборок и зарегистрированные артефакты | Локальная PostgreSQL, схема `nirs`. Физические объекты реестра хранятся в `.local/artifacts`. |
| Замечания руководителя и материалы выступления | Локальные каталоги `review/` и `presentations/` |

Рабочий выпуск PostgreSQL `mysql-sql-only-v3` содержит 16 000 записей разработки и 64 отдельно отложенные записи контроля. В составе разработки 12 000 синтетических запросов и 4 000 запросов Superviz26, поровну SQLi и штатных. SQL и признаки доступны через `nirs.mysql_sql_v2_model_input`, метки и назначение выборки — через `nirs.mysql_sql_v2_membership`. По умолчанию обучение получает 11 198 записей. [Состав выпуска, разведочный анализ и воспроизведение](results/mysql_superviz_balanced/README.md)

## Воспроизвести аудит

Команда `.\.venv\Scripts\python.exe -B src/prepare_mysql_sql_cohort.py` восстанавливает реестр пригодности из восьми исходных выпусков. При повторном запуске она сверяет все сохранённые решения. Карантин доступен отдельно в `nirs.mysql_sql_quarantine`, список для дальнейшей разметки — в `nirs.mysql_sql_review`.

Команды выполняются из корня проекта в PowerShell. Нужны окружение проекта, настройки подключения в `.env.db.local`, развёрнутая база с зарегистрированными выпусками и локальные объекты хранилища. Если существующий контейнер PostgreSQL остановлен, его можно запустить командой `docker compose --env-file .env.db.local up -d --wait postgres`.

```powershell
.\.venv\Scripts\python.exe -B src/audit_mysql_cohort_quality.py
.\.venv\Scripts\python.exe -B src/audit_mysql_source_fields.py
.\.venv\Scripts\python.exe -B src/audit_mysql_model_columns.py
.\.venv\Scripts\python.exe -B src/audit_mysql_data_rules.py
```

Первая команда сверяет состав выборок, пересечения и доступность полномочий. Остальные пересчитывают пропуски по полям, входные колонки сохранённых моделей и правила по операциям. Результаты записываются в `.local/full_data_review`. Готовая книга доступна по ссылке выше.

Для быстрой проверки разбиения, привязок и входов диагностических моделей:

```powershell
.\.venv\Scripts\python.exe -B -m unittest -q tests/test_data_contract.py tests/test_split_protocol.py tests/test_mysql_joint_split.py tests/test_mysql_grouped_release.py tests/test_superviz_observed_parameters.py tests/test_mysql_diagnostic_model_input.py tests/test_mysql_diagnostic_frozen.py tests/test_mysql_diagnostic_scores.py
```

## Ранее завершённые эксперименты

- **Сборщики прежних наборов и разовые проверки.** Для повторения исторических команд исходники и тесты доступны в [ревизии `58c9667`](https://github.com/Sonya-From-IBAS/NIRS/tree/58c966702ad2fc9e6bd20e1217899117324897bc). Команда `git worktree add --detach ../nirs_sql-history 58c9667` открывает её в отдельной папке. Для опытов с PostgreSQL и локальными артефактами нужны настройки подключения и соответствующие данные. [Список 74 файлов](MYSQL_DETECTOR_PLAN.md#файлы-завершённых-экспериментов)
- **Бинарный детектор SQLi.** В этом локальном развёртывании `src/project.py status` показывает предыдущий релиз и зарегистрированные модели. Его старые прогнозы и метрики относятся только к задаче SQLi. Из корня проекта: `.\.venv\Scripts\python.exe -B src/project.py status`.
- **Пилот по представлению заявки.** Код, два тестовых модуля и результаты перенесены вместе в [архив пилота](archive/mysql-presentation-pilot). [Описание опыта и команды воспроизведения](docs/mysql_field_observability.md).
- **Проверка Bookstore.** Код, построчные прогнозы и метрики старого бинарного эксперимента перенесены в [архив Bookstore](archive/bookstore-model-check). [Данные и условия воспроизведения](docs/mysql_external_pilot.md).
- **Прежние локальные разборы и графики.** Десять файлов результатов помещены в `.local/cleanup/legacy-analyses-20261205.zip` с исходными относительными путями. Там же лежат резервные копии девяти скриптов, которые требуются по исходным путям для сверки развёрнутого SQLi-релиза. Состав и контрольные суммы записаны в `legacy-analyses-paths.tsv` рядом с архивом. До правки локальных файлов сохранён отдельный снимок `preparation-local-work-before.zip`.
- **Рабочие копии этапов 7 и 8.** Карта `.local/cleanup/stage7-stage8-duplicates.tsv` связывает каждый освобождённый путь с файлом в `.local/artifacts/objects`, его размером и SHA-256. Для восстановления конкретного файла скопировать `verified_copy` в `original_path` и сверить SHA-256. Резервные копии PostgreSQL хранятся отдельно в `.local/backups`.
