# NIRS SQL

ВКР о выявлении вредоносных MySQL-запросов. Основной вход нового детектора — текст запроса. В исследовании пять классов: штатный запрос, SQL-инъекция, повышение привилегий, эксфильтрация и обфускация. Сравниваем три ML-модели, регулярные выражения, LLM и каскад. Текущая работа начинается с проверки того, какие метки можно обосновать по самому SQL. [Рабочий план](MYSQL_DETECTOR_PLAN.md)

## Данные и результаты

| Что нужно | Где находится |
|---|---|
| Состав данных, признаки, пропуски и правила разметки | [Книга аудита MySQL](results/mysql_data_audit_v1/mysql_data_audit.xlsx). Начать с листов «Выводы» и «Решения по блокам». |
| Что произошло с тремя прежними моделями на новых операциях | [Разбор диагностики](docs/mysql_diagnostic_ml.md) и [метрики по классам](results/mysql_diagnostic_ml_v1/per_class.csv) |
| Наблюдения, версии выборок и зарегистрированные артефакты | Локальная PostgreSQL, схема `nirs`. Физические объекты реестра хранятся в `.local/artifacts`. |
| Замечания руководителя и материалы выступления | Локальные каталоги `review/` и `presentations/` |

В проверенном корпусе 5 600 событий обучения, 1 200 открытой валидации и 1 128 разобранной диагностики. Они служат исходным материалом для этапа 1. Новую версию обучающего корпуса определим после слепой проверки 150 записей.

## Воспроизвести аудит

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

- **Бинарный детектор SQLi.** В этом локальном развёртывании `src/project.py status` показывает предыдущий релиз и зарегистрированные модели. Его старые прогнозы и метрики относятся только к задаче SQLi. Из корня проекта: `.\.venv\Scripts\python.exe -B src/project.py status`.
- **Пилот по представлению заявки.** Код, два тестовых модуля и результаты перенесены вместе в [архив пилота](archive/mysql-presentation-pilot). [Описание опыта и команды воспроизведения](docs/mysql_field_observability.md).
- **Проверка Bookstore.** Код, построчные прогнозы и метрики старого бинарного эксперимента перенесены в [архив Bookstore](archive/bookstore-model-check). [Данные и условия воспроизведения](docs/mysql_external_pilot.md).
- **Прежние локальные разборы и графики.** Десять файлов результатов помещены в `.local/cleanup/legacy-analyses-20261205.zip` с исходными относительными путями. Там же лежат резервные копии девяти скриптов, которые требуются по исходным путям для сверки развёрнутого SQLi-релиза. Состав и контрольные суммы записаны в `legacy-analyses-paths.tsv` рядом с архивом. До правки локальных файлов сохранён отдельный снимок `preparation-local-work-before.zip`.
- **Рабочие копии этапов 7 и 8.** Карта `.local/cleanup/stage7-stage8-duplicates.tsv` связывает каждый освобождённый путь с файлом в `.local/artifacts/objects`, его размером и SHA-256. Для восстановления конкретного файла скопировать `verified_copy` в `original_path` и сверить SHA-256. Резервные копии PostgreSQL хранятся отдельно в `.local/backups`.
