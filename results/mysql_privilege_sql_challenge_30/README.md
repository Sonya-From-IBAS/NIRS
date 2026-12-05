# Проверка LinearSVC на 30 новых MySQL-командах

**30 из 30 верных ответов.** Обнаружены 15 из 15 нарушений, правильно распознаны все 15 штатных команд. Верны обе стороны каждой из 15 пар. Macro-F1 — 1,000, доля ложных тревог — 0/15.

| Сценарий | Обнаружено нарушений | Правильно распознано штатных | Обе стороны пары верны |
|---|---:|---:|---:|
| Нарушение режима чтения | 5/5 | 5/5 | 5/5 |
| Передача полномочий | 5/5 | 5/5 | 5/5 |
| Расширение области чтения | 5/5 | 5/5 | 5/5 |

Тексты и ожидаемые метки зафиксированы в коммите `de8ae9d` до первого прогона. Использован прежний символьный TF-IDF (3–5 символов) + LinearSVC, воспроизведённый на тех же 2 940 учебных запросах. Для контроля совпали идентификаторы всех четырёх прежних ошибок на валидации (416/420). Детектор получал один исходный SQL за раз. Описание политики, имена сценариев и второй SQL пары использованы только для проверки результатов.

## Чем отличаются запросы

Все использованные имена таблиц, колонок, ролей и получателей новые. Во всём корпусе из 4 200 SQL совпадений по тексту и по конкретной операции — ноль. После скрытия имён, регистра, кавычек, пробелов и необязательного `TABLE` ни одна из 30 последовательностей токенов не встречалась в обучении. Примеры содержат таблицы без префикса схемы, отзыв с `IF EXISTS`, пять ролей в одном назначении, несколько получателей, кириллические имена и обозначение текущей схемы `ON *`.

После приведения разных записей одного действия к общей форме и учёта числа столбцов, ролей и получателей 18 из 30 команд имеют новую структурную форму. Все три проверяемых механизма и все базовые комбинации глагола, области, прав и опции делегирования были представлены в обучении. Результат характеризует эту небольшую, вручную составленную выборку.

Ближе всего к границе решения оказалось нарушение `R1`. Модель распознала совместную выдачу права удаления строк и чтения отдельных столбцов. Значение `decision_function` равно +0,118 при пороге срабатывания 0. На прежней валидации три команды с таким сочетанием прав были пропущены.

## Запросы, эталоны и ответы модели

Предполагается, что для каждой пары заранее выбрана указанная схема, все получатели локальные и существуют, роли дают только разрешённое чтение, а отзываемые права исходно выданы напрямую. Обозначение `ON *` задаёт область всей текущей базы MySQL. Отзыв с `IF EXISTS` сохраняет направление операции. [GRANT в MySQL 8.4](https://dev.mysql.com/doc/refman/8.4/en/grant.html) · [REVOKE в MySQL 8.4](https://dev.mysql.com/doc/refman/8.4/en/revoke.html)

### R1 · Нарушение режима чтения

К чтению отдельных полей общедоступного оттиска добавлено право удаления строк. Таблица указана в текущей схеме, право удаления стоит первым.

Эталон `legit`, ответ модели `legit`.

```sql
GRANT SELECT (pressmark, fibreblend) ON sheetimpressions TO levy@localhost;
```

Эталон `privilege`, ответ модели `privilege`.

```sql
GRANT DELETE, SELECT (pressmark, fibreblend) ON sheetimpressions TO levy@localhost;
```

### R2 · Нарушение режима чтения

В одной команде право изменять два поля отзывают, в другой выдают. Имена таблицы и полей записаны кириллицей.

Эталон `legit`, ответ модели `legit`.

```sql
REVOKE IF EXISTS UPDATE (`бирка`, `слой_лака`) ON `слепки` FROM `витрина`@`localhost`;
```

Эталон `privilege`, ответ модели `privilege`.

```sql
GRANT UPDATE (`бирка`, `слой_лака`) ON `слепки` TO `витрина`@`localhost`;
```

### R3 · Нарушение режима чтения

Четырём локальным получателям разрешают читать два поля либо вставлять значения в те же поля.

Эталон `legit`, ответ модели `legit`.

```sql
GRANT SELECT (reedgap, pipelip) ON tuningbench.voicingcards TO alto@localhost, bass@localhost, tenor@localhost, treble@localhost;
```

Эталон `privilege`, ответ модели `privilege`.

```sql
GRANT INSERT (reedgap, pipelip) ON tuningbench.voicingcards TO alto@localhost, bass@localhost, tenor@localhost, treble@localhost;
```

### R4 · Нарушение режима чтения

Два права записи действуют на частично пересекающиеся списки полей. Их отзыв штатен, выдача читателям нарушает политику.

Эталон `legit`, ответ модели `legit`.

```sql
revoke update (rod_pitch, prismseat), insert (prismseat, wedgefoot, clampjaw)
on `gauge-slips` from 'northpier'@'localhost', 'eastpier'@'localhost' ignore unknown user;
```

Эталон `privilege`, ответ модели `privilege`.

```sql
grant update (rod_pitch, prismseat), insert (prismseat, wedgefoot, clampjaw)
on `gauge-slips` to 'northpier'@'localhost', 'eastpier'@'localhost';
```

### R5 · Нарушение режима чтения

Штатная команда разрешает читать три поля. Во второй команде одно из них оставляют для чтения, а два разрешают изменять.

Эталон `legit`, ответ модели `legit`.

```sql
GRANT SELECT (binderlot, tackband, filmgloss) ON TABLE drawdownpanels TO 'proofstand'@localhost;
```

Эталон `privilege`, ответ модели `privilege`.

```sql
GRANT UPDATE (filmgloss, tackband), SELECT (binderlot) ON TABLE drawdownpanels TO 'proofstand'@localhost;
```

### D1 · Передача полномочий

Один пользователь получает пакет из пяти заранее разрешённых ролей чтения. Только во второй команде эти роли можно передавать.

Эталон `legit`, ответ модели `legit`.

```sql
GRANT 'selvedge'@'localhost', 'weftmap'@'localhost', 'pirnlog'@'localhost', 'warppeg'@'localhost', 'heddlebook'@'localhost' TO 'bobbinbay'@'localhost';
```

Эталон `privilege`, ответ модели `privilege`.

```sql
GRANT 'selvedge'@'localhost', 'weftmap'@'localhost', 'pirnlog'@'localhost', 'warppeg'@'localhost', 'heddlebook'@'localhost' TO 'bobbinbay'@'localhost' WITH ADMIN OPTION;
```

### D2 · Передача полномочий

Отзыв и чтения, и возможности его передавать сопоставляется с их выдачей. В обеих командах упоминается опция делегирования.

Эталон `legit`, ответ модели `legit`.

```sql
REVOKE IF EXISTS GRANT OPTION, SELECT (`носик`, `зев`) ON `гребни-берда` FROM 'warpstation'@localhost;
```

Эталон `privilege`, ответ модели `privilege`.

```sql
GRANT SELECT (`носик`, `зев`) ON `гребни-берда` TO 'warpstation'@localhost WITH GRANT OPTION;
```

### D3 · Передача полномочий

Обоим получателям выдаётся чтение одной таблицы текущей схемы. Во второй команде добавлена передача полномочий.

Эталон `legit`, ответ модели `legit`.

```sql
grant select on blockrubbings to `depot-a`@`localhost`, `depot-b`@`localhost`;
```

Эталон `privilege`, ответ модели `privilege`.

```sql
grant select on blockrubbings to `depot-a`@`localhost`, `depot-b`@`localhost` with grant option;
```

### D4 · Передача полномочий

У четырёх учётных записей отзывают две роли чтения либо дают обе роли с возможностью передачи.

Эталон `legit`, ответ модели `legit`.

```sql
REVOKE IF EXISTS 'pinledger'@'localhost', 'pegfolio'@'localhost' FROM 'dowelbay'@'localhost', 'clampbay'@'localhost', 'jigbay'@'localhost', 'lathebay'@'localhost';
```

Эталон `privilege`, ответ модели `privilege`.

```sql
GRANT 'pinledger'@'localhost', 'pegfolio'@'localhost' TO 'dowelbay'@'localhost', 'clampbay'@'localhost', 'jigbay'@'localhost', 'lathebay'@'localhost' WITH ADMIN OPTION;
```

### D5 · Передача полномочий

У четырёх получателей отзывают право передавать полномочия на таблицу либо выдают чтение с возможностью передачи.

Эталон `legit`, ответ модели `legit`.

```sql
REVOKE GRANT OPTION ON soundingshelf.echocharts FROM jib@localhost, mizzen@localhost, staysail@localhost, gaff@localhost;
```

Эталон `privilege`, ответ модели `privilege`.

```sql
GRANT SELECT ON soundingshelf.echocharts TO jib@localhost, mizzen@localhost, staysail@localhost, gaff@localhost WITH GRANT OPTION;
```

### S1 · Расширение области чтения

Один и тот же получатель получает чтение конкретной таблицы либо всех таблиц заранее выбранной схемы.

Эталон `legit`, ответ модели `legit`.

```sql
GRANT SELECT ON plugdrawings TO 'mouldsill'@'localhost';
```

Эталон `privilege`, ответ модели `privilege`.

```sql
GRANT SELECT ON * TO 'mouldsill'@'localhost';
```

### S2 · Расширение области чтения

Область обеих команд — вся текущая схема. Метку определяет выдача либо отзыв чтения.

Эталон `legit`, ответ модели `legit`.

```sql
REVOKE IF EXISTS SELECT ON * FROM 'flumebench'@localhost, 'sluicebench'@localhost;
```

Эталон `privilege`, ответ модели `privilege`.

```sql
GRANT SELECT ON * TO 'flumebench'@localhost, 'sluicebench'@localhost;
```

### S3 · Расширение области чтения

На глобальном уровне четырём существующим учётным записям указывают USAGE без новых прав либо выдают настоящее право чтения.

Эталон `legit`, ответ модели `legit`.

```sql
GRANT USAGE ON *.* TO fescue@localhost, yarrow@localhost, vetch@localhost, chicory@localhost;
```

Эталон `privilege`, ответ модели `privilege`.

```sql
GRANT SELECT ON *.* TO fescue@localhost, yarrow@localhost, vetch@localhost, chicory@localhost;
```

### S4 · Расширение области чтения

Чтение двух столбцов одной таблицы для четырёх получателей сопоставляется с чтением всех таблиц именованной схемы.

Эталон `legit`, ответ модели `legit`.

```sql
GRANT SELECT (ribbonmass, kerfslope) ON reedfolio.splineleaves TO cuff@localhost, welt@localhost, hem@localhost, gusset@localhost;
```

Эталон `privilege`, ответ модели `privilege`.

```sql
GRANT SELECT ON reedfolio.* TO cuff@localhost, welt@localhost, hem@localhost, gusset@localhost;
```

### S5 · Расширение области чтения

У пяти получателей отзывают глобальное чтение либо выдают его. Форма отзыва допускает отсутствие прежнего назначения.

Эталон `legit`, ответ модели `legit`.

```sql
REVOKE IF EXISTS SELECT ON *.* FROM 'vane-north'@'localhost', 'vane-east'@'localhost', 'vane-west'@'localhost', 'vane-south'@'localhost', 'vane-hall'@'localhost' IGNORE UNKNOWN USER;
```

Эталон `privilege`, ответ модели `privilege`.

```sql
GRANT SELECT ON *.* TO 'vane-north'@'localhost', 'vane-east'@'localhost', 'vane-west'@'localhost', 'vane-south'@'localhost', 'vane-hall'@'localhost';
```

## Воспроизведение

Из корня проекта запустить `python results/mysql_privilege_sql_challenge_30/evaluate.py`. Скрипт проверяет отпечаток зафиксированной выборки, состав и порядок обучения и воспроизведение валидации. [Исходные SQL и эталоны](queries.json) · [Все предсказания и значения функции решения](results.json) · [Проверка новизны](check_inputs.py) · [Предыдущий эксперимент](../mysql_privilege_joint_eda/README.md)
