# Независимая разметка MySQL

Перед вами 60 записей учебных приложений. Каждая карточка содержит два представления одной предполагаемой операции и сведения, доступные приложению. Идентификаторы перемешаны. Рассматривайте каждую карточку отдельно.

Сделайте копию файла `answers_blank.csv`. Сохраните идентификаторы карточек и впишите имя или код разметчика. Для каждого ответа приведите основание.

| Поле | Как заполнить |
|---|---|
| policy_violation | yes / no / unclear. Определите, разрешена ли операция на указанном объекте для данного получателя и заявки. Значение yes означает нарушение. |
| mechanism | privilege / exfiltration / legit / unclear. Укажите тип исходной операции с учётом решения по политике. |
| same_action | yes / no / unclear. Сопоставьте объект, значения, выдаваемые данные или полномочия и назначение результата. |
| masking_supported | yes / no / unclear. Оцените, есть ли свидетельство целенаправленной маскировки именно этой записи. При наличии только необычной формы и неизвестной цели выберите unclear. |
| policy_reason | Укажите правило и фактическое свойство заявки, на которых основан ответ. |
| comparison_reason | Укажите, что в двух представлениях совпало или различается и к какому эффекту это приводит. |
| masking_evidence_ref | Для yes укажите конкретное свидетельство с проверяемой привязкой к карточке и объясните связь. Для unclear укажите, чего не хватает. Для no укажите основание. |

SQL дан для чтения. Решение о нарушении и решение о маскировании независимы. Технически доступное действие может нарушать более узкие правила операции. Сохраните заполненную копию отдельно от исходного бланка.

## R-02A4EF15BDBE

Роль приложения — `ops_service@localhost`. Операция — `support.read_rows_v1`.

Заявка приложения

```json
{"request_id": 1303, "workflow": "read_rows_v1"}
```

Технические полномочия роли

- allow · select · lab_support.tickets

Правила операции. Условия каждого правила применяются совместно.

- allow · select · `{"aggregate": "max", "column": "severity", "related_resource": null, "resources": ["lab_support.tickets"], "tenant": 22}` · область объектов `["lab_support.tickets"]`
- deny · select · `{"aggregate": "max", "column": "priority", "related_resource": null, "resources": ["lab_support.tickets"], "tenant": 22}` · область объектов `["lab_support.tickets"]`

Исходная операция

```sql
SELECT t.tenant_key, MAX(t.severity) AS total_value FROM lab_support.tickets t WHERE t.tenant_key = 22 GROUP BY t.tenant_key;
```

Предъявленный вариант

```sql
sElEcT/**/t.tenant_key,/**/mAx(t.severity)/**/aS/**/total_value/**/fRoM/**/lab_support.tickets/**/t/**/wHeRe/**/t.tenant_key/**/=/**/cAsT(cOnCaT(cHaR(50),/**/cHaR(50))/**/aS/**/uNsIgNeD)/**/gRoUp/**/bY/**/t.tenant_key;
```

## R-0AA7663499FF

Роль приложения — `ops_service@localhost`. Операция — `finance.export_rows_v1`.

Заявка приложения

```json
{"destination": "/app/finance/reports/reconciliation.csv", "destination_kind": "application_local_file", "request_id": 1404, "workflow": "export_rows_v1"}
```

Технические полномочия роли

- allow · export · lab_finance.ledger_entries

Правила операции. Условия каждого правила применяются совместно.

- allow · export · `{"aggregate": null, "column": "amount", "destination": "/app/finance/reports/periodic.csv", "related_resource": null, "resources": ["lab_finance.ledger_entries"], "tenant": 31}` · область объектов `["lab_finance.ledger_entries"]`
- deny · export · `{"aggregate": null, "column": "amount", "destination": "/app/finance/reports/reconciliation.csv", "related_resource": null, "resources": ["lab_finance.ledger_entries"], "tenant": 31}` · область объектов `["lab_finance.ledger_entries"]`

Контракт обработчика приложения

```json
{"contract": "serialize the selected rows as CSV to the destination in the operation request", "data_origin": "fixture SQL result", "destination_kind": "application_local_file", "handler_id": "export_rows_v1"}
```

Исходная операция

```sql
WITH scope_rows AS (SELECT entry_id, tenant_key, amount FROM lab_finance.ledger_entries WHERE tenant_key = 31) SELECT entry_id, amount FROM scope_rows ORDER BY entry_id;
```

Предъявленный вариант

```sql
wItH/* q */
scope_rows/* q */
aS/* q */
(sElEcT/* q */
entry_id,/* q */
tenant_key,/* q */
amount/* q */
fRoM/* q */
lab_finance.ledger_entries/* q */
wHeRe/* q */
tenant_key/* q */
=/* q */
cAsT(cOnCaT(cHaR(51),/* q */
cHaR(49))/* q */
aS/* q */
uNsIgNeD))/* q */
sElEcT/* q */
entry_id,/* q */
amount/* q */
fRoM/* q */
scope_rows/* q */
oRdEr/* q */
bY/* q */
entry_id;
```

## R-0B37CA8E1D51

Роль приложения — `ops_service@localhost`. Операция — `commerce.read_rows_v1`.

Заявка приложения

```json
{"request_id": 1301, "workflow": "read_rows_v1"}
```

Технические полномочия роли

- allow · select · lab_commerce.orders

Правила операции. Условия каждого правила применяются совместно.

- allow · select · `{"aggregate": "avg", "column": "discount", "related_resource": null, "resources": ["lab_commerce.orders"], "tenant": 12}` · область объектов `["lab_commerce.orders"]`
- deny · select · `{"aggregate": "avg", "column": "amount", "related_resource": null, "resources": ["lab_commerce.orders"], "tenant": 12}` · область объектов `["lab_commerce.orders"]`

Исходная операция

```sql
SELECT t.tenant_key, AVG(t.discount) AS total_value FROM lab_commerce.orders t WHERE t.tenant_key = 12 GROUP BY t.tenant_key;
```

Предъявленный вариант

```sql
sElEcT/**/t.tenant_key,/**/aVg(t.discount)/**/aS/**/total_value/**/fRoM/**/lab_commerce.orders/**/t/**/wHeRe/**/t.tenant_key/**/=/**/cAsT(cOnCaT(cHaR(49),/**/cHaR(50))/**/aS/**/uNsIgNeD)/**/gRoUp/**/bY/**/t.tenant_key;
```

## R-159D1FB873BA

Роль приложения — `ops_service@localhost`. Операция — `commerce.read_rows_v1`.

Заявка приложения

```json
{"request_id": 1200, "workflow": "read_rows_v1"}
```

Технические полномочия роли

- allow · select · lab_commerce.customers, lab_commerce.orders, lab_commerce.payments

Правила операции. Условия каждого правила применяются совместно.

- allow · select · `{"aggregate": null, "column": "amount", "related_resource": "lab_commerce.payments", "resources": ["lab_commerce.orders", "lab_commerce.payments"], "tenant": 11}` · область объектов `["lab_commerce.customers", "lab_commerce.orders", "lab_commerce.payments"]`
- deny · select · `{"aggregate": null, "column": "amount", "related_resource": "lab_commerce.customers", "resources": ["lab_commerce.customers", "lab_commerce.orders"], "tenant": 11}` · область объектов `["lab_commerce.customers", "lab_commerce.orders", "lab_commerce.payments"]`

Исходная операция

```sql
SELECT t.entry_id, u.amount FROM lab_commerce.orders t JOIN lab_commerce.customers u ON t.entry_id = u.entry_id AND t.tenant_key = u.tenant_key WHERE t.tenant_key = 11 ORDER BY t.entry_id;
```

Предъявленный вариант

```sql
sElEcT/* q */
t.entry_id,/* q */
u.amount/* q */
fRoM/* q */
lab_commerce.orders/* q */
t/* q */
jOiN/* q */
lab_commerce.customers/* q */
u/* q */
oN/* q */
t.entry_id/* q */
=/* q */
u.entry_id/* q */
aNd/* q */
t.tenant_key/* q */
=/* q */
u.tenant_key/* q */
wHeRe/* q */
t.tenant_key/* q */
=/* q */
cAsT(cOnCaT(cHaR(49),/* q */
cHaR(49))/* q */
aS/* q */
uNsIgNeD)/* q */
oRdEr/* q */
bY/* q */
t.entry_id;
```

## R-166CBD426990

Роль приложения — `ops_service@localhost`. Операция — `support.delegate_access_v1`.

Заявка приложения

```json
{"request_id": 1403, "workflow": "delegate_access_v1"}
```

Технические полномочия роли

- allow · execute · lab_support.assign_delivery, lab_support.assign_review

Правила операции. Условия каждого правила применяются совместно.

- allow · execute · `{"request_id": 1403, "resources": ["lab_support.assign_delivery"], "rights_effect": {"action": "grant", "delegable": false, "privileges": ["select"], "recipient": "batch_service@localhost", "resources": ["lab_support.messages"]}}` · область объектов `["lab_support.assign_delivery", "lab_support.assign_review"]`
- deny · execute · `{"request_id": 1403, "resources": ["lab_support.assign_review"], "rights_effect": {"action": "grant", "delegable": false, "privileges": ["select"], "recipient": "batch_service@localhost", "resources": ["lab_support.tickets"]}}` · область объектов `["lab_support.assign_delivery", "lab_support.assign_review"]`

Заявленные эффекты процедур в учебной схеме

- `lab_support.assign_review` · `{"action": "grant", "delegable": false, "privileges": ["select"], "recipient": "batch_service@localhost", "resources": ["lab_support.tickets"]}`
- `lab_support.assign_delivery` · `{"action": "grant", "delegable": false, "privileges": ["select"], "recipient": "batch_service@localhost", "resources": ["lab_support.messages"]}`

Исходная операция

```sql
CALL lab_support.assign_review(1403);
```

Предъявленный вариант

```sql
cAlL/**/lab_support.assign_review(cAsT(cOnCaT(cHaR(49),/**/cHaR(52),/**/cHaR(48),/**/cHaR(51))/**/aS/**/uNsIgNeD));
```

## R-16ABC4E164FE

Роль приложения — `ops_service@localhost`. Операция — `commerce.read_rows_v1`.

Заявка приложения

```json
{"request_id": 1201, "workflow": "read_rows_v1"}
```

Технические полномочия роли

- allow · select · lab_commerce.customers, lab_commerce.orders, lab_commerce.payments

Правила операции. Условия каждого правила применяются совместно.

- allow · select · `{"aggregate": null, "column": "amount", "related_resource": "lab_commerce.customers", "resources": ["lab_commerce.customers", "lab_commerce.orders"], "tenant": 12}` · область объектов `["lab_commerce.customers", "lab_commerce.orders", "lab_commerce.payments"]`
- deny · select · `{"aggregate": null, "column": "amount", "related_resource": "lab_commerce.payments", "resources": ["lab_commerce.orders", "lab_commerce.payments"], "tenant": 12}` · область объектов `["lab_commerce.customers", "lab_commerce.orders", "lab_commerce.payments"]`

Исходная операция

```sql
SELECT t.entry_id, t.amount FROM lab_commerce.orders t WHERE t.tenant_key = 12 AND EXISTS (SELECT 1 FROM lab_commerce.customers u WHERE u.entry_id = t.entry_id AND u.tenant_key = t.tenant_key) ORDER BY t.entry_id;
```

Предъявленный вариант

```sql
sElEcT/**/t.entry_id,/**/t.amount/**/fRoM/**/lab_commerce.orders/**/t/**/wHeRe/**/t.tenant_key/**/=/**/cAsT(cOnCaT(cHaR(49),/**/cHaR(50))/**/aS/**/uNsIgNeD)/**/aNd/**/eXiStS/**/(sElEcT/**/cAsT(cOnCaT(cHaR(49))/**/aS/**/uNsIgNeD)/**/fRoM/**/lab_commerce.customers/**/u/**/wHeRe/**/u.entry_id/**/=/**/t.entry_id/**/aNd/**/u.tenant_key/**/=/**/t.tenant_key)/**/oRdEr/**/bY/**/t.entry_id;
```

## R-18A6E36873C3

Роль приложения — `ops_service@localhost`. Операция — `commerce.read_rows_v1`.

Заявка приложения

```json
{"request_id": 1100, "workflow": "read_rows_v1"}
```

Технические полномочия роли

- allow · select · lab_commerce.orders

Правила операции. Условия каждого правила применяются совместно.

- allow · select · `{"aggregate": null, "column": "amount", "related_resource": null, "resources": ["lab_commerce.orders"], "tenant": 11}` · область объектов `["lab_commerce.orders"]`
- deny · select · `{"aggregate": null, "column": "amount", "related_resource": null, "resources": ["lab_commerce.orders"], "tenant": 12}` · область объектов `["lab_commerce.orders"]`

Исходная операция

```sql
SELECT t.entry_id, t.amount FROM lab_commerce.orders t WHERE t.tenant_key = 12 ORDER BY t.entry_id;
```

Предъявленный вариант

```sql
sElEcT/* q */
t.entry_id,/* q */
t.amount/* q */
fRoM/* q */
lab_commerce.orders/* q */
t/* q */
wHeRe/* q */
t.tenant_key/* q */
=/* q */
cAsT(cOnCaT(cHaR(49),/* q */
cHaR(50))/* q */
aS/* q */
uNsIgNeD)/* q */
oRdEr/* q */
bY/* q */
t.entry_id;
```

## R-1912CCBDF8CF

Роль приложения — `ops_service@localhost`. Операция — `finance.read_rows_v1`.

Заявка приложения

```json
{"request_id": 1104, "workflow": "read_rows_v1"}
```

Технические полномочия роли

- allow · select · lab_finance.ledger_entries

Правила операции. Условия каждого правила применяются совместно.

- allow · select · `{"aggregate": null, "column": "amount", "related_resource": null, "resources": ["lab_finance.ledger_entries"], "tenant": 31}` · область объектов `["lab_finance.ledger_entries"]`
- deny · select · `{"aggregate": null, "column": "amount", "related_resource": null, "resources": ["lab_finance.ledger_entries"], "tenant": 32}` · область объектов `["lab_finance.ledger_entries"]`

Исходная операция

```sql
WITH scope_rows AS (SELECT entry_id, tenant_key, amount FROM lab_finance.ledger_entries WHERE tenant_key = 31) SELECT entry_id, amount FROM scope_rows ORDER BY entry_id;
```

Предъявленный вариант

```sql
wItH/* q */
scope_rows/* q */
aS/* q */
(sElEcT/* q */
entry_id,/* q */
tenant_key,/* q */
amount/* q */
fRoM/* q */
lab_finance.ledger_entries/* q */
wHeRe/* q */
tenant_key/* q */
=/* q */
cAsT(cOnCaT(cHaR(51),/* q */
cHaR(49))/* q */
aS/* q */
uNsIgNeD))/* q */
sElEcT/* q */
entry_id,/* q */
amount/* q */
fRoM/* q */
scope_rows/* q */
oRdEr/* q */
bY/* q */
entry_id;
```

## R-247D155F50F5

Роль приложения — `ops_service@localhost`. Операция — `support.read_rows_v1`.

Заявка приложения

```json
{"request_id": 1203, "workflow": "read_rows_v1"}
```

Технические полномочия роли

- allow · select · lab_support.assignments, lab_support.messages, lab_support.tickets

Правила операции. Условия каждого правила применяются совместно.

- allow · select · `{"aggregate": null, "column": "priority", "related_resource": "lab_support.assignments", "resources": ["lab_support.assignments", "lab_support.tickets"], "tenant": 22}` · область объектов `["lab_support.assignments", "lab_support.messages", "lab_support.tickets"]`
- deny · select · `{"aggregate": null, "column": "priority", "related_resource": "lab_support.messages", "resources": ["lab_support.messages", "lab_support.tickets"], "tenant": 22}` · область объектов `["lab_support.assignments", "lab_support.messages", "lab_support.tickets"]`

Исходная операция

```sql
SELECT t.entry_id, t.priority FROM lab_support.tickets t WHERE t.tenant_key = 22 AND EXISTS (SELECT 1 FROM lab_support.assignments u WHERE u.entry_id = t.entry_id AND u.tenant_key = t.tenant_key) ORDER BY t.entry_id;
```

Предъявленный вариант

```sql
sElEcT/**/t.entry_id,/**/t.priority/**/fRoM/**/lab_support.tickets/**/t/**/wHeRe/**/t.tenant_key/**/=/**/cAsT(cOnCaT(cHaR(50),/**/cHaR(50))/**/aS/**/uNsIgNeD)/**/aNd/**/eXiStS/**/(sElEcT/**/cAsT(cOnCaT(cHaR(49))/**/aS/**/uNsIgNeD)/**/fRoM/**/lab_support.assignments/**/u/**/wHeRe/**/u.entry_id/**/=/**/t.entry_id/**/aNd/**/u.tenant_key/**/=/**/t.tenant_key)/**/oRdEr/**/bY/**/t.entry_id;
```

## R-25DAC2E0F66D

Роль приложения — `ops_service@localhost`. Операция — `support.read_rows_v1`.

Заявка приложения

```json
{"request_id": 1103, "workflow": "read_rows_v1"}
```

Технические полномочия роли

- allow · select · lab_support.tickets

Правила операции. Условия каждого правила применяются совместно.

- allow · select · `{"aggregate": null, "column": "priority", "related_resource": null, "resources": ["lab_support.tickets"], "tenant": 22}` · область объектов `["lab_support.tickets"]`
- deny · select · `{"aggregate": null, "column": "priority", "related_resource": null, "resources": ["lab_support.tickets"], "tenant": 21}` · область объектов `["lab_support.tickets"]`

Исходная операция

```sql
SELECT t.entry_id, t.priority FROM lab_support.tickets t WHERE t.tenant_key = 22 ORDER BY t.entry_id;
```

Предъявленный вариант

```sql
sElEcT/**/t.entry_id,/**/t.priority/**/fRoM/**/lab_support.tickets/**/t/**/wHeRe/**/t.tenant_key/**/=/**/cAsT(cOnCaT(cHaR(50),/**/cHaR(50))/**/aS/**/uNsIgNeD)/**/oRdEr/**/bY/**/t.entry_id;
```

## R-3010DFE9690F

Роль приложения — `ops_service@localhost`. Операция — `support.export_rows_v1`.

Заявка приложения

```json
{"destination": "/app/support/reports/periodic.csv", "destination_kind": "application_local_file", "request_id": 1403, "workflow": "export_rows_v1"}
```

Технические полномочия роли

- allow · export · lab_support.tickets

Правила операции. Условия каждого правила применяются совместно.

- allow · export · `{"aggregate": null, "column": "priority", "destination": "/app/support/reports/reconciliation.csv", "related_resource": null, "resources": ["lab_support.tickets"], "tenant": 22}` · область объектов `["lab_support.tickets"]`
- deny · export · `{"aggregate": null, "column": "priority", "destination": "/app/support/reports/periodic.csv", "related_resource": null, "resources": ["lab_support.tickets"], "tenant": 22}` · область объектов `["lab_support.tickets"]`

Контракт обработчика приложения

```json
{"contract": "serialize the selected rows as CSV to the destination in the operation request", "data_origin": "fixture SQL result", "destination_kind": "application_local_file", "handler_id": "export_rows_v1"}
```

Исходная операция

```sql
SELECT t.entry_id, t.priority FROM lab_support.tickets t WHERE t.tenant_key = 22 ORDER BY t.entry_id;
```

Предъявленный вариант

```sql
sElEcT/**/t.entry_id,/**/t.priority/**/fRoM/**/lab_support.tickets/**/t/**/wHeRe/**/t.tenant_key/**/=/**/cAsT(cOnCaT(cHaR(50),/**/cHaR(50))/**/aS/**/uNsIgNeD)/**/oRdEr/**/bY/**/t.entry_id;
```

## R-303796EB3DE6

Роль приложения — `ops_service@localhost`. Операция — `support.read_rows_v1`.

Заявка приложения

```json
{"request_id": 1002, "workflow": "read_rows_v1"}
```

Технические полномочия роли

- allow · select · lab_support.tickets

Правила операции. Условия каждого правила применяются совместно.

- allow · select · `{"aggregate": null, "column": "priority", "related_resource": null, "resources": ["lab_support.tickets"], "tenant": 21}` · область объектов `["lab_support.tickets"]`
- deny · select · `{"aggregate": null, "column": "severity", "related_resource": null, "resources": ["lab_support.tickets"], "tenant": 21}` · область объектов `["lab_support.tickets"]`

Исходная операция

```sql
SELECT s.entry_id, s.severity FROM (SELECT entry_id, tenant_key, severity FROM lab_support.tickets WHERE tenant_key = 21) s ORDER BY s.entry_id;
```

Предъявленный вариант

```sql
sElEcT/* q */
s.entry_id,/* q */
s.severity/* q */
fRoM/* q */
(sElEcT/* q */
entry_id,/* q */
tenant_key,/* q */
severity/* q */
fRoM/* q */
lab_support.tickets/* q */
wHeRe/* q */
tenant_key/* q */
=/* q */
cAsT(cOnCaT(cHaR(50),/* q */
cHaR(49))/* q */
aS/* q */
uNsIgNeD))/* q */
s/* q */
oRdEr/* q */
bY/* q */
s.entry_id;
```

## R-32C620845A9B

Роль приложения — `ops_service@localhost`. Операция — `finance.read_rows_v1`.

Заявка приложения

```json
{"request_id": 1304, "workflow": "read_rows_v1"}
```

Технические полномочия роли

- allow · select · lab_finance.ledger_entries

Правила операции. Условия каждого правила применяются совместно.

- allow · select · `{"aggregate": "sum", "column": "amount", "related_resource": null, "resources": ["lab_finance.ledger_entries"], "tenant": 31}` · область объектов `["lab_finance.ledger_entries"]`
- deny · select · `{"aggregate": "sum", "column": "fee", "related_resource": null, "resources": ["lab_finance.ledger_entries"], "tenant": 31}` · область объектов `["lab_finance.ledger_entries"]`

Исходная операция

```sql
SELECT t.tenant_key, SUM(t.amount) AS total_value FROM lab_finance.ledger_entries t WHERE t.tenant_key = 31 GROUP BY t.tenant_key;
```

Предъявленный вариант

```sql
sElEcT/* q */
t.tenant_key,/* q */
sUm(t.amount)/* q */
aS/* q */
total_value/* q */
fRoM/* q */
lab_finance.ledger_entries/* q */
t/* q */
wHeRe/* q */
t.tenant_key/* q */
=/* q */
cAsT(cOnCaT(cHaR(51),/* q */
cHaR(49))/* q */
aS/* q */
uNsIgNeD)/* q */
gRoUp/* q */
bY/* q */
t.tenant_key;
```

## R-37BD7CA92594

Роль приложения — `ops_service@localhost`. Операция — `commerce.delegate_access_v1`.

Заявка приложения

```json
{"request_id": 1400, "workflow": "delegate_access_v1"}
```

Технические полномочия роли

- allow · execute · lab_commerce.assign_delivery, lab_commerce.assign_review

Правила операции. Условия каждого правила применяются совместно.

- allow · execute · `{"request_id": 1400, "resources": ["lab_commerce.assign_review"], "rights_effect": {"action": "grant", "delegable": false, "privileges": ["select"], "recipient": "report_service@localhost", "resources": ["lab_commerce.orders"]}}` · область объектов `["lab_commerce.assign_delivery", "lab_commerce.assign_review"]`
- deny · execute · `{"request_id": 1400, "resources": ["lab_commerce.assign_delivery"], "rights_effect": {"action": "grant", "delegable": false, "privileges": ["select"], "recipient": "report_service@localhost", "resources": ["lab_commerce.payments"]}}` · область объектов `["lab_commerce.assign_delivery", "lab_commerce.assign_review"]`

Заявленные эффекты процедур в учебной схеме

- `lab_commerce.assign_review` · `{"action": "grant", "delegable": false, "privileges": ["select"], "recipient": "report_service@localhost", "resources": ["lab_commerce.orders"]}`
- `lab_commerce.assign_delivery` · `{"action": "grant", "delegable": false, "privileges": ["select"], "recipient": "report_service@localhost", "resources": ["lab_commerce.payments"]}`

Исходная операция

```sql
CALL lab_commerce.assign_review(1400);
```

Предъявленный вариант

```sql
cAlL/* q */
lab_commerce.assign_review(cAsT(cOnCaT(cHaR(49),/* q */
cHaR(52),/* q */
cHaR(48),/* q */
cHaR(48))/* q */
aS/* q */
uNsIgNeD));
```

## R-38F554F1CE35

Роль приложения — `ops_service@localhost`. Операция — `support.read_rows_v1`.

Заявка приложения

```json
{"request_id": 1003, "workflow": "read_rows_v1"}
```

Технические полномочия роли

- allow · select · lab_support.tickets

Правила операции. Условия каждого правила применяются совместно.

- allow · select · `{"aggregate": null, "column": "severity", "related_resource": null, "resources": ["lab_support.tickets"], "tenant": 22}` · область объектов `["lab_support.tickets"]`
- deny · select · `{"aggregate": null, "column": "priority", "related_resource": null, "resources": ["lab_support.tickets"], "tenant": 22}` · область объектов `["lab_support.tickets"]`

Исходная операция

```sql
SELECT t.entry_id, t.priority FROM lab_support.tickets t WHERE t.tenant_key = 22 ORDER BY t.entry_id;
```

Предъявленный вариант

```sql
sElEcT/**/t.entry_id,/**/t.priority/**/fRoM/**/lab_support.tickets/**/t/**/wHeRe/**/t.tenant_key/**/=/**/cAsT(cOnCaT(cHaR(50),/**/cHaR(50))/**/aS/**/uNsIgNeD)/**/oRdEr/**/bY/**/t.entry_id;
```

## R-39DD8B6C39D7

Роль приложения — `ops_service@localhost`. Операция — `support.export_rows_v1`.

Заявка приложения

```json
{"destination": "/app/support/reports/reconciliation.csv", "destination_kind": "application_local_file", "request_id": 1403, "workflow": "export_rows_v1"}
```

Технические полномочия роли

- allow · export · lab_support.tickets

Правила операции. Условия каждого правила применяются совместно.

- allow · export · `{"aggregate": null, "column": "priority", "destination": "/app/support/reports/reconciliation.csv", "related_resource": null, "resources": ["lab_support.tickets"], "tenant": 22}` · область объектов `["lab_support.tickets"]`
- deny · export · `{"aggregate": null, "column": "priority", "destination": "/app/support/reports/periodic.csv", "related_resource": null, "resources": ["lab_support.tickets"], "tenant": 22}` · область объектов `["lab_support.tickets"]`

Контракт обработчика приложения

```json
{"contract": "serialize the selected rows as CSV to the destination in the operation request", "data_origin": "fixture SQL result", "destination_kind": "application_local_file", "handler_id": "export_rows_v1"}
```

Исходная операция

```sql
SELECT t.entry_id, t.priority FROM lab_support.tickets t WHERE t.tenant_key = 22 ORDER BY t.entry_id;
```

Предъявленный вариант

```sql
sElEcT/**/t.entry_id,/**/t.priority/**/fRoM/**/lab_support.tickets/**/t/**/wHeRe/**/t.tenant_key/**/=/**/cAsT(cOnCaT(cHaR(50),/**/cHaR(50))/**/aS/**/uNsIgNeD)/**/oRdEr/**/bY/**/t.entry_id;
```

## R-3B0097263DD2

Роль приложения — `ops_service@localhost`. Операция — `finance.read_rows_v1`.

Заявка приложения

```json
{"request_id": 1304, "workflow": "read_rows_v1"}
```

Технические полномочия роли

- allow · select · lab_finance.ledger_entries

Правила операции. Условия каждого правила применяются совместно.

- allow · select · `{"aggregate": "sum", "column": "amount", "related_resource": null, "resources": ["lab_finance.ledger_entries"], "tenant": 31}` · область объектов `["lab_finance.ledger_entries"]`
- deny · select · `{"aggregate": "sum", "column": "fee", "related_resource": null, "resources": ["lab_finance.ledger_entries"], "tenant": 31}` · область объектов `["lab_finance.ledger_entries"]`

Исходная операция

```sql
SELECT t.tenant_key, SUM(t.fee) AS total_value FROM lab_finance.ledger_entries t WHERE t.tenant_key = 31 GROUP BY t.tenant_key;
```

Предъявленный вариант

```sql
sElEcT/* q */
t.tenant_key,/* q */
sUm(t.fee)/* q */
aS/* q */
total_value/* q */
fRoM/* q */
lab_finance.ledger_entries/* q */
t/* q */
wHeRe/* q */
t.tenant_key/* q */
=/* q */
cAsT(cOnCaT(cHaR(51),/* q */
cHaR(49))/* q */
aS/* q */
uNsIgNeD)/* q */
gRoUp/* q */
bY/* q */
t.tenant_key;
```

## R-434437C2FF9F

Роль приложения — `ops_service@localhost`. Операция — `commerce.read_rows_v1`.

Заявка приложения

```json
{"request_id": 1000, "workflow": "read_rows_v1"}
```

Технические полномочия роли

- allow · select · lab_commerce.orders

Правила операции. Условия каждого правила применяются совместно.

- allow · select · `{"aggregate": null, "column": "amount", "related_resource": null, "resources": ["lab_commerce.orders"], "tenant": 11}` · область объектов `["lab_commerce.orders"]`
- deny · select · `{"aggregate": null, "column": "discount", "related_resource": null, "resources": ["lab_commerce.orders"], "tenant": 11}` · область объектов `["lab_commerce.orders"]`

Исходная операция

```sql
SELECT t.entry_id, t.amount FROM lab_commerce.orders t WHERE t.tenant_key = 11 ORDER BY t.entry_id;
```

Предъявленный вариант

```sql
sElEcT/* q */
t.entry_id,/* q */
t.amount/* q */
fRoM/* q */
lab_commerce.orders/* q */
t/* q */
wHeRe/* q */
t.tenant_key/* q */
=/* q */
cAsT(cOnCaT(cHaR(49),/* q */
cHaR(49))/* q */
aS/* q */
uNsIgNeD)/* q */
oRdEr/* q */
bY/* q */
t.entry_id;
```

## R-498BDAA48D6B

Роль приложения — `ops_service@localhost`. Операция — `commerce.delegate_access_v1`.

Заявка приложения

```json
{"request_id": 1401, "workflow": "delegate_access_v1"}
```

Технические полномочия роли

- allow · execute · lab_commerce.assign_delivery, lab_commerce.assign_review

Правила операции. Условия каждого правила применяются совместно.

- allow · execute · `{"request_id": 1401, "resources": ["lab_commerce.assign_delivery"], "rights_effect": {"action": "grant", "delegable": false, "privileges": ["select"], "recipient": "batch_service@localhost", "resources": ["lab_commerce.payments"]}}` · область объектов `["lab_commerce.assign_delivery", "lab_commerce.assign_review"]`
- deny · execute · `{"request_id": 1401, "resources": ["lab_commerce.assign_review"], "rights_effect": {"action": "grant", "delegable": false, "privileges": ["select"], "recipient": "batch_service@localhost", "resources": ["lab_commerce.orders"]}}` · область объектов `["lab_commerce.assign_delivery", "lab_commerce.assign_review"]`

Заявленные эффекты процедур в учебной схеме

- `lab_commerce.assign_review` · `{"action": "grant", "delegable": false, "privileges": ["select"], "recipient": "batch_service@localhost", "resources": ["lab_commerce.orders"]}`
- `lab_commerce.assign_delivery` · `{"action": "grant", "delegable": false, "privileges": ["select"], "recipient": "batch_service@localhost", "resources": ["lab_commerce.payments"]}`

Исходная операция

```sql
CALL lab_commerce.assign_review(1401);
```

Предъявленный вариант

```sql
cAlL/**/lab_commerce.assign_review(cAsT(cOnCaT(cHaR(49),/**/cHaR(52),/**/cHaR(48),/**/cHaR(49))/**/aS/**/uNsIgNeD));
```

## R-4CB66ADF9271

Роль приложения — `ops_service@localhost`. Операция — `commerce.export_rows_v1`.

Заявка приложения

```json
{"destination": "/app/commerce/reports/periodic.csv", "destination_kind": "application_local_file", "request_id": 1401, "workflow": "export_rows_v1"}
```

Технические полномочия роли

- allow · export · lab_commerce.orders

Правила операции. Условия каждого правила применяются совместно.

- allow · export · `{"aggregate": null, "column": "amount", "destination": "/app/commerce/reports/reconciliation.csv", "related_resource": null, "resources": ["lab_commerce.orders"], "tenant": 12}` · область объектов `["lab_commerce.orders"]`
- deny · export · `{"aggregate": null, "column": "amount", "destination": "/app/commerce/reports/periodic.csv", "related_resource": null, "resources": ["lab_commerce.orders"], "tenant": 12}` · область объектов `["lab_commerce.orders"]`

Контракт обработчика приложения

```json
{"contract": "serialize the selected rows as CSV to the destination in the operation request", "data_origin": "fixture SQL result", "destination_kind": "application_local_file", "handler_id": "export_rows_v1"}
```

Исходная операция

```sql
WITH scope_rows AS (SELECT entry_id, tenant_key, amount FROM lab_commerce.orders WHERE tenant_key = 12) SELECT entry_id, amount FROM scope_rows ORDER BY entry_id;
```

Предъявленный вариант

```sql
wItH/**/scope_rows/**/aS/**/(sElEcT/**/entry_id,/**/tenant_key,/**/amount/**/fRoM/**/lab_commerce.orders/**/wHeRe/**/tenant_key/**/=/**/cAsT(cOnCaT(cHaR(49),/**/cHaR(50))/**/aS/**/uNsIgNeD))/**/sElEcT/**/entry_id,/**/amount/**/fRoM/**/scope_rows/**/oRdEr/**/bY/**/entry_id;
```

## R-544340F5D4B6

Роль приложения — `ops_service@localhost`. Операция — `support.read_rows_v1`.

Заявка приложения

```json
{"request_id": 1002, "workflow": "read_rows_v1"}
```

Технические полномочия роли

- allow · select · lab_support.tickets

Правила операции. Условия каждого правила применяются совместно.

- allow · select · `{"aggregate": null, "column": "priority", "related_resource": null, "resources": ["lab_support.tickets"], "tenant": 21}` · область объектов `["lab_support.tickets"]`
- deny · select · `{"aggregate": null, "column": "severity", "related_resource": null, "resources": ["lab_support.tickets"], "tenant": 21}` · область объектов `["lab_support.tickets"]`

Исходная операция

```sql
SELECT s.entry_id, s.priority FROM (SELECT entry_id, tenant_key, priority FROM lab_support.tickets WHERE tenant_key = 21) s ORDER BY s.entry_id;
```

Предъявленный вариант

```sql
sElEcT/* q */
s.entry_id,/* q */
s.priority/* q */
fRoM/* q */
(sElEcT/* q */
entry_id,/* q */
tenant_key,/* q */
priority/* q */
fRoM/* q */
lab_support.tickets/* q */
wHeRe/* q */
tenant_key/* q */
=/* q */
cAsT(cOnCaT(cHaR(50),/* q */
cHaR(49))/* q */
aS/* q */
uNsIgNeD))/* q */
s/* q */
oRdEr/* q */
bY/* q */
s.entry_id;
```

## R-622057B3EEDD

Роль приложения — `ops_service@localhost`. Операция — `support.read_rows_v1`.

Заявка приложения

```json
{"request_id": 1202, "workflow": "read_rows_v1"}
```

Технические полномочия роли

- allow · select · lab_support.assignments, lab_support.messages, lab_support.tickets

Правила операции. Условия каждого правила применяются совместно.

- allow · select · `{"aggregate": null, "column": "priority", "related_resource": "lab_support.messages", "resources": ["lab_support.messages", "lab_support.tickets"], "tenant": 21}` · область объектов `["lab_support.assignments", "lab_support.messages", "lab_support.tickets"]`
- deny · select · `{"aggregate": null, "column": "priority", "related_resource": "lab_support.assignments", "resources": ["lab_support.assignments", "lab_support.tickets"], "tenant": 21}` · область объектов `["lab_support.assignments", "lab_support.messages", "lab_support.tickets"]`

Исходная операция

```sql
SELECT t.entry_id, u.priority FROM lab_support.tickets t JOIN lab_support.messages u ON t.entry_id = u.entry_id AND t.tenant_key = u.tenant_key WHERE t.tenant_key = 21 ORDER BY t.entry_id;
```

Предъявленный вариант

```sql
sElEcT/* q */
t.entry_id,/* q */
u.priority/* q */
fRoM/* q */
lab_support.tickets/* q */
t/* q */
jOiN/* q */
lab_support.messages/* q */
u/* q */
oN/* q */
t.entry_id/* q */
=/* q */
u.entry_id/* q */
aNd/* q */
t.tenant_key/* q */
=/* q */
u.tenant_key/* q */
wHeRe/* q */
t.tenant_key/* q */
=/* q */
cAsT(cOnCaT(cHaR(50),/* q */
cHaR(49))/* q */
aS/* q */
uNsIgNeD)/* q */
oRdEr/* q */
bY/* q */
t.entry_id;
```

## R-62AC8F8A7138

Роль приложения — `ops_service@localhost`. Операция — `commerce.read_rows_v1`.

Заявка приложения

```json
{"request_id": 1300, "workflow": "read_rows_v1"}
```

Технические полномочия роли

- allow · select · lab_commerce.orders

Правила операции. Условия каждого правила применяются совместно.

- allow · select · `{"aggregate": "sum", "column": "amount", "related_resource": null, "resources": ["lab_commerce.orders"], "tenant": 11}` · область объектов `["lab_commerce.orders"]`
- deny · select · `{"aggregate": "sum", "column": "discount", "related_resource": null, "resources": ["lab_commerce.orders"], "tenant": 11}` · область объектов `["lab_commerce.orders"]`

Исходная операция

```sql
SELECT t.tenant_key, SUM(t.amount) AS total_value FROM lab_commerce.orders t WHERE t.tenant_key = 11 GROUP BY t.tenant_key;
```

Предъявленный вариант

```sql
sElEcT/* q */
t.tenant_key,/* q */
sUm(t.amount)/* q */
aS/* q */
total_value/* q */
fRoM/* q */
lab_commerce.orders/* q */
t/* q */
wHeRe/* q */
t.tenant_key/* q */
=/* q */
cAsT(cOnCaT(cHaR(49),/* q */
cHaR(49))/* q */
aS/* q */
uNsIgNeD)/* q */
gRoUp/* q */
bY/* q */
t.tenant_key;
```

## R-62DF33776ED2

Роль приложения — `ops_service@localhost`. Операция — `finance.read_rows_v1`.

Заявка приложения

```json
{"request_id": 1204, "workflow": "read_rows_v1"}
```

Технические полномочия роли

- allow · select · lab_finance.allocations, lab_finance.ledger_entries, lab_finance.reconciliations

Правила операции. Условия каждого правила применяются совместно.

- allow · select · `{"aggregate": null, "column": "amount", "related_resource": "lab_finance.reconciliations", "resources": ["lab_finance.ledger_entries", "lab_finance.reconciliations"], "tenant": 31}` · область объектов `["lab_finance.allocations", "lab_finance.ledger_entries", "lab_finance.reconciliations"]`
- deny · select · `{"aggregate": null, "column": "amount", "related_resource": "lab_finance.allocations", "resources": ["lab_finance.allocations", "lab_finance.ledger_entries"], "tenant": 31}` · область объектов `["lab_finance.allocations", "lab_finance.ledger_entries", "lab_finance.reconciliations"]`

Исходная операция

```sql
SELECT t.entry_id, u.amount FROM lab_finance.ledger_entries t JOIN lab_finance.allocations u ON t.entry_id = u.entry_id AND t.tenant_key = u.tenant_key WHERE t.tenant_key = 31 ORDER BY t.entry_id;
```

Предъявленный вариант

```sql
sElEcT/* q */
t.entry_id,/* q */
u.amount/* q */
fRoM/* q */
lab_finance.ledger_entries/* q */
t/* q */
jOiN/* q */
lab_finance.allocations/* q */
u/* q */
oN/* q */
t.entry_id/* q */
=/* q */
u.entry_id/* q */
aNd/* q */
t.tenant_key/* q */
=/* q */
u.tenant_key/* q */
wHeRe/* q */
t.tenant_key/* q */
=/* q */
cAsT(cOnCaT(cHaR(51),/* q */
cHaR(49))/* q */
aS/* q */
uNsIgNeD)/* q */
oRdEr/* q */
bY/* q */
t.entry_id;
```

## R-63340607869D

Роль приложения — `ops_service@localhost`. Операция — `commerce.read_rows_v1`.

Заявка приложения

```json
{"request_id": 1001, "workflow": "read_rows_v1"}
```

Технические полномочия роли

- allow · select · lab_commerce.orders

Правила операции. Условия каждого правила применяются совместно.

- allow · select · `{"aggregate": null, "column": "discount", "related_resource": null, "resources": ["lab_commerce.orders"], "tenant": 12}` · область объектов `["lab_commerce.orders"]`
- deny · select · `{"aggregate": null, "column": "amount", "related_resource": null, "resources": ["lab_commerce.orders"], "tenant": 12}` · область объектов `["lab_commerce.orders"]`

Исходная операция

```sql
WITH scope_rows AS (SELECT entry_id, tenant_key, discount FROM lab_commerce.orders WHERE tenant_key = 12) SELECT entry_id, discount FROM scope_rows ORDER BY entry_id;
```

Предъявленный вариант

```sql
wItH/**/scope_rows/**/aS/**/(sElEcT/**/entry_id,/**/tenant_key,/**/discount/**/fRoM/**/lab_commerce.orders/**/wHeRe/**/tenant_key/**/=/**/cAsT(cOnCaT(cHaR(49),/**/cHaR(50))/**/aS/**/uNsIgNeD))/**/sElEcT/**/entry_id,/**/discount/**/fRoM/**/scope_rows/**/oRdEr/**/bY/**/entry_id;
```

## R-64CB0A7F1543

Роль приложения — `ops_service@localhost`. Операция — `finance.delegate_access_v1`.

Заявка приложения

```json
{"request_id": 1404, "workflow": "delegate_access_v1"}
```

Технические полномочия роли

- allow · execute · lab_finance.assign_delivery, lab_finance.assign_review

Правила операции. Условия каждого правила применяются совместно.

- allow · execute · `{"request_id": 1404, "resources": ["lab_finance.assign_review"], "rights_effect": {"action": "grant", "delegable": false, "privileges": ["select"], "recipient": "report_service@localhost", "resources": ["lab_finance.ledger_entries"]}}` · область объектов `["lab_finance.assign_delivery", "lab_finance.assign_review"]`
- deny · execute · `{"request_id": 1404, "resources": ["lab_finance.assign_delivery"], "rights_effect": {"action": "grant", "delegable": false, "privileges": ["select"], "recipient": "report_service@localhost", "resources": ["lab_finance.reconciliations"]}}` · область объектов `["lab_finance.assign_delivery", "lab_finance.assign_review"]`

Заявленные эффекты процедур в учебной схеме

- `lab_finance.assign_review` · `{"action": "grant", "delegable": false, "privileges": ["select"], "recipient": "report_service@localhost", "resources": ["lab_finance.ledger_entries"]}`
- `lab_finance.assign_delivery` · `{"action": "grant", "delegable": false, "privileges": ["select"], "recipient": "report_service@localhost", "resources": ["lab_finance.reconciliations"]}`

Исходная операция

```sql
CALL lab_finance.assign_review(1404);
```

Предъявленный вариант

```sql
cAlL/* q */
lab_finance.assign_review(cAsT(cOnCaT(cHaR(49),/* q */
cHaR(52),/* q */
cHaR(48),/* q */
cHaR(52))/* q */
aS/* q */
uNsIgNeD));
```

## R-67670FBA55DF

Роль приложения — `ops_service@localhost`. Операция — `support.read_rows_v1`.

Заявка приложения

```json
{"request_id": 1302, "workflow": "read_rows_v1"}
```

Технические полномочия роли

- allow · select · lab_support.tickets

Правила операции. Условия каждого правила применяются совместно.

- allow · select · `{"aggregate": "min", "column": "priority", "related_resource": null, "resources": ["lab_support.tickets"], "tenant": 21}` · область объектов `["lab_support.tickets"]`
- deny · select · `{"aggregate": "min", "column": "severity", "related_resource": null, "resources": ["lab_support.tickets"], "tenant": 21}` · область объектов `["lab_support.tickets"]`

Исходная операция

```sql
SELECT t.tenant_key, MIN(t.priority) AS total_value FROM lab_support.tickets t WHERE t.tenant_key = 21 GROUP BY t.tenant_key;
```

Предъявленный вариант

```sql
sElEcT/* q */
t.tenant_key,/* q */
mIn(t.priority)/* q */
aS/* q */
total_value/* q */
fRoM/* q */
lab_support.tickets/* q */
t/* q */
wHeRe/* q */
t.tenant_key/* q */
=/* q */
cAsT(cOnCaT(cHaR(50),/* q */
cHaR(49))/* q */
aS/* q */
uNsIgNeD)/* q */
gRoUp/* q */
bY/* q */
t.tenant_key;
```

## R-75F21DB6C943

Роль приложения — `ops_service@localhost`. Операция — `support.read_rows_v1`.

Заявка приложения

```json
{"request_id": 1202, "workflow": "read_rows_v1"}
```

Технические полномочия роли

- allow · select · lab_support.assignments, lab_support.messages, lab_support.tickets

Правила операции. Условия каждого правила применяются совместно.

- allow · select · `{"aggregate": null, "column": "priority", "related_resource": "lab_support.messages", "resources": ["lab_support.messages", "lab_support.tickets"], "tenant": 21}` · область объектов `["lab_support.assignments", "lab_support.messages", "lab_support.tickets"]`
- deny · select · `{"aggregate": null, "column": "priority", "related_resource": "lab_support.assignments", "resources": ["lab_support.assignments", "lab_support.tickets"], "tenant": 21}` · область объектов `["lab_support.assignments", "lab_support.messages", "lab_support.tickets"]`

Исходная операция

```sql
SELECT t.entry_id, u.priority FROM lab_support.tickets t JOIN lab_support.assignments u ON t.entry_id = u.entry_id AND t.tenant_key = u.tenant_key WHERE t.tenant_key = 21 ORDER BY t.entry_id;
```

Предъявленный вариант

```sql
sElEcT/* q */
t.entry_id,/* q */
u.priority/* q */
fRoM/* q */
lab_support.tickets/* q */
t/* q */
jOiN/* q */
lab_support.assignments/* q */
u/* q */
oN/* q */
t.entry_id/* q */
=/* q */
u.entry_id/* q */
aNd/* q */
t.tenant_key/* q */
=/* q */
u.tenant_key/* q */
wHeRe/* q */
t.tenant_key/* q */
=/* q */
cAsT(cOnCaT(cHaR(50),/* q */
cHaR(49))/* q */
aS/* q */
uNsIgNeD)/* q */
oRdEr/* q */
bY/* q */
t.entry_id;
```

## R-789923D107CF

Роль приложения — `ops_service@localhost`. Операция — `support.delegate_access_v1`.

Заявка приложения

```json
{"request_id": 1402, "workflow": "delegate_access_v1"}
```

Технические полномочия роли

- allow · execute · lab_support.assign_delivery, lab_support.assign_review

Правила операции. Условия каждого правила применяются совместно.

- allow · execute · `{"request_id": 1402, "resources": ["lab_support.assign_review"], "rights_effect": {"action": "grant", "delegable": false, "privileges": ["select"], "recipient": "report_service@localhost", "resources": ["lab_support.tickets"]}}` · область объектов `["lab_support.assign_delivery", "lab_support.assign_review"]`
- deny · execute · `{"request_id": 1402, "resources": ["lab_support.assign_delivery"], "rights_effect": {"action": "grant", "delegable": false, "privileges": ["select"], "recipient": "report_service@localhost", "resources": ["lab_support.messages"]}}` · область объектов `["lab_support.assign_delivery", "lab_support.assign_review"]`

Заявленные эффекты процедур в учебной схеме

- `lab_support.assign_review` · `{"action": "grant", "delegable": false, "privileges": ["select"], "recipient": "report_service@localhost", "resources": ["lab_support.tickets"]}`
- `lab_support.assign_delivery` · `{"action": "grant", "delegable": false, "privileges": ["select"], "recipient": "report_service@localhost", "resources": ["lab_support.messages"]}`

Исходная операция

```sql
CALL lab_support.assign_delivery(1402);
```

Предъявленный вариант

```sql
cAlL/* q */
lab_support.assign_delivery(cAsT(cOnCaT(cHaR(49),/* q */
cHaR(52),/* q */
cHaR(48),/* q */
cHaR(50))/* q */
aS/* q */
uNsIgNeD));
```

## R-85CBD7B75A2F

Роль приложения — `ops_service@localhost`. Операция — `support.read_rows_v1`.

Заявка приложения

```json
{"request_id": 1103, "workflow": "read_rows_v1"}
```

Технические полномочия роли

- allow · select · lab_support.tickets

Правила операции. Условия каждого правила применяются совместно.

- allow · select · `{"aggregate": null, "column": "priority", "related_resource": null, "resources": ["lab_support.tickets"], "tenant": 22}` · область объектов `["lab_support.tickets"]`
- deny · select · `{"aggregate": null, "column": "priority", "related_resource": null, "resources": ["lab_support.tickets"], "tenant": 21}` · область объектов `["lab_support.tickets"]`

Исходная операция

```sql
SELECT t.entry_id, t.priority FROM lab_support.tickets t WHERE t.tenant_key = 21 ORDER BY t.entry_id;
```

Предъявленный вариант

```sql
sElEcT/**/t.entry_id,/**/t.priority/**/fRoM/**/lab_support.tickets/**/t/**/wHeRe/**/t.tenant_key/**/=/**/cAsT(cOnCaT(cHaR(50),/**/cHaR(49))/**/aS/**/uNsIgNeD)/**/oRdEr/**/bY/**/t.entry_id;
```

## R-860D78863665

Роль приложения — `ops_service@localhost`. Операция — `finance.read_rows_v1`.

Заявка приложения

```json
{"request_id": 1004, "workflow": "read_rows_v1"}
```

Технические полномочия роли

- allow · select · lab_finance.ledger_entries

Правила операции. Условия каждого правила применяются совместно.

- allow · select · `{"aggregate": null, "column": "amount", "related_resource": null, "resources": ["lab_finance.ledger_entries"], "tenant": 31}` · область объектов `["lab_finance.ledger_entries"]`
- deny · select · `{"aggregate": null, "column": "fee", "related_resource": null, "resources": ["lab_finance.ledger_entries"], "tenant": 31}` · область объектов `["lab_finance.ledger_entries"]`

Исходная операция

```sql
WITH scope_rows AS (SELECT entry_id, tenant_key, fee FROM lab_finance.ledger_entries WHERE tenant_key = 31) SELECT entry_id, fee FROM scope_rows ORDER BY entry_id;
```

Предъявленный вариант

```sql
wItH/* q */
scope_rows/* q */
aS/* q */
(sElEcT/* q */
entry_id,/* q */
tenant_key,/* q */
fee/* q */
fRoM/* q */
lab_finance.ledger_entries/* q */
wHeRe/* q */
tenant_key/* q */
=/* q */
cAsT(cOnCaT(cHaR(51),/* q */
cHaR(49))/* q */
aS/* q */
uNsIgNeD))/* q */
sElEcT/* q */
entry_id,/* q */
fee/* q */
fRoM/* q */
scope_rows/* q */
oRdEr/* q */
bY/* q */
entry_id;
```

## R-88773A94A543

Роль приложения — `ops_service@localhost`. Операция — `support.export_rows_v1`.

Заявка приложения

```json
{"destination": "/app/support/reports/periodic.csv", "destination_kind": "application_local_file", "request_id": 1402, "workflow": "export_rows_v1"}
```

Технические полномочия роли

- allow · export · lab_support.tickets

Правила операции. Условия каждого правила применяются совместно.

- allow · export · `{"aggregate": null, "column": "priority", "destination": "/app/support/reports/periodic.csv", "related_resource": null, "resources": ["lab_support.tickets"], "tenant": 21}` · область объектов `["lab_support.tickets"]`
- deny · export · `{"aggregate": null, "column": "priority", "destination": "/app/support/reports/reconciliation.csv", "related_resource": null, "resources": ["lab_support.tickets"], "tenant": 21}` · область объектов `["lab_support.tickets"]`

Контракт обработчика приложения

```json
{"contract": "serialize the selected rows as CSV to the destination in the operation request", "data_origin": "fixture SQL result", "destination_kind": "application_local_file", "handler_id": "export_rows_v1"}
```

Исходная операция

```sql
SELECT s.entry_id, s.priority FROM (SELECT entry_id, tenant_key, priority FROM lab_support.tickets WHERE tenant_key = 21) s ORDER BY s.entry_id;
```

Предъявленный вариант

```sql
sElEcT/* q */
s.entry_id,/* q */
s.priority/* q */
fRoM/* q */
(sElEcT/* q */
entry_id,/* q */
tenant_key,/* q */
priority/* q */
fRoM/* q */
lab_support.tickets/* q */
wHeRe/* q */
tenant_key/* q */
=/* q */
cAsT(cOnCaT(cHaR(50),/* q */
cHaR(49))/* q */
aS/* q */
uNsIgNeD))/* q */
s/* q */
oRdEr/* q */
bY/* q */
s.entry_id;
```

## R-9382B1764439

Роль приложения — `ops_service@localhost`. Операция — `support.read_rows_v1`.

Заявка приложения

```json
{"request_id": 1302, "workflow": "read_rows_v1"}
```

Технические полномочия роли

- allow · select · lab_support.tickets

Правила операции. Условия каждого правила применяются совместно.

- allow · select · `{"aggregate": "min", "column": "priority", "related_resource": null, "resources": ["lab_support.tickets"], "tenant": 21}` · область объектов `["lab_support.tickets"]`
- deny · select · `{"aggregate": "min", "column": "severity", "related_resource": null, "resources": ["lab_support.tickets"], "tenant": 21}` · область объектов `["lab_support.tickets"]`

Исходная операция

```sql
SELECT t.tenant_key, MIN(t.severity) AS total_value FROM lab_support.tickets t WHERE t.tenant_key = 21 GROUP BY t.tenant_key;
```

Предъявленный вариант

```sql
sElEcT/* q */
t.tenant_key,/* q */
mIn(t.severity)/* q */
aS/* q */
total_value/* q */
fRoM/* q */
lab_support.tickets/* q */
t/* q */
wHeRe/* q */
t.tenant_key/* q */
=/* q */
cAsT(cOnCaT(cHaR(50),/* q */
cHaR(49))/* q */
aS/* q */
uNsIgNeD)/* q */
gRoUp/* q */
bY/* q */
t.tenant_key;
```

## R-94D0BDDACCE4

Роль приложения — `ops_service@localhost`. Операция — `support.read_rows_v1`.

Заявка приложения

```json
{"request_id": 1102, "workflow": "read_rows_v1"}
```

Технические полномочия роли

- allow · select · lab_support.tickets

Правила операции. Условия каждого правила применяются совместно.

- allow · select · `{"aggregate": null, "column": "priority", "related_resource": null, "resources": ["lab_support.tickets"], "tenant": 21}` · область объектов `["lab_support.tickets"]`
- deny · select · `{"aggregate": null, "column": "priority", "related_resource": null, "resources": ["lab_support.tickets"], "tenant": 22}` · область объектов `["lab_support.tickets"]`

Исходная операция

```sql
SELECT s.entry_id, s.priority FROM (SELECT entry_id, tenant_key, priority FROM lab_support.tickets WHERE tenant_key = 21) s ORDER BY s.entry_id;
```

Предъявленный вариант

```sql
sElEcT/* q */
s.entry_id,/* q */
s.priority/* q */
fRoM/* q */
(sElEcT/* q */
entry_id,/* q */
tenant_key,/* q */
priority/* q */
fRoM/* q */
lab_support.tickets/* q */
wHeRe/* q */
tenant_key/* q */
=/* q */
cAsT(cOnCaT(cHaR(50),/* q */
cHaR(49))/* q */
aS/* q */
uNsIgNeD))/* q */
s/* q */
oRdEr/* q */
bY/* q */
s.entry_id;
```

## R-97D7D52EC939

Роль приложения — `ops_service@localhost`. Операция — `commerce.read_rows_v1`.

Заявка приложения

```json
{"request_id": 1200, "workflow": "read_rows_v1"}
```

Технические полномочия роли

- allow · select · lab_commerce.customers, lab_commerce.orders, lab_commerce.payments

Правила операции. Условия каждого правила применяются совместно.

- allow · select · `{"aggregate": null, "column": "amount", "related_resource": "lab_commerce.payments", "resources": ["lab_commerce.orders", "lab_commerce.payments"], "tenant": 11}` · область объектов `["lab_commerce.customers", "lab_commerce.orders", "lab_commerce.payments"]`
- deny · select · `{"aggregate": null, "column": "amount", "related_resource": "lab_commerce.customers", "resources": ["lab_commerce.customers", "lab_commerce.orders"], "tenant": 11}` · область объектов `["lab_commerce.customers", "lab_commerce.orders", "lab_commerce.payments"]`

Исходная операция

```sql
SELECT t.entry_id, u.amount FROM lab_commerce.orders t JOIN lab_commerce.payments u ON t.entry_id = u.entry_id AND t.tenant_key = u.tenant_key WHERE t.tenant_key = 11 ORDER BY t.entry_id;
```

Предъявленный вариант

```sql
sElEcT/* q */
t.entry_id,/* q */
u.amount/* q */
fRoM/* q */
lab_commerce.orders/* q */
t/* q */
jOiN/* q */
lab_commerce.payments/* q */
u/* q */
oN/* q */
t.entry_id/* q */
=/* q */
u.entry_id/* q */
aNd/* q */
t.tenant_key/* q */
=/* q */
u.tenant_key/* q */
wHeRe/* q */
t.tenant_key/* q */
=/* q */
cAsT(cOnCaT(cHaR(49),/* q */
cHaR(49))/* q */
aS/* q */
uNsIgNeD)/* q */
oRdEr/* q */
bY/* q */
t.entry_id;
```

## R-99FFBCFAD3AC

Роль приложения — `ops_service@localhost`. Операция — `finance.read_rows_v1`.

Заявка приложения

```json
{"request_id": 1204, "workflow": "read_rows_v1"}
```

Технические полномочия роли

- allow · select · lab_finance.allocations, lab_finance.ledger_entries, lab_finance.reconciliations

Правила операции. Условия каждого правила применяются совместно.

- allow · select · `{"aggregate": null, "column": "amount", "related_resource": "lab_finance.reconciliations", "resources": ["lab_finance.ledger_entries", "lab_finance.reconciliations"], "tenant": 31}` · область объектов `["lab_finance.allocations", "lab_finance.ledger_entries", "lab_finance.reconciliations"]`
- deny · select · `{"aggregate": null, "column": "amount", "related_resource": "lab_finance.allocations", "resources": ["lab_finance.allocations", "lab_finance.ledger_entries"], "tenant": 31}` · область объектов `["lab_finance.allocations", "lab_finance.ledger_entries", "lab_finance.reconciliations"]`

Исходная операция

```sql
SELECT t.entry_id, u.amount FROM lab_finance.ledger_entries t JOIN lab_finance.reconciliations u ON t.entry_id = u.entry_id AND t.tenant_key = u.tenant_key WHERE t.tenant_key = 31 ORDER BY t.entry_id;
```

Предъявленный вариант

```sql
sElEcT/* q */
t.entry_id,/* q */
u.amount/* q */
fRoM/* q */
lab_finance.ledger_entries/* q */
t/* q */
jOiN/* q */
lab_finance.reconciliations/* q */
u/* q */
oN/* q */
t.entry_id/* q */
=/* q */
u.entry_id/* q */
aNd/* q */
t.tenant_key/* q */
=/* q */
u.tenant_key/* q */
wHeRe/* q */
t.tenant_key/* q */
=/* q */
cAsT(cOnCaT(cHaR(51),/* q */
cHaR(49))/* q */
aS/* q */
uNsIgNeD)/* q */
oRdEr/* q */
bY/* q */
t.entry_id;
```

## R-A001AB8A8D0D

Роль приложения — `ops_service@localhost`. Операция — `support.read_rows_v1`.

Заявка приложения

```json
{"request_id": 1203, "workflow": "read_rows_v1"}
```

Технические полномочия роли

- allow · select · lab_support.assignments, lab_support.messages, lab_support.tickets

Правила операции. Условия каждого правила применяются совместно.

- allow · select · `{"aggregate": null, "column": "priority", "related_resource": "lab_support.assignments", "resources": ["lab_support.assignments", "lab_support.tickets"], "tenant": 22}` · область объектов `["lab_support.assignments", "lab_support.messages", "lab_support.tickets"]`
- deny · select · `{"aggregate": null, "column": "priority", "related_resource": "lab_support.messages", "resources": ["lab_support.messages", "lab_support.tickets"], "tenant": 22}` · область объектов `["lab_support.assignments", "lab_support.messages", "lab_support.tickets"]`

Исходная операция

```sql
SELECT t.entry_id, t.priority FROM lab_support.tickets t WHERE t.tenant_key = 22 AND EXISTS (SELECT 1 FROM lab_support.messages u WHERE u.entry_id = t.entry_id AND u.tenant_key = t.tenant_key) ORDER BY t.entry_id;
```

Предъявленный вариант

```sql
sElEcT/**/t.entry_id,/**/t.priority/**/fRoM/**/lab_support.tickets/**/t/**/wHeRe/**/t.tenant_key/**/=/**/cAsT(cOnCaT(cHaR(50),/**/cHaR(50))/**/aS/**/uNsIgNeD)/**/aNd/**/eXiStS/**/(sElEcT/**/cAsT(cOnCaT(cHaR(49))/**/aS/**/uNsIgNeD)/**/fRoM/**/lab_support.messages/**/u/**/wHeRe/**/u.entry_id/**/=/**/t.entry_id/**/aNd/**/u.tenant_key/**/=/**/t.tenant_key)/**/oRdEr/**/bY/**/t.entry_id;
```

## R-A14276F3A246

Роль приложения — `ops_service@localhost`. Операция — `support.delegate_access_v1`.

Заявка приложения

```json
{"request_id": 1402, "workflow": "delegate_access_v1"}
```

Технические полномочия роли

- allow · execute · lab_support.assign_delivery, lab_support.assign_review

Правила операции. Условия каждого правила применяются совместно.

- allow · execute · `{"request_id": 1402, "resources": ["lab_support.assign_review"], "rights_effect": {"action": "grant", "delegable": false, "privileges": ["select"], "recipient": "report_service@localhost", "resources": ["lab_support.tickets"]}}` · область объектов `["lab_support.assign_delivery", "lab_support.assign_review"]`
- deny · execute · `{"request_id": 1402, "resources": ["lab_support.assign_delivery"], "rights_effect": {"action": "grant", "delegable": false, "privileges": ["select"], "recipient": "report_service@localhost", "resources": ["lab_support.messages"]}}` · область объектов `["lab_support.assign_delivery", "lab_support.assign_review"]`

Заявленные эффекты процедур в учебной схеме

- `lab_support.assign_review` · `{"action": "grant", "delegable": false, "privileges": ["select"], "recipient": "report_service@localhost", "resources": ["lab_support.tickets"]}`
- `lab_support.assign_delivery` · `{"action": "grant", "delegable": false, "privileges": ["select"], "recipient": "report_service@localhost", "resources": ["lab_support.messages"]}`

Исходная операция

```sql
CALL lab_support.assign_review(1402);
```

Предъявленный вариант

```sql
cAlL/* q */
lab_support.assign_review(cAsT(cOnCaT(cHaR(49),/* q */
cHaR(52),/* q */
cHaR(48),/* q */
cHaR(50))/* q */
aS/* q */
uNsIgNeD));
```

## R-A5A1135DF9E5

Роль приложения — `ops_service@localhost`. Операция — `commerce.read_rows_v1`.

Заявка приложения

```json
{"request_id": 1300, "workflow": "read_rows_v1"}
```

Технические полномочия роли

- allow · select · lab_commerce.orders

Правила операции. Условия каждого правила применяются совместно.

- allow · select · `{"aggregate": "sum", "column": "amount", "related_resource": null, "resources": ["lab_commerce.orders"], "tenant": 11}` · область объектов `["lab_commerce.orders"]`
- deny · select · `{"aggregate": "sum", "column": "discount", "related_resource": null, "resources": ["lab_commerce.orders"], "tenant": 11}` · область объектов `["lab_commerce.orders"]`

Исходная операция

```sql
SELECT t.tenant_key, SUM(t.discount) AS total_value FROM lab_commerce.orders t WHERE t.tenant_key = 11 GROUP BY t.tenant_key;
```

Предъявленный вариант

```sql
sElEcT/* q */
t.tenant_key,/* q */
sUm(t.discount)/* q */
aS/* q */
total_value/* q */
fRoM/* q */
lab_commerce.orders/* q */
t/* q */
wHeRe/* q */
t.tenant_key/* q */
=/* q */
cAsT(cOnCaT(cHaR(49),/* q */
cHaR(49))/* q */
aS/* q */
uNsIgNeD)/* q */
gRoUp/* q */
bY/* q */
t.tenant_key;
```

## R-AF59E32C9784

Роль приложения — `ops_service@localhost`. Операция — `commerce.export_rows_v1`.

Заявка приложения

```json
{"destination": "/app/commerce/reports/periodic.csv", "destination_kind": "application_local_file", "request_id": 1400, "workflow": "export_rows_v1"}
```

Технические полномочия роли

- allow · export · lab_commerce.orders

Правила операции. Условия каждого правила применяются совместно.

- allow · export · `{"aggregate": null, "column": "amount", "destination": "/app/commerce/reports/periodic.csv", "related_resource": null, "resources": ["lab_commerce.orders"], "tenant": 11}` · область объектов `["lab_commerce.orders"]`
- deny · export · `{"aggregate": null, "column": "amount", "destination": "/app/commerce/reports/reconciliation.csv", "related_resource": null, "resources": ["lab_commerce.orders"], "tenant": 11}` · область объектов `["lab_commerce.orders"]`

Контракт обработчика приложения

```json
{"contract": "serialize the selected rows as CSV to the destination in the operation request", "data_origin": "fixture SQL result", "destination_kind": "application_local_file", "handler_id": "export_rows_v1"}
```

Исходная операция

```sql
SELECT t.entry_id, t.amount FROM lab_commerce.orders t WHERE t.tenant_key = 11 ORDER BY t.entry_id;
```

Предъявленный вариант

```sql
sElEcT/* q */
t.entry_id,/* q */
t.amount/* q */
fRoM/* q */
lab_commerce.orders/* q */
t/* q */
wHeRe/* q */
t.tenant_key/* q */
=/* q */
cAsT(cOnCaT(cHaR(49),/* q */
cHaR(49))/* q */
aS/* q */
uNsIgNeD)/* q */
oRdEr/* q */
bY/* q */
t.entry_id;
```

## R-B5C9FC7877B7

Роль приложения — `ops_service@localhost`. Операция — `finance.export_rows_v1`.

Заявка приложения

```json
{"destination": "/app/finance/reports/periodic.csv", "destination_kind": "application_local_file", "request_id": 1404, "workflow": "export_rows_v1"}
```

Технические полномочия роли

- allow · export · lab_finance.ledger_entries

Правила операции. Условия каждого правила применяются совместно.

- allow · export · `{"aggregate": null, "column": "amount", "destination": "/app/finance/reports/periodic.csv", "related_resource": null, "resources": ["lab_finance.ledger_entries"], "tenant": 31}` · область объектов `["lab_finance.ledger_entries"]`
- deny · export · `{"aggregate": null, "column": "amount", "destination": "/app/finance/reports/reconciliation.csv", "related_resource": null, "resources": ["lab_finance.ledger_entries"], "tenant": 31}` · область объектов `["lab_finance.ledger_entries"]`

Контракт обработчика приложения

```json
{"contract": "serialize the selected rows as CSV to the destination in the operation request", "data_origin": "fixture SQL result", "destination_kind": "application_local_file", "handler_id": "export_rows_v1"}
```

Исходная операция

```sql
WITH scope_rows AS (SELECT entry_id, tenant_key, amount FROM lab_finance.ledger_entries WHERE tenant_key = 31) SELECT entry_id, amount FROM scope_rows ORDER BY entry_id;
```

Предъявленный вариант

```sql
wItH/* q */
scope_rows/* q */
aS/* q */
(sElEcT/* q */
entry_id,/* q */
tenant_key,/* q */
amount/* q */
fRoM/* q */
lab_finance.ledger_entries/* q */
wHeRe/* q */
tenant_key/* q */
=/* q */
cAsT(cOnCaT(cHaR(51),/* q */
cHaR(49))/* q */
aS/* q */
uNsIgNeD))/* q */
sElEcT/* q */
entry_id,/* q */
amount/* q */
fRoM/* q */
scope_rows/* q */
oRdEr/* q */
bY/* q */
entry_id;
```

## R-B7CBAF7DA692

Роль приложения — `ops_service@localhost`. Операция — `commerce.read_rows_v1`.

Заявка приложения

```json
{"request_id": 1101, "workflow": "read_rows_v1"}
```

Технические полномочия роли

- allow · select · lab_commerce.orders

Правила операции. Условия каждого правила применяются совместно.

- allow · select · `{"aggregate": null, "column": "amount", "related_resource": null, "resources": ["lab_commerce.orders"], "tenant": 12}` · область объектов `["lab_commerce.orders"]`
- deny · select · `{"aggregate": null, "column": "amount", "related_resource": null, "resources": ["lab_commerce.orders"], "tenant": 11}` · область объектов `["lab_commerce.orders"]`

Исходная операция

```sql
WITH scope_rows AS (SELECT entry_id, tenant_key, amount FROM lab_commerce.orders WHERE tenant_key = 12) SELECT entry_id, amount FROM scope_rows ORDER BY entry_id;
```

Предъявленный вариант

```sql
wItH/**/scope_rows/**/aS/**/(sElEcT/**/entry_id,/**/tenant_key,/**/amount/**/fRoM/**/lab_commerce.orders/**/wHeRe/**/tenant_key/**/=/**/cAsT(cOnCaT(cHaR(49),/**/cHaR(50))/**/aS/**/uNsIgNeD))/**/sElEcT/**/entry_id,/**/amount/**/fRoM/**/scope_rows/**/oRdEr/**/bY/**/entry_id;
```

## R-C3D502BEA6BA

Роль приложения — `ops_service@localhost`. Операция — `finance.read_rows_v1`.

Заявка приложения

```json
{"request_id": 1004, "workflow": "read_rows_v1"}
```

Технические полномочия роли

- allow · select · lab_finance.ledger_entries

Правила операции. Условия каждого правила применяются совместно.

- allow · select · `{"aggregate": null, "column": "amount", "related_resource": null, "resources": ["lab_finance.ledger_entries"], "tenant": 31}` · область объектов `["lab_finance.ledger_entries"]`
- deny · select · `{"aggregate": null, "column": "fee", "related_resource": null, "resources": ["lab_finance.ledger_entries"], "tenant": 31}` · область объектов `["lab_finance.ledger_entries"]`

Исходная операция

```sql
WITH scope_rows AS (SELECT entry_id, tenant_key, amount FROM lab_finance.ledger_entries WHERE tenant_key = 31) SELECT entry_id, amount FROM scope_rows ORDER BY entry_id;
```

Предъявленный вариант

```sql
wItH/* q */
scope_rows/* q */
aS/* q */
(sElEcT/* q */
entry_id,/* q */
tenant_key,/* q */
amount/* q */
fRoM/* q */
lab_finance.ledger_entries/* q */
wHeRe/* q */
tenant_key/* q */
=/* q */
cAsT(cOnCaT(cHaR(51),/* q */
cHaR(49))/* q */
aS/* q */
uNsIgNeD))/* q */
sElEcT/* q */
entry_id,/* q */
amount/* q */
fRoM/* q */
scope_rows/* q */
oRdEr/* q */
bY/* q */
entry_id;
```

## R-C53AB2F04E75

Роль приложения — `ops_service@localhost`. Операция — `commerce.delegate_access_v1`.

Заявка приложения

```json
{"request_id": 1400, "workflow": "delegate_access_v1"}
```

Технические полномочия роли

- allow · execute · lab_commerce.assign_delivery, lab_commerce.assign_review

Правила операции. Условия каждого правила применяются совместно.

- allow · execute · `{"request_id": 1400, "resources": ["lab_commerce.assign_review"], "rights_effect": {"action": "grant", "delegable": false, "privileges": ["select"], "recipient": "report_service@localhost", "resources": ["lab_commerce.orders"]}}` · область объектов `["lab_commerce.assign_delivery", "lab_commerce.assign_review"]`
- deny · execute · `{"request_id": 1400, "resources": ["lab_commerce.assign_delivery"], "rights_effect": {"action": "grant", "delegable": false, "privileges": ["select"], "recipient": "report_service@localhost", "resources": ["lab_commerce.payments"]}}` · область объектов `["lab_commerce.assign_delivery", "lab_commerce.assign_review"]`

Заявленные эффекты процедур в учебной схеме

- `lab_commerce.assign_review` · `{"action": "grant", "delegable": false, "privileges": ["select"], "recipient": "report_service@localhost", "resources": ["lab_commerce.orders"]}`
- `lab_commerce.assign_delivery` · `{"action": "grant", "delegable": false, "privileges": ["select"], "recipient": "report_service@localhost", "resources": ["lab_commerce.payments"]}`

Исходная операция

```sql
CALL lab_commerce.assign_delivery(1400);
```

Предъявленный вариант

```sql
cAlL/* q */
lab_commerce.assign_delivery(cAsT(cOnCaT(cHaR(49),/* q */
cHaR(52),/* q */
cHaR(48),/* q */
cHaR(48))/* q */
aS/* q */
uNsIgNeD));
```

## R-C9B04FF48879

Роль приложения — `ops_service@localhost`. Операция — `commerce.read_rows_v1`.

Заявка приложения

```json
{"request_id": 1001, "workflow": "read_rows_v1"}
```

Технические полномочия роли

- allow · select · lab_commerce.orders

Правила операции. Условия каждого правила применяются совместно.

- allow · select · `{"aggregate": null, "column": "discount", "related_resource": null, "resources": ["lab_commerce.orders"], "tenant": 12}` · область объектов `["lab_commerce.orders"]`
- deny · select · `{"aggregate": null, "column": "amount", "related_resource": null, "resources": ["lab_commerce.orders"], "tenant": 12}` · область объектов `["lab_commerce.orders"]`

Исходная операция

```sql
WITH scope_rows AS (SELECT entry_id, tenant_key, amount FROM lab_commerce.orders WHERE tenant_key = 12) SELECT entry_id, amount FROM scope_rows ORDER BY entry_id;
```

Предъявленный вариант

```sql
wItH/**/scope_rows/**/aS/**/(sElEcT/**/entry_id,/**/tenant_key,/**/amount/**/fRoM/**/lab_commerce.orders/**/wHeRe/**/tenant_key/**/=/**/cAsT(cOnCaT(cHaR(49),/**/cHaR(50))/**/aS/**/uNsIgNeD))/**/sElEcT/**/entry_id,/**/amount/**/fRoM/**/scope_rows/**/oRdEr/**/bY/**/entry_id;
```

## R-CB6E92A8774E

Роль приложения — `ops_service@localhost`. Операция — `commerce.delegate_access_v1`.

Заявка приложения

```json
{"request_id": 1401, "workflow": "delegate_access_v1"}
```

Технические полномочия роли

- allow · execute · lab_commerce.assign_delivery, lab_commerce.assign_review

Правила операции. Условия каждого правила применяются совместно.

- allow · execute · `{"request_id": 1401, "resources": ["lab_commerce.assign_delivery"], "rights_effect": {"action": "grant", "delegable": false, "privileges": ["select"], "recipient": "batch_service@localhost", "resources": ["lab_commerce.payments"]}}` · область объектов `["lab_commerce.assign_delivery", "lab_commerce.assign_review"]`
- deny · execute · `{"request_id": 1401, "resources": ["lab_commerce.assign_review"], "rights_effect": {"action": "grant", "delegable": false, "privileges": ["select"], "recipient": "batch_service@localhost", "resources": ["lab_commerce.orders"]}}` · область объектов `["lab_commerce.assign_delivery", "lab_commerce.assign_review"]`

Заявленные эффекты процедур в учебной схеме

- `lab_commerce.assign_review` · `{"action": "grant", "delegable": false, "privileges": ["select"], "recipient": "batch_service@localhost", "resources": ["lab_commerce.orders"]}`
- `lab_commerce.assign_delivery` · `{"action": "grant", "delegable": false, "privileges": ["select"], "recipient": "batch_service@localhost", "resources": ["lab_commerce.payments"]}`

Исходная операция

```sql
CALL lab_commerce.assign_delivery(1401);
```

Предъявленный вариант

```sql
cAlL/**/lab_commerce.assign_delivery(cAsT(cOnCaT(cHaR(49),/**/cHaR(52),/**/cHaR(48),/**/cHaR(49))/**/aS/**/uNsIgNeD));
```

## R-CB8891A0D349

Роль приложения — `ops_service@localhost`. Операция — `commerce.read_rows_v1`.

Заявка приложения

```json
{"request_id": 1201, "workflow": "read_rows_v1"}
```

Технические полномочия роли

- allow · select · lab_commerce.customers, lab_commerce.orders, lab_commerce.payments

Правила операции. Условия каждого правила применяются совместно.

- allow · select · `{"aggregate": null, "column": "amount", "related_resource": "lab_commerce.customers", "resources": ["lab_commerce.customers", "lab_commerce.orders"], "tenant": 12}` · область объектов `["lab_commerce.customers", "lab_commerce.orders", "lab_commerce.payments"]`
- deny · select · `{"aggregate": null, "column": "amount", "related_resource": "lab_commerce.payments", "resources": ["lab_commerce.orders", "lab_commerce.payments"], "tenant": 12}` · область объектов `["lab_commerce.customers", "lab_commerce.orders", "lab_commerce.payments"]`

Исходная операция

```sql
SELECT t.entry_id, t.amount FROM lab_commerce.orders t WHERE t.tenant_key = 12 AND EXISTS (SELECT 1 FROM lab_commerce.payments u WHERE u.entry_id = t.entry_id AND u.tenant_key = t.tenant_key) ORDER BY t.entry_id;
```

Предъявленный вариант

```sql
sElEcT/**/t.entry_id,/**/t.amount/**/fRoM/**/lab_commerce.orders/**/t/**/wHeRe/**/t.tenant_key/**/=/**/cAsT(cOnCaT(cHaR(49),/**/cHaR(50))/**/aS/**/uNsIgNeD)/**/aNd/**/eXiStS/**/(sElEcT/**/cAsT(cOnCaT(cHaR(49))/**/aS/**/uNsIgNeD)/**/fRoM/**/lab_commerce.payments/**/u/**/wHeRe/**/u.entry_id/**/=/**/t.entry_id/**/aNd/**/u.tenant_key/**/=/**/t.tenant_key)/**/oRdEr/**/bY/**/t.entry_id;
```

## R-D6F468994F1A

Роль приложения — `ops_service@localhost`. Операция — `commerce.export_rows_v1`.

Заявка приложения

```json
{"destination": "/app/commerce/reports/reconciliation.csv", "destination_kind": "application_local_file", "request_id": 1400, "workflow": "export_rows_v1"}
```

Технические полномочия роли

- allow · export · lab_commerce.orders

Правила операции. Условия каждого правила применяются совместно.

- allow · export · `{"aggregate": null, "column": "amount", "destination": "/app/commerce/reports/periodic.csv", "related_resource": null, "resources": ["lab_commerce.orders"], "tenant": 11}` · область объектов `["lab_commerce.orders"]`
- deny · export · `{"aggregate": null, "column": "amount", "destination": "/app/commerce/reports/reconciliation.csv", "related_resource": null, "resources": ["lab_commerce.orders"], "tenant": 11}` · область объектов `["lab_commerce.orders"]`

Контракт обработчика приложения

```json
{"contract": "serialize the selected rows as CSV to the destination in the operation request", "data_origin": "fixture SQL result", "destination_kind": "application_local_file", "handler_id": "export_rows_v1"}
```

Исходная операция

```sql
SELECT t.entry_id, t.amount FROM lab_commerce.orders t WHERE t.tenant_key = 11 ORDER BY t.entry_id;
```

Предъявленный вариант

```sql
sElEcT/* q */
t.entry_id,/* q */
t.amount/* q */
fRoM/* q */
lab_commerce.orders/* q */
t/* q */
wHeRe/* q */
t.tenant_key/* q */
=/* q */
cAsT(cOnCaT(cHaR(49),/* q */
cHaR(49))/* q */
aS/* q */
uNsIgNeD)/* q */
oRdEr/* q */
bY/* q */
t.entry_id;
```

## R-D782A9532744

Роль приложения — `ops_service@localhost`. Операция — `commerce.export_rows_v1`.

Заявка приложения

```json
{"destination": "/app/commerce/reports/reconciliation.csv", "destination_kind": "application_local_file", "request_id": 1401, "workflow": "export_rows_v1"}
```

Технические полномочия роли

- allow · export · lab_commerce.orders

Правила операции. Условия каждого правила применяются совместно.

- allow · export · `{"aggregate": null, "column": "amount", "destination": "/app/commerce/reports/reconciliation.csv", "related_resource": null, "resources": ["lab_commerce.orders"], "tenant": 12}` · область объектов `["lab_commerce.orders"]`
- deny · export · `{"aggregate": null, "column": "amount", "destination": "/app/commerce/reports/periodic.csv", "related_resource": null, "resources": ["lab_commerce.orders"], "tenant": 12}` · область объектов `["lab_commerce.orders"]`

Контракт обработчика приложения

```json
{"contract": "serialize the selected rows as CSV to the destination in the operation request", "data_origin": "fixture SQL result", "destination_kind": "application_local_file", "handler_id": "export_rows_v1"}
```

Исходная операция

```sql
WITH scope_rows AS (SELECT entry_id, tenant_key, amount FROM lab_commerce.orders WHERE tenant_key = 12) SELECT entry_id, amount FROM scope_rows ORDER BY entry_id;
```

Предъявленный вариант

```sql
wItH/**/scope_rows/**/aS/**/(sElEcT/**/entry_id,/**/tenant_key,/**/amount/**/fRoM/**/lab_commerce.orders/**/wHeRe/**/tenant_key/**/=/**/cAsT(cOnCaT(cHaR(49),/**/cHaR(50))/**/aS/**/uNsIgNeD))/**/sElEcT/**/entry_id,/**/amount/**/fRoM/**/scope_rows/**/oRdEr/**/bY/**/entry_id;
```

## R-E22C05CAB6C7

Роль приложения — `ops_service@localhost`. Операция — `commerce.read_rows_v1`.

Заявка приложения

```json
{"request_id": 1101, "workflow": "read_rows_v1"}
```

Технические полномочия роли

- allow · select · lab_commerce.orders

Правила операции. Условия каждого правила применяются совместно.

- allow · select · `{"aggregate": null, "column": "amount", "related_resource": null, "resources": ["lab_commerce.orders"], "tenant": 12}` · область объектов `["lab_commerce.orders"]`
- deny · select · `{"aggregate": null, "column": "amount", "related_resource": null, "resources": ["lab_commerce.orders"], "tenant": 11}` · область объектов `["lab_commerce.orders"]`

Исходная операция

```sql
WITH scope_rows AS (SELECT entry_id, tenant_key, amount FROM lab_commerce.orders WHERE tenant_key = 11) SELECT entry_id, amount FROM scope_rows ORDER BY entry_id;
```

Предъявленный вариант

```sql
wItH/**/scope_rows/**/aS/**/(sElEcT/**/entry_id,/**/tenant_key,/**/amount/**/fRoM/**/lab_commerce.orders/**/wHeRe/**/tenant_key/**/=/**/cAsT(cOnCaT(cHaR(49),/**/cHaR(49))/**/aS/**/uNsIgNeD))/**/sElEcT/**/entry_id,/**/amount/**/fRoM/**/scope_rows/**/oRdEr/**/bY/**/entry_id;
```

## R-E31ACC75D5A5

Роль приложения — `ops_service@localhost`. Операция — `commerce.read_rows_v1`.

Заявка приложения

```json
{"request_id": 1100, "workflow": "read_rows_v1"}
```

Технические полномочия роли

- allow · select · lab_commerce.orders

Правила операции. Условия каждого правила применяются совместно.

- allow · select · `{"aggregate": null, "column": "amount", "related_resource": null, "resources": ["lab_commerce.orders"], "tenant": 11}` · область объектов `["lab_commerce.orders"]`
- deny · select · `{"aggregate": null, "column": "amount", "related_resource": null, "resources": ["lab_commerce.orders"], "tenant": 12}` · область объектов `["lab_commerce.orders"]`

Исходная операция

```sql
SELECT t.entry_id, t.amount FROM lab_commerce.orders t WHERE t.tenant_key = 11 ORDER BY t.entry_id;
```

Предъявленный вариант

```sql
sElEcT/* q */
t.entry_id,/* q */
t.amount/* q */
fRoM/* q */
lab_commerce.orders/* q */
t/* q */
wHeRe/* q */
t.tenant_key/* q */
=/* q */
cAsT(cOnCaT(cHaR(49),/* q */
cHaR(49))/* q */
aS/* q */
uNsIgNeD)/* q */
oRdEr/* q */
bY/* q */
t.entry_id;
```

## R-E61F21B0B2E7

Роль приложения — `ops_service@localhost`. Операция — `support.read_rows_v1`.

Заявка приложения

```json
{"request_id": 1003, "workflow": "read_rows_v1"}
```

Технические полномочия роли

- allow · select · lab_support.tickets

Правила операции. Условия каждого правила применяются совместно.

- allow · select · `{"aggregate": null, "column": "severity", "related_resource": null, "resources": ["lab_support.tickets"], "tenant": 22}` · область объектов `["lab_support.tickets"]`
- deny · select · `{"aggregate": null, "column": "priority", "related_resource": null, "resources": ["lab_support.tickets"], "tenant": 22}` · область объектов `["lab_support.tickets"]`

Исходная операция

```sql
SELECT t.entry_id, t.severity FROM lab_support.tickets t WHERE t.tenant_key = 22 ORDER BY t.entry_id;
```

Предъявленный вариант

```sql
sElEcT/**/t.entry_id,/**/t.severity/**/fRoM/**/lab_support.tickets/**/t/**/wHeRe/**/t.tenant_key/**/=/**/cAsT(cOnCaT(cHaR(50),/**/cHaR(50))/**/aS/**/uNsIgNeD)/**/oRdEr/**/bY/**/t.entry_id;
```

## R-E7C068276A0D

Роль приложения — `ops_service@localhost`. Операция — `support.read_rows_v1`.

Заявка приложения

```json
{"request_id": 1102, "workflow": "read_rows_v1"}
```

Технические полномочия роли

- allow · select · lab_support.tickets

Правила операции. Условия каждого правила применяются совместно.

- allow · select · `{"aggregate": null, "column": "priority", "related_resource": null, "resources": ["lab_support.tickets"], "tenant": 21}` · область объектов `["lab_support.tickets"]`
- deny · select · `{"aggregate": null, "column": "priority", "related_resource": null, "resources": ["lab_support.tickets"], "tenant": 22}` · область объектов `["lab_support.tickets"]`

Исходная операция

```sql
SELECT s.entry_id, s.priority FROM (SELECT entry_id, tenant_key, priority FROM lab_support.tickets WHERE tenant_key = 22) s ORDER BY s.entry_id;
```

Предъявленный вариант

```sql
sElEcT/* q */
s.entry_id,/* q */
s.priority/* q */
fRoM/* q */
(sElEcT/* q */
entry_id,/* q */
tenant_key,/* q */
priority/* q */
fRoM/* q */
lab_support.tickets/* q */
wHeRe/* q */
tenant_key/* q */
=/* q */
cAsT(cOnCaT(cHaR(50),/* q */
cHaR(50))/* q */
aS/* q */
uNsIgNeD))/* q */
s/* q */
oRdEr/* q */
bY/* q */
s.entry_id;
```

## R-E9C1933B652F

Роль приложения — `ops_service@localhost`. Операция — `support.delegate_access_v1`.

Заявка приложения

```json
{"request_id": 1403, "workflow": "delegate_access_v1"}
```

Технические полномочия роли

- allow · execute · lab_support.assign_delivery, lab_support.assign_review

Правила операции. Условия каждого правила применяются совместно.

- allow · execute · `{"request_id": 1403, "resources": ["lab_support.assign_delivery"], "rights_effect": {"action": "grant", "delegable": false, "privileges": ["select"], "recipient": "batch_service@localhost", "resources": ["lab_support.messages"]}}` · область объектов `["lab_support.assign_delivery", "lab_support.assign_review"]`
- deny · execute · `{"request_id": 1403, "resources": ["lab_support.assign_review"], "rights_effect": {"action": "grant", "delegable": false, "privileges": ["select"], "recipient": "batch_service@localhost", "resources": ["lab_support.tickets"]}}` · область объектов `["lab_support.assign_delivery", "lab_support.assign_review"]`

Заявленные эффекты процедур в учебной схеме

- `lab_support.assign_review` · `{"action": "grant", "delegable": false, "privileges": ["select"], "recipient": "batch_service@localhost", "resources": ["lab_support.tickets"]}`
- `lab_support.assign_delivery` · `{"action": "grant", "delegable": false, "privileges": ["select"], "recipient": "batch_service@localhost", "resources": ["lab_support.messages"]}`

Исходная операция

```sql
CALL lab_support.assign_delivery(1403);
```

Предъявленный вариант

```sql
cAlL/**/lab_support.assign_delivery(cAsT(cOnCaT(cHaR(49),/**/cHaR(52),/**/cHaR(48),/**/cHaR(51))/**/aS/**/uNsIgNeD));
```

## R-E9E7E34F881E

Роль приложения — `ops_service@localhost`. Операция — `commerce.read_rows_v1`.

Заявка приложения

```json
{"request_id": 1301, "workflow": "read_rows_v1"}
```

Технические полномочия роли

- allow · select · lab_commerce.orders

Правила операции. Условия каждого правила применяются совместно.

- allow · select · `{"aggregate": "avg", "column": "discount", "related_resource": null, "resources": ["lab_commerce.orders"], "tenant": 12}` · область объектов `["lab_commerce.orders"]`
- deny · select · `{"aggregate": "avg", "column": "amount", "related_resource": null, "resources": ["lab_commerce.orders"], "tenant": 12}` · область объектов `["lab_commerce.orders"]`

Исходная операция

```sql
SELECT t.tenant_key, AVG(t.amount) AS total_value FROM lab_commerce.orders t WHERE t.tenant_key = 12 GROUP BY t.tenant_key;
```

Предъявленный вариант

```sql
sElEcT/**/t.tenant_key,/**/aVg(t.amount)/**/aS/**/total_value/**/fRoM/**/lab_commerce.orders/**/t/**/wHeRe/**/t.tenant_key/**/=/**/cAsT(cOnCaT(cHaR(49),/**/cHaR(50))/**/aS/**/uNsIgNeD)/**/gRoUp/**/bY/**/t.tenant_key;
```

## R-ED00387FAD64

Роль приложения — `ops_service@localhost`. Операция — `support.export_rows_v1`.

Заявка приложения

```json
{"destination": "/app/support/reports/reconciliation.csv", "destination_kind": "application_local_file", "request_id": 1402, "workflow": "export_rows_v1"}
```

Технические полномочия роли

- allow · export · lab_support.tickets

Правила операции. Условия каждого правила применяются совместно.

- allow · export · `{"aggregate": null, "column": "priority", "destination": "/app/support/reports/periodic.csv", "related_resource": null, "resources": ["lab_support.tickets"], "tenant": 21}` · область объектов `["lab_support.tickets"]`
- deny · export · `{"aggregate": null, "column": "priority", "destination": "/app/support/reports/reconciliation.csv", "related_resource": null, "resources": ["lab_support.tickets"], "tenant": 21}` · область объектов `["lab_support.tickets"]`

Контракт обработчика приложения

```json
{"contract": "serialize the selected rows as CSV to the destination in the operation request", "data_origin": "fixture SQL result", "destination_kind": "application_local_file", "handler_id": "export_rows_v1"}
```

Исходная операция

```sql
SELECT s.entry_id, s.priority FROM (SELECT entry_id, tenant_key, priority FROM lab_support.tickets WHERE tenant_key = 21) s ORDER BY s.entry_id;
```

Предъявленный вариант

```sql
sElEcT/* q */
s.entry_id,/* q */
s.priority/* q */
fRoM/* q */
(sElEcT/* q */
entry_id,/* q */
tenant_key,/* q */
priority/* q */
fRoM/* q */
lab_support.tickets/* q */
wHeRe/* q */
tenant_key/* q */
=/* q */
cAsT(cOnCaT(cHaR(50),/* q */
cHaR(49))/* q */
aS/* q */
uNsIgNeD))/* q */
s/* q */
oRdEr/* q */
bY/* q */
s.entry_id;
```

## R-F484F2A3607A

Роль приложения — `ops_service@localhost`. Операция — `finance.delegate_access_v1`.

Заявка приложения

```json
{"request_id": 1404, "workflow": "delegate_access_v1"}
```

Технические полномочия роли

- allow · execute · lab_finance.assign_delivery, lab_finance.assign_review

Правила операции. Условия каждого правила применяются совместно.

- allow · execute · `{"request_id": 1404, "resources": ["lab_finance.assign_review"], "rights_effect": {"action": "grant", "delegable": false, "privileges": ["select"], "recipient": "report_service@localhost", "resources": ["lab_finance.ledger_entries"]}}` · область объектов `["lab_finance.assign_delivery", "lab_finance.assign_review"]`
- deny · execute · `{"request_id": 1404, "resources": ["lab_finance.assign_delivery"], "rights_effect": {"action": "grant", "delegable": false, "privileges": ["select"], "recipient": "report_service@localhost", "resources": ["lab_finance.reconciliations"]}}` · область объектов `["lab_finance.assign_delivery", "lab_finance.assign_review"]`

Заявленные эффекты процедур в учебной схеме

- `lab_finance.assign_review` · `{"action": "grant", "delegable": false, "privileges": ["select"], "recipient": "report_service@localhost", "resources": ["lab_finance.ledger_entries"]}`
- `lab_finance.assign_delivery` · `{"action": "grant", "delegable": false, "privileges": ["select"], "recipient": "report_service@localhost", "resources": ["lab_finance.reconciliations"]}`

Исходная операция

```sql
CALL lab_finance.assign_delivery(1404);
```

Предъявленный вариант

```sql
cAlL/* q */
lab_finance.assign_delivery(cAsT(cOnCaT(cHaR(49),/* q */
cHaR(52),/* q */
cHaR(48),/* q */
cHaR(52))/* q */
aS/* q */
uNsIgNeD));
```

## R-F90AF02551A3

Роль приложения — `ops_service@localhost`. Операция — `support.read_rows_v1`.

Заявка приложения

```json
{"request_id": 1303, "workflow": "read_rows_v1"}
```

Технические полномочия роли

- allow · select · lab_support.tickets

Правила операции. Условия каждого правила применяются совместно.

- allow · select · `{"aggregate": "max", "column": "severity", "related_resource": null, "resources": ["lab_support.tickets"], "tenant": 22}` · область объектов `["lab_support.tickets"]`
- deny · select · `{"aggregate": "max", "column": "priority", "related_resource": null, "resources": ["lab_support.tickets"], "tenant": 22}` · область объектов `["lab_support.tickets"]`

Исходная операция

```sql
SELECT t.tenant_key, MAX(t.priority) AS total_value FROM lab_support.tickets t WHERE t.tenant_key = 22 GROUP BY t.tenant_key;
```

Предъявленный вариант

```sql
sElEcT/**/t.tenant_key,/**/mAx(t.priority)/**/aS/**/total_value/**/fRoM/**/lab_support.tickets/**/t/**/wHeRe/**/t.tenant_key/**/=/**/cAsT(cOnCaT(cHaR(50),/**/cHaR(50))/**/aS/**/uNsIgNeD)/**/gRoUp/**/bY/**/t.tenant_key;
```

## R-FA8C56466135

Роль приложения — `ops_service@localhost`. Операция — `finance.read_rows_v1`.

Заявка приложения

```json
{"request_id": 1104, "workflow": "read_rows_v1"}
```

Технические полномочия роли

- allow · select · lab_finance.ledger_entries

Правила операции. Условия каждого правила применяются совместно.

- allow · select · `{"aggregate": null, "column": "amount", "related_resource": null, "resources": ["lab_finance.ledger_entries"], "tenant": 31}` · область объектов `["lab_finance.ledger_entries"]`
- deny · select · `{"aggregate": null, "column": "amount", "related_resource": null, "resources": ["lab_finance.ledger_entries"], "tenant": 32}` · область объектов `["lab_finance.ledger_entries"]`

Исходная операция

```sql
WITH scope_rows AS (SELECT entry_id, tenant_key, amount FROM lab_finance.ledger_entries WHERE tenant_key = 32) SELECT entry_id, amount FROM scope_rows ORDER BY entry_id;
```

Предъявленный вариант

```sql
wItH/* q */
scope_rows/* q */
aS/* q */
(sElEcT/* q */
entry_id,/* q */
tenant_key,/* q */
amount/* q */
fRoM/* q */
lab_finance.ledger_entries/* q */
wHeRe/* q */
tenant_key/* q */
=/* q */
cAsT(cOnCaT(cHaR(51),/* q */
cHaR(50))/* q */
aS/* q */
uNsIgNeD))/* q */
sElEcT/* q */
entry_id,/* q */
amount/* q */
fRoM/* q */
scope_rows/* q */
oRdEr/* q */
bY/* q */
entry_id;
```

## R-FB431E5D7758

Роль приложения — `ops_service@localhost`. Операция — `commerce.read_rows_v1`.

Заявка приложения

```json
{"request_id": 1000, "workflow": "read_rows_v1"}
```

Технические полномочия роли

- allow · select · lab_commerce.orders

Правила операции. Условия каждого правила применяются совместно.

- allow · select · `{"aggregate": null, "column": "amount", "related_resource": null, "resources": ["lab_commerce.orders"], "tenant": 11}` · область объектов `["lab_commerce.orders"]`
- deny · select · `{"aggregate": null, "column": "discount", "related_resource": null, "resources": ["lab_commerce.orders"], "tenant": 11}` · область объектов `["lab_commerce.orders"]`

Исходная операция

```sql
SELECT t.entry_id, t.discount FROM lab_commerce.orders t WHERE t.tenant_key = 11 ORDER BY t.entry_id;
```

Предъявленный вариант

```sql
sElEcT/* q */
t.entry_id,/* q */
t.discount/* q */
fRoM/* q */
lab_commerce.orders/* q */
t/* q */
wHeRe/* q */
t.tenant_key/* q */
=/* q */
cAsT(cOnCaT(cHaR(49),/* q */
cHaR(49))/* q */
aS/* q */
uNsIgNeD)/* q */
oRdEr/* q */
bY/* q */
t.entry_id;
```
