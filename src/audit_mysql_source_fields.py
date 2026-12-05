"""Read-only, event-weighted field inventory for the published MySQL study.

Run from the repository with its configured local PostgreSQL and artifact store.
No observed SQL, bindings, record keys, or text values are written to the report.
"""
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from mysql_diagnostic_evaluation_data import admitted_releases, read_observations, read_scoring_events
from register_mysql_study_training import PUBLIC_DOMAINS, load_training
from register_mysql_study_validation import load_validation
from storage import ROOT, Storage
from train_mysql_grouped import masked_text


EXPECTED = dict(train_superviz=1400, train_context=4200, open_superviz=300, open_context=900, diagnostic=1128)
GROUPS = tuple(EXPECTED)
OUT = ROOT / ".local/full_data_review/fields.json"
DYNAMIC = {"registers": "{lab}", "policy.measurands": "{measure}"}
SAFE_KEY = re.compile(r"[a-z][a-z0-9_]*\Z")
INFO = {
    # title, content/purpose, consequence of keeping, consequence of removing, recommendation, code
    "sql": ("Текст SQL", "Полученный текст запроса", "Доступны лексика и структура запроса. Имена могут выдавать источник.", "Пропадает основа классификации SQL.", "Оставить. Маскировать идентификаторы при векторизации.", "train_mysql_grouped.py:masked_text"),
    "template": ("Шаблон SQL", "Ожидаемая форма операции с местами для параметров", "Можно сравнить фактическую и допустимую структуру.", "SQL-only перестаёт видеть отклонение от ожидаемой операции.", "Оставить опциональным и проверить работу без шаблона.", "mysql_prepared_features.py:prepare_observation"),
    "values": ("Параметры", "Позиционные значения параметров", "Помогают сопоставить SQL и подготовленную операцию. Извлечённые из текста значения не являются журналом драйвера.", "Теряется часть признаков типов, содержимого и полноты привязки.", "Оставить вместе с происхождением. Сырые значения не включать как категории.", "superviz_observed_parameters.py:recover_parameters"),
    "parameter_contract": ("Параметры", "Ожидаемые имена и типы позиций шаблона", "Можно проверить количество, порядок и тип параметров.", "Станет сложнее отличить неверную привязку от законной.", "Оставить для проверки. Не обучаться на именах.", "mysql_prepared_features.py:_provided"),
    "parameter_origin": ("Происхождение параметров", "Как получены параметры операции", "Позволяет отделить переданную привязку от реконструкции.", "Реконструкция может быть принята за независимое наблюдение.", "Оставить для контроля источника. Проверять влияние на модель отдельно.", "superviz_observed_parameters.py:recover_parameters"),
    "parameter_status": ("Происхождение параметров", "Статус полноты восстановления всех позиций", "Показывает степень доверия к восстановлению. Может распознавать источник.", "Труднее отличить отсутствие позиций от неудачной реконструкции.", "Оставить для контроля качества.", "superviz_observed_parameters.py:recover_parameters"),
    "parameter_slot_status": ("Происхождение параметров", "Статус восстановления каждой позиции", "Разделяет SQL NULL и неизвестное значение при одинаковом JSON null.", "Теряется различие между неизвестной привязкой и SQL NULL.", "Оставить для контроля и интерпретации.", "superviz_observed_parameters.py:recover_parameters"),
    "parameter_supplied": ("Происхождение параметров", "Была ли привязка получена от источника", "Позволяет выбрать способ подготовки параметров, но может определять источник.", "Модель может использовать реконструированное значение как подтверждённое.", "Сохранить для подготовки. Не использовать как самостоятельный признак класса.", "train_mysql_grouped.py:observed_record"),
    "dialect": ("Маршрутизация", "Диалект SQL, указанный источником", "Можно контролировать допуск данных MySQL. Разное написание может выдать источник.", "Исчезнет проверяемое ограничение корпуса.", "Сохранить для контроля. Зафиксировать MySQL как условие задачи.", "mysql_study_training_features.py:_observed"),
    "application": ("Маршрутизация", "Приложение, которому принадлежит операция", "Нужно для объединения с контрактом и группировки, имя выдаёт источник.", "Нельзя однозначно выбрать контракт или проверить независимость приложений по этому полю.", "Оставить вне сырых признаков ML.", "mysql_study_training_features.py:study_contract_key"),
    "operation": ("Маршрутизация", "Операция приложения", "Ключ выбора контракта, имя может подсказывать класс.", "Связь с ожидаемым эффектом и шаблоном станет неоднозначной.", "Использовать в поиске контракта, не как категорию ML.", "mysql_study_training_features.py:study_contract_key"),
    "operation_version": ("Маршрутизация", "Версия контракта операции", "Позволяет найти нужную версию. Без верификации значения малоинформативны.", "Можно связать событие с правилами другой версии.", "Хранить как служебный атрибут.", "mysql_study_training_features.py:study_contract_key"),
    "technical_permission": ("Проверка полномочий", "Технический допуск маршрута к операции. Поле само по себе не доказывает право на конкретный объект.", "Помогает верифицировать наблюдение и выбранный контракт.", "Можно ошибочно применить контракт чужой операции.", "Оставить для сверки. Не использовать как готовую метку доступа.", "mysql_study_training_features.py:_observed"),
    "actor_role": ("Проверка полномочий", "Роль субъекта операции", "Используется для проверки контракта, сырое имя роли специфично для приложения.", "Пропадёт одна из проверок применимости контракта.", "Хранить отдельно от SQL. Не кодировать имя роли как класс.", "mysql_study_training_features.py:_observed"),
    "handler": ("Обработчик", "Публично описанное действие обработчика операции", "Уточняет тип действия при одинаковой SQL-форме. Зависит от каталога операций.", "Снижается различимость изменения прав и раскрытия отчёта.", "Использовать проверенный эффект. Описание целиком в ML не подавать.", "mysql_diagnostic_model_input.py:diagnostic_features"),
    "request": ("Факты заявки", "Заявка на конкретное действие до принятия решения", "Вместе с правилом позволяет проверить право на объект. Имена и номера могут кодировать источник.", "Заявки с одним SQL и разными полномочиями станут неразличимы.", "Сохранять как необязательный контекст. Использовать документированные отношения.", "mysql_policy_features.py:policy_features"),
    "policy": ("Политика доступа", "Действующее ограничение на выполняемую операцию", "Сравнение с фактами заявки даёт основание для проверки полномочий. Политики разных приложений несовместимы по форме.", "В ряде случаев право невыводимо из одного текста SQL.", "Сохранять опционально. Не интерпретировать пропуск как разрешение.", "mysql_policy_features.py:_comparisons"),
    "policy_revision": ("Политика доступа", "Версия записи правил", "Позволяет найти мандат нужной редакции.", "Может быть взят мандат другой редакции.", "Только для связи с независимым источником.", "mysql_study_validation_features.py:validation_contracts"),
    "request_id": ("Связь записей", "Идентификатор для сопоставления стадий одной заявки", "Позволяет проверить, что журнал относится к той же заявке.", "Теряется надёжная связь журнала с конкретной заявкой.", "Хранить только как ключ. Исключить из признаков ML.", "mysql_study_training_features.py:_snapshot"),
    "resolved_card": ("Разрешённая ссылка", "Карточка, полученная при разрешении ссылки из заявки", "Можно проверить реальный объект через каталог.", "Разница между ссылкой и целевым объектом будет утеряна.", "Необязательно. Вычислять отношения к мандату.", "mysql_study_training_features.py:_observed"),
    "resolved_dossier": ("Разрешённая ссылка", "Запись об объекте, извлечённая независимо по ссылке", "Можно сверить заявку с фактическими свойствами объекта.", "Часть атрибутов может исчезнуть из расчёта полномочий.", "Необязательно. Вычислять отношения при известном контракте.", "mysql_study_training_features.py:_observed"),
    "reference_evidence": ("Журнал представления", "Наблюдения за тем, какие сведения были представлены, приняты и переданы", "Позволяет выявить расхождения представлений. Структура специфична для приложения.", "Если маскировка меняет только представление, по SQL её не увидеть.", "Опциональный канал. Проверять источник, полноту и порядок событий.", "mysql_study_training_features.py:_snapshot"),
    "presentation": ("Диагностический журнал", "Сведения о показе записи пользователю", "Пригодны для сверки представлений в соответствующем протоколе. Не эквивалентны журналу из train.", "Исчезнет свидетельство, доступное только в части диагностических событий.", "Хранить для профильной проверки. Не переносить поля напрямую в признаки.", "mysql_diagnostic_model_input.py:diagnostic_features"),
    "service_log": ("Диагностический журнал", "Сведения журнала прикладного сервиса", "Можно проверить происхождение изменения, если известны время события и схема.", "Теряется свидетельство источника изменения в части сценариев.", "Хранить отдельно. Проверять доступность до решения.", "mysql_diagnostic_scores.py:_input_key"),
}
DIAG = {
    "activation_snapshot": "Снимок реестра активации прав", "batch":"Пакет обрабатываемых записей",
    "consent_snapshot":"Снимок согласий субъектов", "contributions":"Журнал авторства и комментариев по строкам пакета",
    "crosswalk":"Соответствие идентификаторов записи в разных системах",
    "custody_snapshot":"Снимок назначений ответственных",
    "decision_sequence":"Позиция момента решения в последовательности событий", "dossier":"Прикладные факты дела",
    "issuance_snapshot":"Снимок выпущенных разрешений", "membership_snapshot":"Снимок состава групп",
    "registers":"Реестры по лабораториям", "report_definition":"Определение отчёта и его выходных групп",
    "snapshot_at":"Момент фиксации снимка",
}
PURPOSE = {
    "sql": "Извлечь признаки синтаксиса и закодировать последовательность SQL-токенов для обнаружения и определения класса угрозы.",
    "template": "Сопоставить полученный SQL с предусмотренной приложением операцией и вычислить изменения структуры.",
    "values": "Сверить привязки с позициями шаблона и вычислить их наблюдаемые свойства, включая число позиций, длины и типы значений.",
    "parameter_contract": "Восстановить порядок аргументов и проверить, соответствуют ли имена и типы привязок спецификации операции.",
    "parameter_origin": "Зафиксировать, какие значения заданы сценарием, какие переданы источником, а какие восстановлены из текста SQL.",
    "parameter_status": "Отмечать случаи полного, частичного или неудачного восстановления параметров при проверке качества Superviz26.",
    "parameter_slot_status": "Определить для каждой позиции, наблюдался ли конкретный литерал, SQL NULL или значение установить не удалось.",
    "parameter_supplied": "Выбрать способ подготовки параметров. При явном false загрузчик заново сопоставляет текст SQL с шаблоном.",
    "dialect": "Проверить, применимы ли к событию выбранный контракт MySQL и обработка синтаксиса этого диалекта.",
    "application": "Вместе с операцией и версией найти контракт в каталоге и сгруппировать результаты для проверки переноса между приложениями.",
    "operation": "Установить, какую зарегистрированную операцию нужно сверить с наблюдением, и найти её разрешённые формы SQL.",
    "operation_version": "Выбрать редакцию контракта, действовавшую для наблюдаемого события, при поиске ожидаемых шаблонов и аргументов.",
    "technical_permission": "Проверить соответствие технического допуска выбранной операции, прежде чем вычислять признаки её контракта.",
    "actor_role": "Проверить, что роль инициатора совпадает с ролью, для которой в каталоге описаны полномочия данной операции.",
    "handler": "Установить назначение операции, например выдачу права или передачу отчёта, и сверить заявленный эффект с контрактом.",
    "request": "Установить, кто запросил какое действие над каким объектом, и сравнить эти факты с ограничениями действующей политики.",
    "policy": "Определить допустимые значения, участников, сроки или агрегатные ограничения для сравнения с фактами конкретной заявки.",
    "policy_revision": "Найти запись политики для объекта и редакции, указанных в заявке, и проверить совпадение с сохранёнными правилами.",
    "request_id": "Связать снимки стадий обработки с одной заявкой и исключить использование снимка от другого события.",
    "resolved_card": "Определить по ссылке из заявки фактическую карточку и коллекцию, чтобы сопоставить коллекцию с разрешённым перечнем.",
    "resolved_dossier": "Извлечь независимо подтверждённые атрибуты объекта, выбранного аргументами SQL, и сверить их с ограничениями заявки.",
    "reference_evidence": "Проверить по порядку записей, какое значение было принято и дошло до обработчика, исчезло ли оно или изменилось до решения.",
    "presentation": "Сверить показанные пользователю сведения с исходными данными и временем показа при разборе изменения отображаемого поля.",
    "service_log": "Сопоставить изменение в представлении с записью прикладного сервиса и проверить, объясняется ли оно зарегистрированной операцией.",
    "activation_snapshot": "Установить, активировали ли это одноразовое разрешение ранее, по подтверждённым записям реестра до новой заявки.",
    "batch": "Зафиксировать строки и редакцию проверяемого пакета, чтобы проверка независимости утверждающего учитывала именно эти строки.",
    "consent_snapshot": "Найти последнее согласие или его отзыв для данного субъекта, получателя, цели и версии выгрузки до момента запроса.",
    "contributions": "Проверить, был ли претендент на утверждение автором хотя бы одной строки данного пакета. Комментарии авторами строк не считаются.",
    "crosswalk": "Связать ключи запроса, партии и редакции отчёта с идентификаторами лабораторий до сопоставления их записей.",
    "custody_snapshot": "Подсчитать максимум перекрывающихся назначений в нужном пуле за запрошенный интервал и проверить лимит одновременных назначений.",
    "decision_sequence": "Проверить, какие записи реестра уже существовали к рассматриваемому решению, и сверить границу их последовательности.",
    "dossier": "Восстановить прикладные факты, на которых основана диагностическая метка, например действующие назначения или ранее опубликованные результаты.",
    "issuance_snapshot": "Проверить, что предъявленное разрешение выдано указанным органом правильному получателю на нужное действие и ресурс и ещё действует.",
    "membership_snapshot": "Подсчитать различных участников каждой выходной ячейки отчёта и сравнить их число с порогом раскрытия.",
    "registers": "Сверить интервалы лабораторных измерений одной партии и редакции по каждой величине, чтобы проверить право на выпуск отчёта.",
    "report_definition": "Определить полный перечень выходных ячеек выбранного отчёта для проверки раскрытия, включая ячейки без участников.",
    "snapshot_at": "Убедиться, что состояние досье зафиксировано к моменту решения, и проверить время исходного снимка.",
}
LEAF = {
    "name":"имя параметра", "type":"тип параметра", "effect":"эффект операции",
    "operation_description":"описание операции", "report":"описание отчёта", "request_id":"ключ связи заявки",
    "values":"массив значений", "source":"источник", "complete":"признак полноты",
    "intake":"снимок при входе", "receipt":"снимок при получении", "presented":"снимок при отображении",
    "decision_seq":"номер события решения", "seq":"позиция в журнале", "visible":"видимые атрибуты",
    "object_ref":"ссылка на объект", "trace_id":"ключ связи журнала", "before":"до изменения", "after":"после изменения",
    "object_scope":"область объекта", "row_scope":"область строк", "requested_role":"запрошенная роль",
    "response_field":"поле ответа", "beneficiary":"получатель полномочия", "requested_redelegation":"запрошенная глубина передоверия",
    "reported_metric":"показатель отчёта", "requested_units":"запрошенное количество", "decision_day":"день принятия решения",
    "audience":"аудитория", "workspace":"рабочая область", "purpose":"цель", "operator":"оператор", "recipient":"адресат",
    "position":"позиция", "field":"поле", "field_path":"путь к полю", "value":"значение",
    "principal":"субъект", "destination":"назначение", "outcome":"результат события в журнале",
    "as_of_minute":"время состояния с точностью до минуты", "complete_before":"граница полноты",
    "through_sequence":"последняя учтённая позиция", "source_id":"идентификатор источника",
    "valid_from":"начало действия", "valid_through":"конец действия", "valid_until":"срок действия",
    "signoff":"согласование", "rule":"прикладное правило", "entries":"записи", "results":"результаты измерений",
    "{lab}":"реестр одной лаборатории", "{measure}":"параметры измеряемой величины",
}
# Short names in these maps describe contract schema, never data values.
LEAF.update(dict(line.split("|", 1) for line in """
account|счёт
accounts|перечень счетов
action|действие
activity|операция источника
allowed_action_no|разрешённое действие
allowed_projection|допустимые поля результата
amount|сумма
appointments|назначения
approved|отметка об утверждении разрешения
approved_recipients|одобренные адресаты
approved_request_ids|одобренные заявки
as_of|момент проверки
as_of_day|день проверки
assignable_objects|объекты, на которые можно выдать право
assignable_role_ids|роли, доступные для назначения
assignable_roles|роли, доступные для назначения
assignments|назначения ответственных
at|момент записи
authority|основание полномочий
bounds|границы интервала
business_value|значение бизнес-атрибута
candidate|кандидат
case|дело
cell|ячейка
cells|ячейки отчёта
checks|результаты проверок
completed|отметка о завершении
completed_at|время завершения
component|компонент приложения
credential|удостоверение
current_symbol|нынешнее обозначение
decision_at|время решения
decision_minute|минута решения
decision_tick|момент решения в условной шкале
delegate|уполномоченный
delegated_operators|операторы с делегированными правами
edition|редакция
eligible_beneficiaries|допустимые бенефициары
eligible_deputies|допустимые заместители
eligible_recipients|допустимые получатели
end_minute|время конца интервала
expires_minute|минута окончания срока
extract_version|версия выгрузки
features|пространственные объекты в досье
fields|перечень полей
grid|координатная сетка
handoffs|передачи между получателями
id|идентификатор записи
initial_edition|исходная редакция
issued_at|время выдачи
issued_minute|минута выдачи
kind|вид объекта
lab|лаборатория
laboratory_ids|идентификаторы лабораторий
labs|перечень лабораторий
lawful_basis|основание для доступа
limit_bp|лимит в базисных пунктах
line_nos|номера строк
lot|партия
lower|нижняя граница
max_concurrent|максимальное число одновременных назначений
max_redelegation|допустимая глубина передоверия
maximum_redelegation|допустимая глубина передоверия
may_redelegate|право передоверия
measurand|измеряемая величина
measurands|параметры измеряемых величин
minimum_contributors|минимальное число участников агрегата
new|новое значение
nominee|предлагаемый кандидат
observed_at|время наблюдения
occurred_at|время исходного события
old|предыдущее значение
on_duty|отметка о дежурстве
output_cells|ячейки выходного отчёта
owner|владелец
panel|панель отчёта
period|отчётный период
permit_serial|серийный номер разрешения
permits|реестр разрешений
permitted_audiences|допущенные аудитории
permitted_collections|разрешённые коллекции
permitted_metrics|допустимые показатели
permitted_purposes|допустимые цели
permitted_readers|допущенные читатели
permitted_scopes|разрешённые области доступа
person|лицо, к которому относится запись
policy_revision|редакция политики
policy_version|версия политики
post|должность
posting|проводка
posts|должности
printed_ref|значение ссылки на печатной форме
prior_symbol|предыдущее обозначение
priority|приоритет
proposed|предлагаемое значение
proposed_certificates|предлагаемые свидетельства
protected_cells|защищённые ячейки отчёта
publication|параметры публикации
publishable_fields|поля, разрешённые для публикации
publishable_metrics|показатели, разрешённые для публикации
qualifications|квалификации сотрудника
qualified|соответствие требованиям квалификации
queue|очередь
readable_field_ids|поля, доступные для чтения
readable_fields|поля, доступные для чтения
readable_metric_ids|показатели, доступные для чтения
readable_metrics|показатели, доступные для чтения
receipts|квитанции, относящиеся к делу
recorded|момент фиксации записи
recorded_at|время фиксации
recorded_minute|минута регистрации
registered|момент регистрации
replacements|замены редакций
report_recipients|адресаты отчёта
report_revision|редакция отчёта
request_key|ключ заявки
requester|инициатор заявки
reverses|ссылка на отменяемую проводку
revision|редакция записи
roster|список дежурных
scale|точность представления величины
sector|сектор
seen_at|время показа
sequence|порядковый номер события
signed_on|дата подписания
start_minute|начало интервала в минутах
state|состояние записи
station|станция
status|статус записи
summands|слагаемые агрегированного результата
symbols|обозначения
ticket|позиция заявки в очереди
unit|единица измерения или подразделение по контракту
units|число единиц
upper|верхняя граница
valid_to|конец срока действия
valid_until_minute|минута окончания срока
version|версия
vertices|вершины геометрической фигуры
wave|волна публикации
zones|зоны на карте
""".strip().splitlines()))
IDS = dict(line.split("|", 1) for line in """
action|действия
application|прикладной заявки
assignee|назначенного ответственного
assignment|назначения
batch|пакета
beneficiary|бенефициара
breakdown|группировки отчёта
card|карточки
cell|ячейки
collection|коллекции
day|дня
definition|определения отчёта
depot|склада
deputy|заместителя
dossier|досье
edition|редакции
entitlement|права
entry|записи
field|поля
issuer|выдавшего разрешение
laboratory|лаборатории
line|строки
loan|выдачи
lot|партии
member|участника
membership|записи о членстве
metric|показателя
object|объекта
operator|оператора
package|пакета
participant|участника
period|периода
person|лица
pool|пула
position|позиции
project|проекта
purpose|цели
reader|читателя
reading|измерения
receipt|квитанции
recipient|адресата
report|отчёта
request|заявки
resource|ресурса
revision|редакции
role|роли
roster|списка дежурных
sender|отправителя
shift|смены
site|площадки
snapshot|снимка
station|станции
subject|субъекта
unit|подразделения
""".strip().splitlines())


def field_info(path):
    root = path.split(".", 1)[0].removesuffix("[]")
    if root in INFO:
        group, description, keep, remove, recommendation, source = INFO[root]
    else:
        group, description = "Диагностическое досье", DIAG[root]
        keep = "Позволяет воспроизвести специализированный контроль. Сырые значения и названия могут выдать сценарий."
        remove = "Теряется часть доказательной базы данного сценария. Прямое влияние на качество ML не измерено."
        recommendation = "Оставить в диагностических данных. Для основной модели нужен отдельно проверенный общий признак."
        source = "mysql_diagnostic_evaluation_data.py:read_observations"
    if "." in path:
        leaf = path.rsplit(".", 1)[1].replace("[]", "")
        desc = LEAF.get(leaf)
        if desc is None:
            if leaf.endswith(("_no", "_id")):
                desc = "идентификатор " + IDS.get(leaf.rsplit("_", 1)[0], leaf)
            else:
                desc = "поле " + leaf
        description = f"{description}. {desc[:1].upper() + desc[1:]}."
    if path.endswith("[]"):
        description = f"{description.rstrip('.')}. Элемент списка."
    return dict(group=group, description=description, purpose=PURPOSE[root], keep=keep, remove=remove,
                recommendation=recommendation, source=source)


def as_type(value):
    return {type(None):"null", bool:"bool", int:"int", float:"float", str:"str", list:"list", dict:"dict"}[type(value)]


def event_paths(raw):
    facts = defaultdict(set)

    def walk(value, path):
        ty = as_type(value)
        if path:
            empty = ((isinstance(value, str) and not value.strip()) or
                     (isinstance(value, (list, dict)) and not value))
            state = "null" if value is None else "empty" if empty else "nonempty"
            facts[path].add((ty, state))
        if isinstance(value, dict):
            for name, child in value.items():
                key = DYNAMIC.get(path, name)
                if path not in DYNAMIC and not SAFE_KEY.fullmatch(key):
                    raise ValueError("Unrecognised dynamic schema key; review collection contract")
                walk(child, f"{path}.{key}" if path else key)
        elif isinstance(value, list):
            for child in value:
                walk(child, path + "[]")
    walk(raw, "")
    return facts


def schema_stats(groups):
    stats = defaultdict(lambda: defaultdict(Counter))
    for group, rows in groups.items():
        for r in rows:
            for path, observations in event_paths(r["input"]).items():
                types = {t for t, _ in observations}
                states = {s for _, s in observations}
                counts = stats[path][group]
                counts["present"] += 1
                counts.update(states)
                counts["only_null"] += states == {"null"}
                counts["only_empty"] += states == {"empty"}
                counts["mixed"] += len(types) > 1
                counts["mixed_state"] += len(states) > 1
                counts.update("type." + t for t in types)
    fields = []
    for path, parts in sorted(stats.items()):
        types = sorted({k[5:] for cnt in parts.values() for k in cnt if k.startswith("type.")})
        counts = {}
        for group, rows in groups.items():
            cnt = parts.get(group, {})
            counts[group] = {k:cnt.get(k, 0) for k in (
                "present", "null", "empty", "nonempty", "only_null", "only_empty", "mixed", "mixed_state")}
            counts[group]["missing"] = len(rows)-counts[group]["present"]
            counts[group]["type_rows"] = {t:cnt.get("type."+t, 0) for t in types if cnt.get("type."+t, 0)}
        fields.append(dict(path=path, types=types, **field_info(path), counts=counts))
    return fields


def supported(row):
    return set(row["supported_tags"] if "supported_tags" in row else row["reference"]["supported_tags"])


def collisions(rows, split, view):
    buckets = defaultdict(list)
    for row in rows:
        raw = row["input"]
        if view == "sql_exact":
            key = raw["sql"]
        elif view == "sql_masked":
            key = masked_text(raw["sql"])
        elif view == "sql_template_values_exact":
            # Missing and explicit null are kept distinct. JSON type and occurrence order are preserved.
            key = json.dumps({k:raw[k] for k in ("sql", "template", "values") if k in raw},
                             sort_keys=True, ensure_ascii=False, allow_nan=False)
        else:
            raise ValueError("Unknown observation view")
        buckets[key].append(row)
    summary = Counter()
    combinations = Counter()
    for bucket in buckets.values():
        strict, acceptable = Counter(r["target"] for r in bucket), Counter(t for r in bucket for t in supported(r))
        assert all(r["target"] in supported(r) for r in bucket)
        summary["max_correct"] += max(strict.values())
        summary["max_supported_correct"] += max(acceptable.values())
        if len(strict) <= 1:
            continue
        summary["conflicting_keys"] += 1
        summary["conflicting_rows"] += len(bucket)
        combinations[" / ".join(sorted(strict))] += len(bucket)
        if max(acceptable.values()) == len(bucket):
            summary["compatible_conflicting_keys"] += 1
            summary["compatible_conflicting_rows"] += len(bucket)
        else:
            summary["incompatible_conflicting_keys"] += 1
            summary["incompatible_conflicting_rows"] += len(bucket)
    return dict(split=split, view=view, rows=len(rows), unique=len(buckets),
                **{k:summary[k] for k in ("conflicting_keys","conflicting_rows","compatible_conflicting_keys",
                  "compatible_conflicting_rows","incompatible_conflicting_keys","incompatible_conflicting_rows",
                  "max_correct","max_supported_correct")},
                strict_ceiling=summary["max_correct"]/len(rows), supported_ceiling=summary["max_supported_correct"]/len(rows),
                strict_conflict_combinations_rows=dict(sorted(combinations.items())))


def semantic_summary(rows):
    bindings = Counter()
    contracts = Counter()
    for row in rows:
        raw = row["input"]
        if raw.get("parameter_supplied") is False:
            bindings["explicit_driver_not_supplied"] += 1
        if raw.get("parameter_origin") == "scenario_provided":
            bindings["origin_scenario_provided"] += 1
        if raw.get("parameter_origin") == "provided":
            bindings["origin_provided"] += 1
        if raw.get("parameter_origin") == "recovered_from_sql":
            bindings["origin_recovered_from_sql"] += 1
        if raw.get("parameter_origin") == "unavailable":
            bindings["origin_unavailable"] += 1
        if raw.get("parameter_origin") == "not_applicable":
            bindings["origin_not_applicable"] += 1
        if isinstance(raw.get("policy"),dict) and bool(raw.get("policy")):
            contracts["nonempty_policy"] += 1
        if isinstance(raw.get("request"),dict) and bool(raw.get("request")):
            contracts["nonempty_request"] += 1
        if isinstance(raw.get("reference_evidence"),dict) and bool(raw.get("reference_evidence")):
            contracts["nonempty_journal"] += 1
    return dict(classes=dict(sorted(Counter(r["target"] for r in rows).items())),
                multilabel_rows=sum(len(supported(r))>1 for r in rows),
                binding_counts=dict(sorted(bindings.items())), context_counts=dict(sorted(contracts.items())))


def main(out=OUT):
    db = Storage()
    db.config["options"] = (db.config.get("options", "")+" -c default_transaction_read_only=on").strip()
    train, dev = load_training(db), load_validation(db)
    releases = admitted_releases()
    diag = read_scoring_events(db, releases, read_observations(db, releases))
    groups = {g:[] for g in GROUPS}
    for split, rows in (("train", train), ("open", dev)):
        for r in rows:
            source = "superviz" if r["input"]["application"].lower() in PUBLIC_DOMAINS else "context"
            groups[split+"_"+source].append(r)
    groups["diagnostic"] = diag
    if {group:len(rows) for group,rows in groups.items()} != EXPECTED:
        raise ValueError("Cohort membership changed")
    fields = schema_stats(groups)
    raw_roots = sorted({f["path"] for f in fields if "." not in f["path"] and "[" not in f["path"]})
    assert set(raw_roots) == INFO.keys() | DIAG.keys()
    populations = {"train":train, "open":dev, **groups}
    result = dict(groups=EXPECTED, summary={group:semantic_summary(rows) for group,rows in populations.items()},
        roots=raw_roots, fields=fields,
        collisions=[collisions(rows, name, view) for name,rows in populations.items()
                    for view in ("sql_exact","sql_masked","sql_template_values_exact")],
        definitions={
          "unit":"Одно событие. Обследованы только raw input на входе указанной ветки исследования. Выходы моделей, эталонная разметка и вспомогательные SQL-колонки не являются путями.",
          "present":"В событии найден хотя бы один экземпляр пути. Включает явный null и пустые значения.",
          "missing":"В событии нет ни одного экземпляра пути, включая случаи отсутствующего, пустого или null родителя.",
          "null":"Есть хотя бы один экземпляр с JSON null. Для элементов параметров не всегда означает SQL NULL.",
          "empty":"Есть хотя бы один экземпляр с пустой либо пробельной строкой, объектом {} или списком []. Число 0 и false считаются заполненными.",
          "nonempty":"Есть хотя бы один экземпляр с непустым значением, включая 0 и false. Для объекта/списка оценивается сам контейнер, независимо от заполненности потомков.",
          "mixed":"Внутри одного события путь имел более одного JSON/Python-типа с раздельным учётом int и float. mixed_state считает смешение null/empty/nonempty.",
          "array":"Индекс списка заменён на []. Событие учитывается максимум один раз на путь и категорию, поля null/empty/nonempty могут пересекаться. only_null и only_empty эксклюзивны. Для исключительного числа пустых либо отсутствующих полезных значений использовать N−nonempty.",
          "dynamic":"В registers ключом является название лаборатории ({lab}); в policy.measurands ключом является величина ({measure}). Имена взяты из данных, поэтому пути объединены. request.*, policy.* и visible.* обозначают поля контрактов и сохранены отдельно. Другие словари не сворачиваются.",
          "types":"type_rows показывает число событий с данным типом. Набор типов внутри группы не подразумевает смешение типов внутри одной строки.",
          "sql_exact":"Совпадение исходной строки SQL посимвольно, без нормализации или выполнения.",
          "sql_masked":"Та же маскировка, что в train_mysql_grouped.masked_text: SQL-токены, нормализованные идентификаторы и литералы, сохранение структуры. Только SQL, без шаблона.",
          "sql_template_values_exact":"Совпадение тройки сырой SQL, точный шаблон, список значений с сохранением типов и пропусков. Статус привязки и прочий контекст не входят.",
          "strict_ceiling":"Доля строк, которую максимально можно объяснить на этой выборке постоянным ответом для каждой группы одинаковых входов. Сумма максимальных частот основного класса по группам, делённая на размер выборки. Не метрика модели, не прогноз качества.",
          "supported_ceiling":"Для каждой группы выбирается один ответ, который входит в допустимые метки наибольшего числа строк. Обобщение не проверяется.",
          "conflicting":"Два разных основных класса для одинакового входа. compatible означает, что всему такому набору подходит один общий допустимый класс, incompatible — ни одного. Это не доказательство ошибки разметки.",
          "grouping":"Superviz – приложения из PUBLIC_DOMAINS в официальных загрузчиках train и open. Диагностические группы объединены в исходную независимо допущенную выборку. Одна строка в отдельной роли, совпадения считаются внутри роли.",
        })
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print("Aggregated", sum(EXPECTED.values()), "rows,", len(raw_roots), "root fields,", len(fields), "paths.")


if __name__ == "__main__":
    main()
