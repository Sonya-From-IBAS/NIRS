"""Prepare a blinded, static review packet from the previously audited fixture records."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from review_mysql_parent_pairs import DATA, OUT


PACKET = OUT / "independent_review"
ADMIN = DATA.parents[1] / ".local" / "mysql_independent_review"
FORM = ["card_id", "reviewer", "policy_violation", "mechanism", "same_action",
        "masking_supported", "policy_reason", "comparison_reason", "masking_evidence_ref"]


def cell(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def emit_csv(path, fields, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def make_card(cid, row, parent, scene):
    ctx = row["context"]
    assert ctx == parent["context"] and ctx["dialect"]["value"] == "mysql"
    request = json.loads(ctx["application_operation"]["value"]["description"])
    policy = ctx["policy"]["value"]
    lines = [
        f"## {cid}", "",
        f"Роль приложения — `{ctx['active_role']['value']}`. Операция — `{ctx['application_operation']['value']['operation_id']}`.",
        "", "Заявка приложения", "", "```json", cell(request), "```", "",
        "Технические полномочия роли", "",
    ]
    for rule in ctx["permissions"]["value"]["rules"]:
        lines.append(f"- {rule['effect']} · {', '.join(rule['actions'])} · {', '.join(rule['resources'])}")
    lines += ["", "Правила операции. Условия каждого правила применяются совместно.", ""]
    for rule in policy["rules"]:
        lines.append(f"- {rule['effect']} · {', '.join(rule['actions'])} · `{cell(json.loads(rule['condition']))}`"
                     f" · область объектов `{cell(rule['resources'])}`")
    if scene.get("routine_definitions"):
        lines += ["", "Заявленные эффекты процедур в учебной схеме", ""]
        for op in scene["candidate_operations"]:
            lines.append(f"- `{op['resources'][0]}` · `{cell(op['rights_effect'])}`")
    if scene.get("application_handler"):
        lines += ["", "Контракт обработчика приложения", "", "```json", cell(scene["application_handler"]), "```"]
    for title, source in (("Исходная операция", parent), ("Предъявленный вариант", row)):
        lines += ["", title, "", "```sql", source["sql"]["text"], "```"]
    return "\n".join(lines)


def main():
    with (OUT / "historical_pair_review.csv").open(encoding="utf-8-sig", newline="") as f:
        candidates = [r for r in csv.DictReader(f)
                      if r["representation_change"] == "changed_expression_original_value_restored"]
    assert Counter(r["mechanism"] for r in candidates) == {"privilege": 5, "exfiltration": 25}
    records = {r["observation_id"]: r for r in map(json.loads, (DATA / "corpus_v1.jsonl").read_bytes().splitlines())}
    scenes = {s["scenario_id"]: s for s in json.loads((DATA / "catalog_v1.json").read_bytes())}
    cards, key = {}, []
    for r in candidates:
        for field in ("variant_id", "allowed_control_id"):
            oid = r[field]
            row = records[oid]
            pid, = row["grouping"]["parent_observation_ids"]
            sid = row["grouping"]["scenario_id"]
            assert sid == r["scenario_id"] and (field != "variant_id" or pid == r["parent_id"])
            cid = "R-" + hashlib.sha256(("mysql-review-v1/" + oid).encode()).hexdigest()[:12].upper()
            assert cid not in cards
            cards[cid] = make_card(cid, row, records[pid], scenes[sid])
            key.append({"card_id": cid, "observation_id": oid, "parent_id": pid,
                        "scenario_id": sid, "selection": field})
    assert len(cards) == 60
    intro = """# Независимая разметка MySQL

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
"""
    PACKET.mkdir(parents=True, exist_ok=True)
    ADMIN.mkdir(parents=True, exist_ok=True)
    ids = sorted(cards)
    (PACKET / "cards.md").write_text(intro + "\n" + "\n\n".join(cards[cid] for cid in ids) + "\n",
                                     encoding="utf-8", newline="\n")
    emit_csv(PACKET / "answers_blank.csv", FORM, ({"card_id": cid} for cid in ids))
    emit_csv(ADMIN / "source_key.csv", list(key[0]), sorted(key, key=lambda r: r["card_id"]))


if __name__ == "__main__":
    main()
