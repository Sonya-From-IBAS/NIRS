"""Freeze the five-class Regex detector on train, then evaluate the committed rules."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
import subprocess

from mysql_ml_data import (
    BALANCED_RELEASE, BUNDLE_SHA256, TARGET_VERSION, _aligned_partition, _check_release,
    counts, load_development, load_open_diagnostic,
)
from mysql_ml_evaluation import CLASSES, class_metrics, evaluate_partition
from mysql_ml_tuning import atomic_write
from report_mysql_ml_v3 import NAMES, PARTS, number, percent, table
from storage import ROOT, Storage


RESULT = ROOT / "results/mysql_regex_v3"
ML_PREDICTIONS = ROOT / "results/mysql_ml_v3/predictions.csv.gz"
RULE_SOURCES = (
    "src/rule_detectors.py", "src/mysql_regex_access.py", "src/mysql_regex_obfuscation.py",
    "src/superviz_observed_parameters.py", "src/sql_views.py",
)


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def source_hash(data):
    return sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def rule_signature():
    from rule_detectors import VERSION, PRIORITY, RULE_REASONS
    return {
        "version": VERSION, "class_priority": list(PRIORITY), "rules": RULE_REASONS,
        "release": BALANCED_RELEASE, "bundle_sha256": BUNDLE_SHA256, "target_version": TARGET_VERSION,
        "source_sha256_lf": {name: source_hash((ROOT / name).read_bytes()) for name in RULE_SOURCES},
    }


def load_train(store):
    with store.connect() as conn:
        _check_release(conn)
        return _aligned_partition(conn, "train")


def score_rules(truth, decisions, reasons):
    """Count both individual matches and the winning rule after applying priority."""
    truth, decisions = list(truth), list(decisions)
    stats = {rule: {"hits": 0, "correct_hits": 0, "selected": 0, "correct_selected": 0}
             for rule in reasons}
    no_match, conflict_classes = Counter(), Counter()
    multi_rule, matched = 0, 0
    for label, decision in zip(truth, decisions, strict=True):
        hits = decision.all_hits
        if (len(set(hits)) != len(hits) or not set(hits) <= stats.keys()
                or bool(hits) != decision.matched):
            raise ValueError("Invalid rule match trace")
        if not hits:
            if decision.label != "legit" or decision.rule_id is not None:
                raise ValueError("Invalid fallback decision")
            no_match[label] += 1
            continue
        if decision.rule_id not in hits or decision.rule_id.split(".")[0] != decision.label:
            raise ValueError("Selected rule and class disagree")
        matched += 1
        multi_rule += len(hits) > 1
        classes = sorted({hit.split(".")[0] for hit in hits})
        if len(classes) > 1:
            conflict_classes[" + ".join(classes)] += 1
        for rule in hits:
            stats[rule]["hits"] += 1
            stats[rule]["correct_hits"] += rule.split(".")[0] == label
        record = stats[decision.rule_id]
        record["selected"] += 1
        record["correct_selected"] += decision.label == label
    for record in stats.values():
        record["hit_precision"] = record["correct_hits"] / record["hits"] if record["hits"] else None
    return {
        "rows": len(truth), "matched": matched, "no_match": no_match.total(),
        "fallback_by_target": dict(no_match), "multiple_rules": multi_rule,
        "cross_class_conflicts": conflict_classes.total(), "conflicts_by_classes": dict(conflict_classes),
        "rules": stats,
    }


def decisions_for(partition):
    from rule_detectors import classify
    return [classify(row["sql_text"]) for row in partition.inputs]


def membership_hash(part):
    rows = sorted((row["sql_sha256"], row["group_id"], row["target_class"], row["target_basis"])
                  for row in part.labels)
    return sha256(json_bytes(rows)).hexdigest()


WITNESS_FEATURES = ("statements", "select_blocks", "projection_width", "direct_columns",
                    "keyword_join", "keyword_where", "aggregate_calls", "function_nodes",
                    "parenthesis_depth", "file_outputs")


def training_examples(part, decisions, rules):
    """Pick a correctly classified positive and nearby correctly classified control on train."""
    if part.split != "train":
        raise ValueError("Rule examples must come from train")
    positives = defaultdict(list)
    controls, by_group, by_group_command = [], defaultdict(list), defaultdict(list)
    shapes, commands = [], []
    for i, (row, label, decision) in enumerate(zip(part.inputs, part.labels, decisions, strict=True)):
        features = row["features"]
        command = features["command"]
        commands.append(command)
        shapes.append(tuple(features[key] for key in WITNESS_FEATURES))
        if label["target_class"] != decision.label:
            continue
        if decision.matched:
            for hit in decision.all_hits:
                if hit.partition(".")[0] == decision.label:
                    positives[hit].append(i)
        elif label["target_class"] == "legit":
            controls.append(i)
            by_group[label["group_id"]].append(i)
            by_group_command[label["group_id"], command].append(i)

    evidence = {}
    for rule in rules:
        if not positives[rule]:
            evidence[rule] = {"status": "no_correct_hit"}
            continue

        def positive_priority(index):
            row = part.labels[index]
            group = row["group_id"]
            return (decisions[index].rule_id != rule,
                    not bool(by_group_command[group, commands[index]]), not bool(by_group[group]),
                    row["sql_sha256"])

        positive = min(positives[rule], key=positive_priority)
        pos = part.labels[positive]
        item = {"positive_sql_sha256": pos["sql_sha256"], "selected_on_positive": decisions[positive].rule_id == rule,
                "status": "no_correct_legit_control"}
        evidence[rule] = item
        if not controls:
            continue
        pool = by_group[pos["group_id"]] or controls

        def control_distance(index):
            different = sum(a != b for a, b in zip(shapes[positive], shapes[index], strict=True))
            return commands[index] != commands[positive], different, part.labels[index]["sql_sha256"]

        control = min(pool, key=control_distance)
        # Matching structural fields rank candidates. This is not a semantic equivalence check.
        changed_command, different, control_hash = control_distance(control)
        item.update(status="paired", control_sql_sha256=control_hash,
                    same_group=pos["group_id"] == part.labels[control]["group_id"],
                    same_command=not changed_command, equal_structure_fields=len(WITNESS_FEATURES) - different)
    return {"structure_fields": list(WITNESS_FEATURES), "rules": evidence}


def summarize_training(store):
    part = load_train(store)
    if part.split != "train":
        raise ValueError("Rule development may only read train")
    signature = rule_signature()
    truth = [row["target_class"] for row in part.labels]
    decisions = decisions_for(part)
    return {
        "signature": signature, "membership_sha256": membership_hash(part),
        "train": {**counts(part.labels), "excluded_ambiguous": part.excluded_ambiguous,
                  "overall": class_metrics(truth, [d.label for d in decisions]),
                  "examples": training_examples(part, decisions, signature["rules"]),
                  "matches": score_rules(truth, decisions, signature["rules"])},
    }


def freeze(store, folder):
    manifest = summarize_training(store)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "freeze.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != manifest:
            raise ValueError("A different ruleset or training summary is already frozen in this directory")
        return manifest
    # Exclusive publication also guards against two simultaneous freeze commands.
    with path.open("xb") as file:
        file.write(json_bytes(manifest))
    return manifest


def git(*args):
    result = subprocess.run(["git", "-c", f"safe.directory={ROOT.as_posix()}", "-C", str(ROOT), *args],
                            capture_output=True)
    if result.returncode:
        raise ValueError(f"Git could not verify the committed freeze: {result.stderr.decode(errors='replace')}")
    return result.stdout


def committed_freeze(folder):
    """Check the committed manifest and every rule dependency before loading held-out rows."""
    path = folder.resolve() / "freeze.json"
    relative = path.relative_to(ROOT).as_posix()
    current = path.read_bytes()
    revision = git("log", "-1", "--format=%H", "--", relative).decode().strip()
    if not revision or source_hash(git("show", f"{revision}:{relative}")) != source_hash(current):
        raise ValueError("Commit the train freeze and rules before evaluation")
    manifest = json.loads(current)
    signature = rule_signature()
    if manifest["signature"] != signature:
        raise ValueError("The live rules, class priority or pinned release differ from the train freeze")
    for name, digest in signature["source_sha256_lf"].items():
        if source_hash(git("show", f"{revision}:{name}")) != digest:
            raise ValueError(f"Rule source {name} differs from the commit containing the freeze")
    return manifest, revision


def read_ml(parts, path):
    expected = {(part.split, row["sql_sha256"]): row for part in parts for row in part.labels}
    indexed = {}
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["split"], row["sql_sha256"]
            ref = expected.get(key)
            if ref is None or key in indexed:
                raise ValueError("Unexpected or duplicate ML prediction")
            if any(row[k] != str(ref[k]) for k in ("group_id", "target_basis", "target_class")):
                raise ValueError("ML prediction truth/group differs from the database")
            values = {name: row[name] for name in NAMES}
            if not set(values.values()) <= set(CLASSES):
                raise ValueError("Invalid class among the ML predictions")
            indexed[key] = values
    if indexed.keys() != expected.keys():
        raise ValueError("Missing ML prediction for the common evaluation set")
    return indexed


def paired_results(part, decisions, ml):
    comparisons = {}
    truth = [row["target_class"] for row in part.labels]
    for name in NAMES:
        predicted = [ml[part.split, row["sql_sha256"]][name] for row in part.labels]
        # A cascade may override ML only on an explicit match. Count both scenarios.
        score = {"both_correct": 0, "regex_only_correct": 0, "ml_only_correct": 0, "both_wrong": 0,
                 "matched_fixes": 0, "matched_regressions": 0, "disagreements": 0}
        by_rule = {}
        for actual, regex, model in zip(truth, decisions, predicted, strict=True):
            pair = regex.label == actual, model == actual
            key = {(True, True): "both_correct", (True, False): "regex_only_correct",
                   (False, True): "ml_only_correct", (False, False): "both_wrong"}[pair]
            score[key] += 1
            score["disagreements"] += regex.label != model
            score["matched_fixes"] += regex.matched and key == "regex_only_correct"
            score["matched_regressions"] += regex.matched and key == "ml_only_correct"
            if regex.matched:
                rule = by_rule.setdefault(regex.rule_id, {"selected": 0, "fixes": 0, "regressions": 0})
                rule["selected"] += 1
                rule["fixes"] += key == "regex_only_correct"
                rule["regressions"] += key == "ml_only_correct"
        comparisons[name] = {**score, "ml_macro_f1": class_metrics(truth, predicted)["macro_f1"],
                             "overrides_by_rule": by_rule}
    return comparisons


def evaluate(store, folder):
    manifest, revision = committed_freeze(folder)
    train, validation = load_development(store)
    if membership_hash(train) != manifest["membership_sha256"]:
        raise ValueError("Training membership has changed since the freeze")
    diagnostic = load_open_diagnostic(store, train, validation)
    parts = (validation, diagnostic)
    ml = read_ml(parts, ML_PREDICTIONS)
    result = {"freeze_commit": revision, "release": BALANCED_RELEASE, "target_version": TARGET_VERSION,
              "ml_predictions_sha256": sha256(ML_PREDICTIONS.read_bytes()).hexdigest(), "splits": {}}
    csv_output = io.StringIO(newline="")
    writer = csv.writer(csv_output, lineterminator="\n")
    writer.writerow(("split", "sql_sha256", "group_id", "target_basis", "target_class", "prediction",
                     "matched", "rule_id", "all_hits", "reason"))
    from rule_detectors import classify
    for part in parts:
        decisions = decisions_for(part)
        scored = evaluate_partition(train, part, [d.label for d in decisions],
                                    predict_rows=lambda rows: [classify(r["sql_text"]).label for r in rows])
        scored["matches"] = score_rules((r["target_class"] for r in part.labels), decisions,
                                        manifest["signature"]["rules"])
        scored["ml_comparison"] = paired_results(part, decisions, ml)
        result["splits"][part.split] = scored
        for row, d in zip(part.labels, decisions, strict=True):
            writer.writerow([part.split, row["sql_sha256"], row["group_id"], row["target_basis"],
                             row["target_class"], d.label, int(d.matched), d.rule_id, "|".join(d.all_hits), d.reason])
    atomic_write(folder / "predictions.csv.gz", gzip.compress(csv_output.getvalue().encode(), mtime=0))
    atomic_write(folder / "evaluation.json", json_bytes(result))
    plot_recall(result, folder / "recall_by_class.png")
    atomic_write(folder / "README.md", report(result, manifest).encode())
    return result


def plot_recall(result, path):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    fig = Figure(figsize=(8, 4), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    for (split, title), offset, color in zip(PARTS.items(), [-0.18, 0.18], ["#225588", "#4b8c76"], strict=True):
        metrics = result["splits"][split]["overall"]["per_class"]
        values = [metrics[label]["recall"] for label in CLASSES]
        bars = ax.barh([i + offset for i in range(len(CLASSES))], values, height=0.32, color=color, label=title)
        ax.bar_label(bars, labels=[percent(v) for v in values], fontsize=8, padding=4)
    ax.set_yticks(range(len(CLASSES)), labels=CLASSES)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.15)
    ax.set_xticks([0, .25, .5, .75, 1])
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=.2)
    ax.set_title("Полнота Regex по пяти классам MySQL")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.11), ncols=2, frameon=False)
    fig.savefig(path, dpi=160, facecolor="white", metadata={"Software": "NIRS Regex study"})


def report(result, manifest):
    splits = result["splits"]
    signature = manifest["signature"]
    sections = [
        "# Проверка многоклассового Regex-детектора MySQL",
        f"Выпуск `{result['release']}`. Правила `{signature['version']}` зафиксированы "
        f"на {manifest['train']['rows']} обучающих запросах в коммите `{result['freeze_commit'][:12]}`. "
        "При нескольких совпадениях первым проверяется класс обфускации. "
        "При отсутствии совпадений детектор выдаёт `legit` и сохраняет этот признак для каскада.",
        "## Качество и покрытие",
    ]
    summary, per_class, comparisons, checks = [], [], [], []
    for label, item in [("Обучение", manifest["train"]), *[(PARTS[k], splits[k]) for k in PARTS]]:
        m, hits = item["overall"], item["matches"]
        summary.append([label, m["rows"], number(m["macro_f1"], 4), percent(m["accuracy"]),
                        f"{m['legit_false_positives']}/{m['per_class']['legit']['support']} ({percent(m['legit_fpr'])})",
                        hits["matched"], f"{hits['no_match']} ({percent(hits['no_match'] / hits['rows'])})",
                        hits["cross_class_conflicts"]])
    sections.append(table(["Выборка", "SQL", "Macro-F1", "Accuracy", "Ложные тревоги среди legit",
                           "С правилом", "Без совпадений", "Конфликты классов"], summary))
    for split, name in PARTS.items():
        item = splits[split]
        for label in CLASSES:
            m = item["overall"]["per_class"][label]
            per_class.append([name, label, m["support"], m["correct"], number(m["precision"]),
                              number(m["recall"]), number(m["f1"])])
        for model in NAMES:
            ml = item["ml_comparison"][model]
            comparisons.append([name, NAMES[model], number(ml["ml_macro_f1"], 4), ml["regex_only_correct"],
                                ml["ml_only_correct"], ml["both_wrong"], ml["matched_fixes"],
                                ml["matched_regressions"]])
        sqli = item["superviz26"]["sqli_without_comments"]
        pairs = item["superviz26"]["length_matched_comment_free"]
        new_forms = item["superviz26"]["new_to_train"]
        renames = item["neutral_rename"]
        flips = sum(value["flips"] for value in renames["by_rename"].values())
        unknown = item["by_target_basis"].get("obfuscation_unreviewed", {"called_obfuscated": 0, "rows": 0})
        checks.append([name, f"{sqli['correct']}/{sqli['rows']}", f"{pairs['both_correct']}/{pairs['pairs']}",
                       f"{new_forms['correct']}/{new_forms['rows']}", f"{flips}/{renames['tested']}",
                       f"{unknown['called_obfuscated']}/{unknown['rows']}"])
    sections.extend(["## Метрики по классам", table(["Выборка", "Класс", "Всего", "Верно",
                     "Precision", "Recall", "F1"], per_class)])
    sections.append("![Полнота Regex по классам на валидации и диагностике](recall_by_class.png)")
    for split, label in PARTS.items():
        m = splits[split]["overall"]
        sections.extend([f"### Матрица ошибок · {label.lower()}", table(["Эталон / прогноз", *CLASSES],
                         [[key, *row] for key, row in zip(CLASSES, m["confusion_matrix"], strict=True)])])
    sections.extend([
        "## Сравнение с тремя ML-моделями",
        "Все прогнозы сопоставлены по разделу, хешу SQL, группе и эталонной метке. "
        "Последние две колонки показывают, сколько ошибок исправило бы и сколько правильных "
        "ответов испортило бы преимущество Regex перед ML при явном совпадении правила.",
        table(["Выборка", "Модель", "Macro-F1 ML", "Верен только Regex", "Верна только ML", "Ошиблись оба",
               "Исправлено явным правилом", "Испорчено явным правилом"], comparisons),
        "## Дополнительные проверки",
        table(["Выборка", "SQLi без комментариев, верно", "Оба ответа верны, пар",
               "Новая форма Superviz26, верно", "Смены ответа / переименования",
               "Ответ obfuscated / непроверенная обфускация"], checks),
        "Последняя колонка относится к записям, для которых разметчик установил только тип операции. "
        "В обучающей части подтверждённая обфускация представлена скрытыми формами штатных действий. "
        "64 независимых контрольных запроса переноса зарезервированы для этапа 5.",
        "## Срабатывания правил",
        "Числитель показывает совпадения с эталонным классом правила, знаменатель — все его срабатывания, "
        "в том числе до разрешения конфликта. Один запрос может войти в несколько строк.",
    ])
    rules = []
    for rule in sorted(signature["rules"]):
        row = [f"`{rule}`", signature["rules"][rule]]
        for split in PARTS:
            stats = splits[split]["matches"]["rules"][rule]
            row.append(f"{stats['correct_hits']}/{stats['hits']} ({percent(stats['hit_precision'])})")
        rules.append(row)
    sections.append(table(["Правило", "Основание", *PARTS.values()], rules))
    sections.append("В [фиксации правил](freeze.json) для каждого правила с верным срабатыванием "
                    "приведены хеши обучающего примера и правильно распознанного штатного запроса. "
                    "Приоритет выбора контроля — общая группа, команда и сходство структурных признаков. "
                    "Для пар из разных групп близость характеризует форму SQL.")
    sections.append("В `evaluation.json` для каждой ML-модели по выбранному правилу приведены число "
                    "срабатываний, исправленных решений и добавленных ошибок (`overrides_by_rule`).")
    sections.append("[Фиксация правил и обучение](freeze.json) · [Прогнозы по ID](predictions.csv.gz) · "
                    "[Все метрики и конфликты](evaluation.json)")
    return "\n\n".join(sections) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("inspect-train", help="Summarize training errors and matches without freezing")
    for command in ("freeze", "evaluate"):
        commands.add_parser(command).add_argument("--output", type=Path, default=RESULT)
    args = parser.parse_args()
    store = Storage()
    if args.command == "inspect-train":
        print(json.dumps(summarize_training(store)["train"], ensure_ascii=False, indent=2))
    elif args.command == "freeze":
        manifest = freeze(store, args.output)
        print(f"Frozen {manifest['train']['rows']} training decisions: {args.output / 'freeze.json'}")
    else:
        evaluate(store, args.output)
        print(f"Evaluation completed: {args.output / 'README.md'}")


if __name__ == "__main__":
    main()
