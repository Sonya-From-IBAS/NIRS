"""Audit literal authored pairs. This script reads SQL and never constructs a query."""
from collections import Counter, defaultdict
from pathlib import Path
import argparse
import hashlib
import json
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "data/scenarios"))
sys.path.insert(0, str(ROOT / "src"))
from mysql_privilege_delegation_scope_300.verify import Action, Tokens, require
from sql_views import lex, views

# MySQL 8.4 Reference Manual, Keywords and Reserved Words (entries marked R).
RESERVED = frozenset("""ACCESSIBLE ADD ALL ALTER ANALYZE AND AS ASC ASENSITIVE BEFORE BETWEEN BIGINT BINARY BLOB BOTH BY CALL
CASCADE CASE CHANGE CHAR CHARACTER CHECK COLLATE COLUMN CONDITION CONSTRAINT CONTINUE CONVERT CREATE
CROSS CUBE CUME_DIST CURRENT_DATE CURRENT_TIME CURRENT_TIMESTAMP CURRENT_USER CURSOR DATABASE
DATABASES DAY_HOUR DAY_MICROSECOND DAY_MINUTE DAY_SECOND DEC DECIMAL DECLARE DEFAULT DELAYED DELETE
DENSE_RANK DESC DESCRIBE DETERMINISTIC DISTINCT DISTINCTROW DIV DOUBLE DROP DUAL EACH ELSE ELSEIF
EMPTY ENCLOSED ESCAPED EXCEPT EXISTS EXIT EXPLAIN FALSE FETCH FIRST_VALUE FLOAT FLOAT4 FLOAT8 FOR
FORCE FOREIGN FROM FULLTEXT FUNCTION GENERATED GET GRANT GROUP GROUPING GROUPS HAVING HIGH_PRIORITY
HOUR_MICROSECOND HOUR_MINUTE HOUR_SECOND IF IGNORE IN INDEX INFILE INNER INOUT INSENSITIVE INSERT INT
INT1 INT2 INT3 INT4 INT8 INTEGER INTERSECT INTERVAL INTO IO_AFTER_GTIDS IO_BEFORE_GTIDS IS ITERATE
JOIN JSON_TABLE KEY KEYS KILL LAG LAST_VALUE LATERAL LEAD LEADING LEAVE LEFT LIKE LIMIT LINEAR LINES
LOAD LOCALTIME LOCALTIMESTAMP LOCK LONG LONGBLOB LONGTEXT LOOP LOW_PRIORITY MASTER_BIND
MASTER_SSL_VERIFY_SERVER_CERT MATCH MAXVALUE MEDIUMBLOB MEDIUMINT MEDIUMTEXT MIDDLEINT
MINUTE_MICROSECOND MINUTE_SECOND MOD MODIFIES NATURAL NOT NO_WRITE_TO_BINLOG NTH_VALUE NTILE NULL
NUMERIC OF ON OPTIMIZE OPTIMIZER_COSTS OPTION OPTIONALLY OR ORDER OUT OUTER OUTFILE OVER PARTITION
PERCENT_RANK PRECISION PRIMARY PROCEDURE PURGE QUALIFY RANGE RANK READ READS READ_WRITE REAL RECURSIVE
REFERENCES REGEXP RELEASE RENAME REPEAT REPLACE REQUIRE RESIGNAL RESTRICT RETURN REVOKE RIGHT RLIKE
ROW ROWS ROW_NUMBER SCHEMA SCHEMAS SECOND_MICROSECOND SELECT SENSITIVE SEPARATOR SET SHOW SIGNAL
SMALLINT SPATIAL SPECIFIC SQL SQLEXCEPTION SQLSTATE SQLWARNING SQL_BIG_RESULT SQL_CALC_FOUND_ROWS
SQL_SMALL_RESULT SSL STARTING STORED STRAIGHT_JOIN SYSTEM TABLE TABLESAMPLE TERMINATED THEN TINYBLOB
TINYINT TINYTEXT TO TRAILING TRIGGER TRUE UNDO UNION UNIQUE UNLOCK UNSIGNED UPDATE USAGE USE USING
UTC_DATE UTC_TIME UTC_TIMESTAMP VALUES VARBINARY VARCHAR VARCHARACTER VARYING VIRTUAL WHEN WHERE WHILE
WINDOW WITH WRITE XOR YEAR_MONTH ZEROFILL""".split())


class AccessTokens(Tokens):
    def unqualified_name(self):
        require(self.current.upper() not in RESERVED, f"unquoted reserved identifier {self.current!r}")
        return self.name()

    def role(self):
        name = self.name(account=True)
        if not self.accept("@"):
            return name, "%"
        host = self.name(account=True).lower()
        require(host in {"localhost", "127.0.0.1", "::1", "%"}, "unexpected catalogue role")
        return name, host

    def account(self):
        user = self.name(account=True)
        self.expect("@")
        host = self.name(account=True).lower()
        require(host in {"localhost", "127.0.0.1", "::1"}, "expected local account")
        return user, host

    def privilege_item(self):
        right = self.pop().upper()
        if right == "GRANT":
            self.expect("OPTION")
            return "GRANT OPTION", None
        require(right in {"SELECT", "INSERT", "UPDATE", "DELETE", "ALTER", "INDEX", "REFERENCES"},
                f"unknown table privilege {right}")
        if not self.accept("("):
            return right, None
        require(right in {"SELECT", "INSERT", "UPDATE", "REFERENCES"}, "invalid column privilege")
        cols = self.list_of(self.unqualified_name)
        self.expect(")")
        return right, cols


def action(sql):
    t = AccessTokens(sql)
    verb = t.pop().upper()
    require(verb in {"GRANT", "REVOKE"}, "expected privilege assignment or revocation")
    obj, rights, roles, option = (), (), (), ""
    if t.current.upper() in {"GRANT", "SELECT", "INSERT", "UPDATE", "DELETE", "ALTER", "INDEX", "REFERENCES"}:
        # A single statement may request several rights at distinct column granularity.
        items = [t.privilege_item()]
        while t.accept(","):
            items.append(t.privilege_item())
        require(len(dict(items)) == len(items), "duplicate privilege")
        rights = tuple(sorted(items))
        require(verb == "REVOKE" or "GRANT OPTION" not in dict(rights), "unexpected GRANT OPTION item")
        t.expect("ON")
        table_word = t.accept("TABLE")
        schema = t.unqualified_name()
        t.expect(".")
        table = t.object_part()
        require(schema != "*", "outside local catalogue")
        require(table != "*" or not (table_word or any(cols for _, cols in rights)), "invalid schema-level form")
        obj = schema, table
    else:
        roles = t.list_of(t.role)
    t.expect("TO" if verb == "GRANT" else "FROM")
    recipients = t.list_of(t.account)
    if t.accept("WITH"):
        require(verb == "GRANT", "unexpected delegation on revocation")
        option = "ADMIN" if roles else "GRANT"
        t.expect(option)
        t.expect("OPTION")
    t.expect(";")
    require(not t.current, "more than one statement")
    return Action(verb, obj, rights, roles, recipients, option)


def mechanism(op):
    if op.option:
        return "delegation"
    if op.scope == "schema":
        return "schema_scope"
    return "write"


def source_rows(path):
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    if path.suffix == ".jsonl":
        for line_no, line in enumerate(lines, 1):
            yield line_no, json.loads(line)
    else:
        statements = [(i, s) for i, s in enumerate(lines, 1) if s.strip()]
        require(len(statements) % 2 == 0, f"{path.name}: incomplete pair")
        for i in range(0, len(statements), 2):
            n, legit = statements[i]
            _, privilege = statements[i + 1]
            yield n, {"legit": legit, "privilege": privilege}


def run(paths):
    texts, concrete, pairs, classes, scenarios = set(), set(), set(), Counter(), Counter()
    masks, core, pair_shapes, paired_logic = defaultdict(Counter), defaultdict(Counter), Counter(), Counter()
    first_words, observations = defaultdict(Counter), []
    lengths = defaultdict(list)
    class_masks = defaultdict(set)
    mechanism_shapes = defaultdict(set)
    markers = defaultdict(Counter)
    for path in paths:
        for line_no, row in source_rows(path):
            try:
                if path.suffix == ".jsonl":
                    require(row["basis"].strip() and row["family"].strip(), "missing rationale or family")
                normal, positive = (action(row[label]) for label in ("legit", "privilege"))
                require(normal.recipients == positive.recipients, "recipients differ within the pair")
                if normal.roles or positive.roles:
                    require(normal.roles == positive.roles, "roles differ within the pair")
                else:
                    require(normal.object[0] == positive.object[0], "schemas differ within the pair")
                    if normal.scope == positive.scope == "table":
                        require(normal.object == positive.object, "named tables differ within the pair")
                shapes = []
                group = mechanism(positive)
                for lab, op in (("legit", normal), ("privilege", positive)):
                    sql = row[lab]
                    require(op.label == lab and op.scope != "server", "policy disagrees with label or scope")
                    require(sql not in texts and op not in concrete, "duplicate SQL or concrete administrative action")
                    texts.add(sql)
                    concrete.add(op)
                    mask = views(sql)["masked"]
                    shapes.append(mask)
                    masks[mask][lab] += 1
                    core[op.signature(False)][lab] += 1
                    first_words[op.verb][lab] += 1
                    classes[lab] += 1
                    lengths[lab].append(len(sql))
                    class_masks[group, lab].add(mask)
                    mechanism_shapes[group, lab].add(op.signature(False))
                    for marker, present in (("schema_wildcard", op.scope == "schema"),
                                            ("multiple_grantees", len(op.recipients) > 1),
                                            ("explicit_delegation", bool(op.option)),
                                            ("withdraw_delegation", "GRANT OPTION" in dict(op.rights)),
                                            ("column_privilege", any(cols for _, cols in op.rights))):
                        if present:
                            markers[marker][lab] += 1
                    observations.append((lab, mask, {t.text.upper() for t in lex(sql) if t.kind == "word"}))
                require(shapes[0] != shapes[1], "the model cannot distinguish this pair after masking")
                uid = hashlib.sha256((row["legit"] + "\0" + row["privilege"]).encode()).hexdigest()
                require(uid not in pairs, "repeated pair")
                pairs.add(uid)
                pair_shapes[tuple(shapes)] += 1
                paired_logic[normal.signature(False), positive.signature(False)] += 1
                scenarios[group] += 1
            except (ValueError, KeyError, AssertionError, StopIteration) as error:
                raise ValueError(f"{path.name}:{line_no}: {error}") from error
    words = sorted(set.union(*(o[2] for o in observations)))
    scores = []
    for word in words:
        hits = sum((word in items) == (lab == "privilege") for lab, _, items in observations)
        scores.append((max(hits, len(observations) - hits), word))
    signatures_by_class = {lab: len({s for l, s, _ in observations if l == lab}) for lab in classes}
    return {"pairs": len(pairs), "by_label": dict(classes), "pairs_by_scenario": dict(scenarios),
            "unique_sql": len(texts), "unique_concrete_actions": len(concrete),
            "unique_model_masks": len(masks), "distinct_masks_by_class": signatures_by_class,
            "cross_label_model_masks": sum(len(labels) > 1 for labels in masks.values()),
            "distinct_pair_masks": len(pair_shapes), "most_frequent_pair_mask": max(pair_shapes.values()),
            "distinct_policy_shapes_ignoring_names_and_list_lengths": len(core),
            "distinct_pair_shapes_ignoring_names_and_list_lengths": len(paired_logic),
            "cross_label_policy_shapes": sum(len(labels) > 1 for labels in core.values()),
            "structural_coverage": {g: {l: {"masks": len(class_masks[g,l]), "policy_shapes": len(mechanism_shapes[g,l])}
                                        for l in classes} for g in scenarios},
            "length_in_characters": {l: {"min":min(v),"median":median(v),"max":max(v)} for l,v in lengths.items()},
            "marker_counts": markers,
            "first_word_by_label": first_words, "best_single_word_in_sample": max(scores),
            "files_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", type=Path)
    args = parser.parse_args()
    paths = args.paths or sorted(HERE.glob("pilot_*.jsonl"))
    print(json.dumps(run(paths), ensure_ascii=False, indent=2))
