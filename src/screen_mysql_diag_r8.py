"""Screen the eight neutral diagnostic contracts before creating any closed events."""
import argparse
import csv
import json
import re
from collections import defaultdict

from lark import Lark, Tree

from audit_mysql_batch_contract_reservations import audit_contracts, reference_rules
from audit_mysql_o13_isolation import _prompt_screen
from audit_mysql_p10_isolation import _archive, _integer_slots, _mysql
from check_mysql_study_validation_split import _contract_checks
from mysql_superviz_registry import install_snapshot
from prepare_mysql_joint_split import HASH_TYPES, read_csv, signatures
from storage import ROOT, Storage, file_hash
from train_mysql_grouped import as_json


DIRECTORY = ROOT / "data/scenarios/mysql_diagnostic_batch_v1"
DESIGN = DIRECTORY / "r8_contracts.json"
OUTPUT = DIRECTORY / "r8_screen.json"
GROUPED = ROOT / "results/mysql_grouped_split"
LEDGERS = (
    "results/mysql_admission/members.csv.gz", "results/mysql_grouped_split/superviz_members.csv.gz",
    "results/mysql_superviz_split/source_roles.csv.gz", "results/mysql_admission/masking_crosswalk.csv",
)

# Only the read grammar used by these contracts is accepted. Identifiers are intentionally
# lowercase and qualified; parameters can only occur as equality operands in a predicate.
PARSER = Lark(r"""
    start: with_clause? query
    with_clause: "WITH" cte ("," cte)*
    cte: NAME "AS" "(" query ")"
    query: "SELECT" cols "FROM" relation join* where_clause? ordering?
    cols: col ("," col)*
    col: NAME "." NAME
    relation: NAME "AS" NAME | "(" query ")" "AS" NAME
    join: "JOIN" relation "ON" comparison
    where_clause: "WHERE" condition ("AND" condition)*
    ?condition: comparison | col "IN" "(" query ")" | "EXISTS" "(" query ")"
    comparison: col "=" (col | SLOT)
    ordering: "ORDER" "BY" sortby ("," sortby)*
    sortby: col DESC?
    SLOT: "?"
    DESC: "DESC"
    NAME: /[a-z][a-z0-9_]*/
    %import common.WS
    %ignore WS
""", parser="lalr")


def check_column_scopes(tree, app):
    """Resolve each projected/joined/sorted column against immutable source or CTE schemas."""
    header = {"request_no", "revision_no", "snapshot_no"}
    manifest = {"snapshot_no", "ordinal", "document_no"}
    docs = {"document_no", "section_key", "section_payload", "source_kind", "source_epoch", "captured_tick"}
    catalog = {app+"_requests": header, app+"_manifest": manifest, app+"_documents": docs,
               app+"_snapshot_parts": manifest | docs, app+"_request_parts": header | manifest | docs}

    def query(node, outer):
        scopes = dict(outer)
        local = set()

        def relation(item):
            source, alias = item.children
            alias = str(alias)
            if alias in local:
                raise ValueError(f"Duplicate alias: {alias}")
            local.add(alias)
            if isinstance(source, Tree):
                columns = query(source, {})
            else:
                if str(source) not in catalog:
                    raise ValueError(f"Unknown source or forward CTE reference: {source}")
                columns = catalog[str(source)]
            scopes[alias] = columns

        def resolve(item):
            if not isinstance(item, Tree):
                return
            if item.data == "query":
                query(item, scopes)
            elif item.data == "col":
                alias, column = map(str, item.children)
                if column not in scopes.get(alias, set()):
                    raise ValueError(f"Unknown column or alias: {alias}.{column}")
            else:
                for child in item.children:
                    resolve(child)

        projection, first, *clauses = node.children
        relation(first)
        for clause in clauses:
            if clause.data == "join":
                other, predicate = clause.children
                relation(other)
                resolve(predicate)
            else:
                resolve(clause)
        resolve(projection)
        return {str(c.children[-1]) for c in projection.children}

    if len(tree.children) == 2:
        for cte in tree.children[0].children:
            name, inner = cte.children
            if str(name) in catalog:
                raise ValueError(f"Duplicate source or CTE: {name}")
            catalog[str(name)] = query(inner, {})
    query(tree.children[-1], {})


def check_forms(design):
    contracts = design["contracts"]
    if (design["dialect"] != "mysql-8.4" or len(contracts) != 8 or
            [b["name"] for b in design["bindings"]] != ["request_no", "revision_no"] or
            any(b["type"] != "INT" or b["position"] != i for i,b in enumerate(design["bindings"], 1))):
        raise ValueError("Unexpected dialect, cohort or binding declaration")
    keys, owners, bound_shapes = defaultdict(set), {}, set()
    probes = []
    binding = re.compile(r"\b([a-z]+)\.(request_no|revision_no) = \?")
    for contract in contracts:
        family, app, op = (contract[k] for k in ("family", "application", "operation"))
        if contract["intended_role"] != "diagnostic" or not contract["distinguishing_case"]:
            raise ValueError("Missing novelty or diagnostic scope")
        for field in ("family", "application"):
            keys[field].add(contract[field])
        keys["operation"].add((app, op))
        if [f["difficulty"] for f in contract["forms"]] != ["easy", "medium", "hard"]:
            raise ValueError("Each operation needs all three difficulties")
        for form in contract["forms"]:
            text = form["sql"]
            tree = PARSER.parse(text)
            check_column_scopes(tree, app)
            outer = tree.children[-1]
            columns = [str(c.children[-1]) for c in outer.children[0].children]
            ordering = outer.children[-1]
            if ordering.data != "ordering":
                raise ValueError("Missing stable result ordering")
            directions = [" ".join([str(sort.children[0].children[-1]), *map(str, sort.children[1:])])
                          for sort in ordering.children]
            slots = binding.findall(text)
            if (columns != contract["projection"] or directions != contract["order_keys"]
                    or not _integer_slots(text) or len(slots) != text.count("?") or len(slots) != 2
                    or slots[0][0] != slots[1][0] or [k for _, k in slots] != ["request_no", "revision_no"]):
                raise ValueError(f"Unexpected result columns, ordering or parameter lineage: {form['id']}")
            relations = {str(r.children[0]) for r in tree.find_data("relation") if not isinstance(r.children[0], Tree)}
            ctes = {str(c.children[0]) for c in tree.find_data("cte")}
            allowed = {app + "_" + suffix for suffix in ("requests", "manifest", "documents", "request_parts", "snapshot_parts")}
            if not relations - ctes or not (relations - ctes <= allowed):
                raise ValueError("Cross-operation relation or undeclared view")
            levels = {"easy": {app+"_request_parts"}, "medium": {app+"_requests", app+"_snapshot_parts"},
                      "hard": {app+"_requests", app+"_manifest", app+"_documents"}}
            if relations - ctes != levels[form["difficulty"]]:
                raise ValueError("SQL scope does not match the declared complexity")
            neutral = text.replace("?", "13579", 1).replace("?", "2468", 1)
            raw, bound = signatures(text), signatures(neutral)
            if raw[2] in owners or bound[2] in bound_shapes:
                raise ValueError(f"Repeated masked form in {family}: {form['id']}")
            owners[raw[2]] = form["id"]
            bound_shapes.add(bound[2])
            for kind, a, b in zip(HASH_TYPES, raw, bound, strict=True):
                keys[kind].update((a, b))
            probes.append({"input": {"template": text, "sql": neutral}})
    if len(owners) != 24 or len(set(owners.values())) != 24:
        raise ValueError("Incomplete form identities")
    return keys, probes


def check_ledgers(keys):
    prior = json.loads((DIRECTORY / "o14_read_forms.json").read_bytes())["precollection_screen"]["checked_ledgers"]
    expected = {r["path"]:(r["rows"], r["file_sha256"]) for r in prior}
    reports, historical_exacts = [], set()
    for name in LEDGERS:
        path = ROOT / name
        rows, checksum = read_csv(path), file_hash(path)
        if expected[name] != (len(rows), checksum):
            raise ValueError("Existing source ledger changed: " + name)
        available = {kind: [prefix+kind for prefix in ("sql_", "template_") if prefix+kind in rows[0]]
                     for kind in HASH_TYPES}
        hits = sum(any(row[col] in keys[kind] for kind, names in available.items() for col in names)
                   for row in rows)
        if name in LEDGERS[:2]:
            historical_exacts.update(r["sql_sha"] for r in rows)
        reports.append(dict(path=name, file_sha256=checksum, rows=len(rows), hits=hits,
                            fingerprint_columns=[key for names in available.values() for key in names]))
    return historical_exacts, reports


def audit_designs(design, keys):
    paths = design["semantic_catalogs"]
    if not len(paths) == len(set(paths)):
        raise ValueError("Repeated semantic register")
    with (ROOT / paths[0]).open(encoding="utf-8-sig", newline="") as stream:
        quotas = list(csv.DictReader(stream, delimiter="\t"))
    study = json.loads((ROOT / paths[1]).read_bytes())
    applications = keys["application"]
    names = {op for _,op in keys["operation"]}
    historical = json.loads((ROOT / paths[2]).read_bytes())["applications"]
    historical += json.loads((ROOT / paths[3]).read_bytes())["contracts"]
    historical.extend(json.loads((ROOT / path).read_bytes()) for path in paths[4:6])
    overlap = sum(bool(set(r["applications"].split(",")) & applications) or r["family"] in keys["family"] for r in quotas)
    overlap += sum(r["application"] in applications or r["operation"] in names or
                   r.get("family", r.get("catalog_family")) in keys["family"] for r in historical)
    overlap += sum(r["application"] in applications or r["entitlement_operation"] in names or r["report_operation"] in names
                   for r in study["heldout_families"])
    overlap += sum(bool(set(fs) & keys["family"]) for fs in study["train_families"].values())
    working = GROUPED / "members.csv.gz"
    if file_hash(working) != json.loads((GROUPED / "audit.json").read_bytes())["membership_artifact"]:
        raise ValueError("Working membership ledger changed")
    return dict(explicit_working_or_reserved_collisions=overlap,
                semantic_input_sha256={p: file_hash(ROOT / p) for p in paths},
                working_members_sha256=file_hash(working), training=reference_rules(),
                historical_forms=_contract_checks(keys, read_csv(working)))


def screen(store=None):
    design = json.loads(DESIGN.read_bytes())
    keys, probes = check_forms(design)
    exacts, ledgers = check_ledgers(keys)
    designs = audit_designs(design, keys)
    with (store or Storage()).connect() as conn:
        conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        names = audit_contracts(conn, design["contracts"])
        mysql = _mysql(conn, keys, exacts, "__all_existing_releases__")
        archive = _archive(conn, probes, keys)
        llm = _prompt_screen(conn, keys)
    overlaps = ("exact_hits", "lex_hits", "shape_hits", "contract_hits", "unverified_normalization")
    concerns = [any(row["hits"] for row in ledgers), not names["clear"],
                designs["explicit_working_or_reserved_collisions"], any(mysql["template_hits"].values()),
                any(row[k] for row in mysql["by_release_and_role"] for k in overlaps),
                archive["exact_or_id_hits"], archive["lineage_or_operation_hits"], any(archive["normalized_hits"].values()),
                any(llm[role].get(k, 0) for role in ("inputs", "demonstrations") for k in HASH_TYPES)]
    return dict(admissible=not any(concerns), design_sha256=file_hash(DESIGN),
                forms=len(probes), distinct_unbound_shapes=len(probes), distinct_bound_shapes=len(probes),
                syntax="Parsed all templates with a local read-only subset of MySQL 8.4 syntax. No SQL sample executed.",
                design=designs, checked_ledgers=ledgers, identifiers=names, mysql=mysql, archive=archive,
                llm_fingerprints=llm,
                scope="Precollection contract, template and neutral binding checks; prospective event identities, parentage and final bindings require separate admission.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    report = screen()
    if not report["admissible"]:
        raise SystemExit("One or more precollection intersections or coverage failures; no screen frozen.")
    if args.save:
        install_snapshot(OUTPUT, as_json(report))
    print("Validated", report["forms"], "forms against", report["identifiers"]["release_count"], "prior releases.")
