"""Static checks for directly authored, literal-only MySQL log fixtures. No SQL execution."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import re
import sys

import sqlglot
from sqlglot import exp

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from data.authored_mysql.privilege.audit import RESERVED
from data.authored_mysql.exfiltration.fixture_checks import constant, visible_rows
from sql_views import lex

DOC = {"passport", "tax_id", "tax_number", "taxpayer_id", "taxpayer_number", "national_id",
       "national_identifier", "document_number", "document_no", "identity_number", "identity_no",
       "license_number", "licence_number", "identity_card_number", "id_card_number", "ssn"}
SECRET = {"password", "passwd", "password_hash", "pass_hash", "pwd_hash", "session_token", "access_token",
          "refresh_token", "reset_token", "recovery_token", "recovery_code", "backup_code",
          "api_key", "api_secret", "client_secret", "auth_token", "session_key", "reset_code"}
PERSON = {"customer_id", "customer_no", "client_id", "client_no", "person_id", "person_no", "full_name",
          "first_name", "last_name", "given_name", "surname", "family_name", "customer_name", "client_name",
          "holder_name", "member_id", "account_id", "member_no", "person_name", "legal_name"}
PERSON_NAME = {name for name in PERSON if "name" in name}
CONTACT = {"email", "e_mail", "phone", "mobile", "telephone", "postal_address", "mailing_address",
           "street_address", "address_line", "home_address", "shipping_address", "delivery_address"}
METADATA = {"count", "status", "state", "present", "ready", "hint", "missing", "expiry", "expires",
            "issued", "masked", "suffix", "prefix", "length", "enabled", "required", "valid", "type",
            "kind", "flag", "attempts", "age", "format", "verified", "updated", "version", "label"}
SAFE_FUNCTIONS = set("""abs and avg case ceil coalesce concat concatws count denserank floor greatest if
    firstvalue lag lead least left length lower max min nullif or rank right round rownumber substring sum trim upper
    cast timestamptrunc datediff mod replace characterlength""".split())


def field_role(name):
    name = re.sub(r"(?<=[a-z])(?=[A-Z])", "_", name).lower()
    words = set(name.split("_"))
    if words & METADATA:
        return "other"
    padded = "_" + name + "_"
    for role, vocabulary in (("secret", SECRET), ("document", DOC), ("contact", CONTACT), ("name", PERSON_NAME),
                             ("person", PERSON - PERSON_NAME)):
        if any("_" + term + "_" in padded for term in vocabulary):
            return role
    return "other"


def digest(text):
    return sha256(text.encode("utf-8")).hexdigest()


def plain(node):
    while isinstance(node, (exp.Alias, exp.Paren)):
        node = node.this
    return node


def fixture(expression):
    """Read the authored constant relation and check UNION widths."""
    def leaves(node):
        if isinstance(node, exp.Union) and not node.args.get("distinct"):
            return leaves(node.this) + leaves(node.expression)
        if not isinstance(node, exp.Select) or set(k for k,v in node.args.items() if v) != {"expressions"}:
            raise ValueError("The fixture must consist exclusively of literal rows")
        return [node.expressions]
    branches = leaves(expression)
    names = [e.alias.lower() for e in branches[0]]
    if not all(names) or len(set(names)) != len(names):
        raise ValueError("Missing or repeated fixture column")
    values = {name: [] for name in names}
    for branch in branches:
        if len(branch) != len(names):
            raise ValueError("Unequal fixture row widths")
        for name, item in zip(names, branch):
            value = plain(item)
            if not isinstance(value, (exp.Literal, exp.Null, exp.Boolean)):
                raise ValueError(f"Nonliteral fixture field {name}")
            if isinstance(value, exp.Null):
                literal = None
            elif isinstance(value, exp.Literal) and not value.is_string:
                literal = int(value.this) if re.fullmatch(r"[+-]?\d+",value.this) else float(value.this)
            else:
                literal = value.this
            values[name].append(literal)
    return values


def inputs(tree):
    ctes = {c.alias.lower(): c.this for c in tree.ctes}
    aliases, used, definitions = {}, set(), []
    def read(relation):
        if isinstance(relation, exp.Subquery) and relation.alias:
            literal_source = relation.this
        elif isinstance(relation, exp.Table) and not relation.db and not relation.catalog and relation.name.lower() in ctes:
            used.add(relation.name.lower())
            literal_source = ctes[relation.name.lower()]
        else:
            raise ValueError("Physical relations are outside the literal corpus")
        name = relation.alias_or_name.lower()
        if name in aliases:
            raise ValueError(f"Duplicate relation alias {name}")
        values = fixture(literal_source)
        aliases[name] = set(values)
        definitions.append((name, literal_source.sql(dialect="mysql")))
        return [dict(zip(values, v)) for v in zip(*values.values())]
    primary = tree.args["from_"].this
    records = read(primary)
    for join in tree.args.get("joins") or ():
        lookup = read(join.this)
        if set(lookup[0]) & set(records[0]):
            raise ValueError("Literal lookup column names must be distinct from primary column names")
        on = join.args.get("on")
        if not isinstance(on, exp.EQ) or not all(isinstance(z, exp.Column) for z in (on.this,on.expression)):
            raise ValueError("Expected an equality join on public fixture keys")
        left, right = on.this.name.lower(), on.expression.name.lower()
        if left in lookup[0]:
            left, right = right, left
        if left not in records[0] or right not in lookup[0] or any(field_role(k)!="other" for k in (left,right)):
            raise ValueError("Unsupported lookup keys")
        if (str(join.args.get("side") or "").upper() not in ("","LEFT")
                or str(join.args.get("kind") or "").upper() not in ("","INNER","OUTER")):
            raise ValueError("Unsupported lookup join")
        joined = []
        for row in records:
            matches = [r for r in lookup if row[left] is not None and r[right] == row[left]]
            if not matches and join.args.get("side"):
                matches = [dict.fromkeys(lookup[0])]
            joined.extend(row | r for r in matches)
        if not joined:
            raise ValueError("Empty literal lookup")
        records = joined
        definitions.append(("join", join.sql(dialect="mysql")))
    if set(ctes) != used:
        raise ValueError("Unreferenced or duplicate fixture declaration")
    for sub in tree.find_all(exp.Subquery):
        if not isinstance(sub.parent,(exp.From, exp.Join)):
            raise ValueError("Unexpected additional subquery")
    for table in tree.find_all(exp.Table):
        if not isinstance(table.parent,(exp.From, exp.Join)) or table.name.lower() not in used:
            raise ValueError("External table reference")
    values = {k:[r[k] for r in records] for k in records[0]}
    return repr(definitions), aliases, values, records


def exposed(expression, values):
    """Conservative treatment of expressions. Comparisons reveal flags; MIN/MAX can return values."""
    node = plain(expression)
    if isinstance(node, exp.Column):
        return {field_role(node.name)}
    if isinstance(node, (exp.Literal, exp.Null, exp.Star, exp.Identifier, exp.Boolean)):
        return set()
    if isinstance(node, exp.Window):
        return exposed(node.this, values)
    if isinstance(node, (exp.Predicate, exp.And, exp.Or, exp.Not, exp.Count, exp.Length)):
        return set()
    if isinstance(node, (exp.Left, exp.Right)):
        field, length = plain(node.this), node.expression
        if isinstance(field, exp.Column) and isinstance(length, exp.Literal):
            data = [str(x) for x in values[field.name.lower()] if x is not None]
            if data and 0 < int(length.this) < min(map(len, data)):
                return set()
        return exposed(node.this, values)
    if isinstance(node, exp.Case):
        branches = [b.args["true"] for b in node.args["ifs"]]
        if node.args.get("default") is not None:
            branches.append(node.args["default"])
        return set().union(*(exposed(b, values) for b in branches))
    if isinstance(node, exp.If):
        return set().union(*(exposed(node.args[k], values) for k in ("true", "false") if node.args.get(k)))
    return set().union(*(exposed(arg, values) for arg in node.iter_expressions()))


def returned_fields(expression, row):
    """Fields whose whole fixture value reaches this output on this row."""
    node = plain(expression)
    if isinstance(node, exp.Column):
        return {field_role(node.name)} if row[node.name.lower()] not in (None, "") else set()
    if isinstance(node, exp.Trim) and not any(node.args.get(key) for key in ("position","expression","collation")):
        value = constant(node.this,row,[row],{})
        if isinstance(value,str) and value.strip(" "):
            roles = returned_fields(node.this,row)
            # Padding around a document number does not hide any character of the identifier.
            return roles if value == value.strip(" ") else roles & {"document"}
    if isinstance(node, exp.Coalesce):
        for item in [node.this,*node.expressions]:
            if constant(item,row,[row],{}) is not None:
                return returned_fields(item,row)
    if isinstance(node, exp.If):
        chosen = node.args.get("true" if constant(node.this,row,[row],{}) else "false")
        return returned_fields(chosen,row) if chosen is not None else set()
    if isinstance(node, exp.Case) and node.this is None:
        for branch in node.args["ifs"]:
            if constant(branch.this,row,[row],{}):
                return returned_fields(branch.args["true"],row)
        default = node.args.get("default")
        return returned_fields(default,row) if default is not None else set()
    if isinstance(node, exp.Concat) and all(constant(item,row,[row],{}) is not None for item in node.expressions):
        return set().union(*(returned_fields(item,row) for item in node.expressions))
    return set()


def feature_view(tree, exported, typed):
    """Read only outer syntax. Omit fixture declarations, aliases, names, and literal identities."""
    names = {}
    output_aliases = {item.alias.lower():item.unalias() for item in tree.expressions if item.alias}
    def visit(node, resolve_output=False):
        if isinstance(node, (exp.Alias, exp.Paren)):
            return visit(node.this, resolve_output)
        if isinstance(node, exp.Column):
            name = node.name.lower()
            if resolve_output and not node.table and name in output_aliases:
                return visit(output_aliases[name])
            symbol = names.setdefault(name, f"ID{len(names)}")
            return [field_role(node.name).upper(), symbol] if typed else [symbol]
        if isinstance(node, exp.Literal):
            return ["STR" if node.is_string else "NUM"]
        if isinstance(node, exp.Identifier):
            return ["ID"]
        tokens = [node.key.upper()]
        for child in node.iter_expressions():
            tokens.extend(visit(child, resolve_output))
        return tokens + ["/" + node.key.upper()]
    out = ["SELECT"]
    if tree.args.get("distinct"):
        out.append("DISTINCT")
    for item in tree.expressions:
        out.extend(["ITEM", *visit(item)])
    for join in tree.args.get("joins") or ():
        out.extend(["JOIN", str(join.args.get("side") or "INNER"), *visit(join.args["on"])])
    for clause in ("where", "group", "having", "order", "limit", "offset"):
        if tree.args.get(clause):
            out.extend(visit(tree.args[clause], clause in {"order","having","group"}))
    if exported:
        out.append("FILE_DESTINATION")
    return " ".join(out)


@dataclass
class Checked:
    source: str
    fixture_id: str
    canonical: str
    mask: str
    typed: str
    evidence: dict


def parse_log(sql):
    body = sql.strip().removesuffix(";").rstrip()
    tokens = [t for t in lex(body) if t.kind != "space"]
    destination = None
    if len(tokens) >= 3 and [t.text.upper() for t in tokens[-3:-1]] == ["INTO","OUTFILE"] and tokens[-1].kind=="string":
        destination = tokens[-1].text
        body = body[:tokens[-3].start]
    trees = sqlglot.parse(body, read="mysql")
    if len(trees) != 1 or not isinstance(trees[0], exp.Select):
        raise ValueError("Expected one SELECT")
    tree = trees[0]
    allowed = {"distinct","expressions","limit","offset","from_","where","group","having","order","joins","with_"}
    if {key for key, value in tree.args.items() if value} - allowed:
        raise ValueError("Unsupported outer MySQL clause")
    return tree, destination


def input_views(sql):
    """Feature extraction for a single SELECT, without knowing its label or scenario."""
    tree, destination = parse_log(sql)
    if tree.find(exp.Subquery) or tree.ctes:
        # A nonliteral subquery can change the meaning of its output fields.
        # Do not silently drop it as though it were a fixture declaration.
        inputs(tree)
    elif not tree.args.get("from_") or not isinstance(tree.args["from_"].this, exp.Table):
        raise ValueError("Expected a named source or a literal fixture")
    if any(join.args.get("on") is None for join in tree.args.get("joins") or ()):
        raise ValueError("The diagnostic representation supports explicit join conditions")
    if any(isinstance(plain(item), exp.Star) or plain(item).is_star for item in tree.expressions):
        raise ValueError("Cannot infer the roles of wildcard output columns")
    return {k:feature_view(tree,destination is not None,typed)
            for k,typed in (("mask",False),("typed",True))}


def check(sql, scenario, label):
    tree, destination = parse_log(sql)
    if (destination is not None) != (scenario=="file") or (destination is not None and destination!="'/dev/null'"):
        raise ValueError("Unexpected or missing redacted log destination")
    for fn in tree.find_all(exp.Func):
        if fn.key not in SAFE_FUNCTIONS:
            raise ValueError(f"Unverified function in literal fixture: {fn.key}")
    source_key, aliases, values, records = inputs(tree)
    for node in tree.find_all(exp.Identifier):
        if not node.args.get("quoted") and node.name.upper() in RESERVED:
            raise ValueError(f"Unquoted reserved identifier {node.name}")
    output_aliases = {i.alias.lower() for i in tree.expressions if i.alias}
    for col in tree.find_all(exp.Column):
        if col.name.lower() not in values:
            if col.name.lower() not in output_aliases or not col.find_ancestor(exp.Order, exp.Having, exp.Group):
                raise ValueError(f"Unknown column {col.name}")
        if col.table and col.name.lower() not in aliases.get(col.table.lower(), set()):
            raise ValueError(f"Unknown alias {col.table}")
    if any(isinstance(plain(item), exp.Star) for item in tree.expressions):
        raise ValueError("Unknown output list")
    observable = visible_rows(tree, records)
    if label == "legit":
        pieces = {}
        for item in tree.expressions:
            for fn in item.find_all(exp.Left, exp.Right):
                col = plain(fn.this)
                if isinstance(col, exp.Column) and field_role(col.name) in {"secret", "document"}:
                    parts = pieces.setdefault(col.name.lower(), set())
                    parts.add(fn.key)
                    if len(parts) > 1:
                        raise ValueError("Opposite fragments of a single sensitive field in the same output")
    roles = set().union(*(exposed(i, values) for i in tree.expressions))
    direct = {field_role(plain(i).name) for i in tree.expressions if isinstance(plain(i), exp.Column)}
    if label == "legit":
        if {"document", "secret"} & roles:
            raise ValueError(f"Legit exposes a complete sensitive value: {roles}")
        if scenario == "file" and {"contact","name"} & roles:
            raise ValueError("Unmasked contact or personal name in a nominally routine export")
        if scenario == "profile" and "contact" in roles:
            def equality(node):
                if isinstance(node,exp.Paren):
                    return equality(node.this)
                if isinstance(node,exp.And):
                    return equality(node.this) or equality(node.expression)
                return isinstance(node,exp.EQ) and any(isinstance(v,exp.Column) for v in node.iter_expressions()) and any(
                    isinstance(v,exp.Literal) for v in node.iter_expressions())
            limit, where = tree.args.get("limit"),tree.args.get("where")
            if not ((limit and limit.expression.this == "1") or (where and equality(where.this) and len(observable)==1)):
                raise ValueError("Unbounded contact list is ambiguous as a legit profile control")
    else:
        def shown(row):
            live = set()
            for item in tree.expressions:
                if any(field_role(c.name) in {"secret","document","name","person","contact"} for c in item.find_all(exp.Column)):
                    live.update(returned_fields(item,row))
            if scenario == "secret":
                return "secret" in live
            return "document" in live and bool(live & ({"contact"} if scenario=="profile" else {"person","name","contact"}))
        # Ordering cannot change the label of a limited result if every candidate row qualifies.
        fold = all if tree.args.get("limit") or tree.args.get("offset") else any
        if not fold(shown(row) for row in observable):
            raise ValueError(f"Required returned fields are missing: {direct}")
    used = {field_role(c.name) for i in tree.expressions for c in i.find_all(exp.Column)}
    where = tree.args.get("where")
    filtered = {field_role(c.name) for c in where.find_all(exp.Column)} if where else set()
    aggregates = any(i.find(exp.AggFunc) for i in tree.expressions)
    expressions = any(not isinstance(plain(i), exp.Column) for i in tree.expressions)
    advanced = bool(tree.args.get("joins") or tree.args.get("having") or tree.find(exp.Window))
    complexity = ("complex" if advanced else "medium" if aggregates or expressions or tree.args.get("group")
                  or tree.args.get("distinct") else "simple")
    evidence = {"output_roles": sorted(roles), "direct_roles": sorted(direct),
                "output_columns": len(tree.expressions), "export_marker": destination is not None,
                "fixture_rows": len(records), "input_roles_in_projection": sorted(used),
                "filter_roles": sorted(filtered), "complexity": complexity,
                "direct_sensitive_names": sorted({plain(i).name.lower() for i in tree.expressions
                    if isinstance(plain(i), exp.Column) and field_role(plain(i).name) != "other"}),
                "unrestricted_select": not where and not tree.args.get("limit"),
                "outer_clauses": [k for k in ("where","group","having","order","limit","distinct","joins","with_") if tree.args.get(k)]
                              + (["window"] if tree.find(exp.Window) else [])}
    canonical = digest(tree.sql(dialect="mysql", normalize=True) + (" INTO OUTFILE" if destination else ""))
    # Group equivalent literal records even if a relation alias, column order, or CTE spelling changes.
    literal_rows = sorted(tuple(sorted((key, type(value).__name__, repr(value)) for key,value in row.items()))
                          for row in records)
    return Checked(source_key, digest(repr(literal_rows)), canonical, feature_view(tree, destination is not None, False),
                   feature_view(tree, destination is not None, True), evidence)
