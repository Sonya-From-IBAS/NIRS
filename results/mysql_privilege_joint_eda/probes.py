"""Fixed single-statement EDA probes. Fit on train and report on validation."""
import hashlib
import random
import re
from collections import Counter, defaultdict
from functools import lru_cache

from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier


SCENARIOS = ("readonly", "delegation", "scope")
KEYWORDS = set("GRANT REVOKE SELECT UPDATE INSERT DELETE USAGE OPTION ADMIN WITH ON TABLE TO FROM".split())
TOKEN = re.compile(r"""\s+|\x60(?:[^\x60\x00]|\x60\x60)*\x60|'(?:[^'\x00]|'')*'|"(?:[^"\x00]|"")*"|[\w$]+|[.,@();*]""")


@lru_cache(maxsize=8192)
def pseudonym(name):
    seed = int.from_bytes(hashlib.sha256(name.encode()).digest()[:8])
    rng = random.Random(seed)
    return "".join(rng.choice("abcdefghijklmnopqrstuvwxyz") if c.isalpha() else c for c in name)


def rename(sql, opaque):
    """Keep SQL syntax, quotes and localhost. Pseudonyms also preserve string lengths."""
    pieces = TOKEN.findall(sql)
    if "".join(pieces) != sql:
        raise ValueError("unrecognized SQL token")
    for i, token in enumerate(pieces):
        if token.isspace() or token in ".,@();*" or token.upper() in KEYWORDS:
            continue
        quoted = token[0] in "'\x60\""
        name = token[1:-1] if quoted else token
        if name != "localhost":
            new_name = pseudonym(name) if opaque else "ident"
            pieces[i] = token[0] + new_name + token[0] if quoted else new_name
    return "".join(pieces)


def identifiers(action, with_fields):
    names = {f"account={a}@{h}": 1 for a, h in action.recipients}
    names.update({f"role={a}@{h}": 1 for a, h in action.roles})
    for kind, name in zip(("schema", "table"), action.object):
        if name != "*":
            names[f"{kind}={name}"] = 1
    if with_fields:
        names.update(Counter("col=" + col for _, cols in action.rights for col in cols or ()))
    return names


def surface(sql):
    return {"length": len(sql), "spaces": sql.count(" "), "newlines": sql.count("\n"),
            "commas": sql.count(","), "open_parens": sql.count("("),
            "backticks": sql.count("\x60"), "quoted_accounts": sql.count("@"),
            "quotes": sql.count("'"), "upperfirst": int(sql[0].isupper())}


def metric(rows, predictions):
    labels = [r.label == "privilege" for r in rows]
    paired = defaultdict(list)
    for r, y, predicted in zip(rows, labels, predictions):
        paired[r.pair].append(y == predicted)
    if any(len(sides) != 2 for sides in paired.values()):
        raise ValueError("a paired metric requires both statements")
    tn, fp, fn, tp = map(int, confusion_matrix(labels, predictions, labels=[0, 1]).ravel())
    return dict(correct=tn + tp, n=len(rows), tn=tn, fp=fp, fn=fn, tp=tp,
                recall=tp / (tp + fn), macro_f1=float(f1_score(labels, predictions, average="macro")),
                pairs_ok=sum(all(v) for v in paired.values()), pairs_total=len(paired))


def by_scenario(rows, predictions):
    out = {"all": metric(rows, predictions)}
    for scenario in SCENARIOS:
        subset = [(r, p) for r, p in zip(rows, predictions) if r.scenario == scenario]
        selected, pred = zip(*subset)
        out[scenario] = metric(selected, pred)
    return out


def text_model():
    return make_pipeline(TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=2, lowercase=True),
                         LinearSVC(C=1, dual=True, random_state=42, max_iter=10000))


def name_model():
    return make_pipeline(DictVectorizer(), LogisticRegression(C=1, solver="liblinear", random_state=42,
                                                              max_iter=1000))


def fit_predict(model, train, validation, feature):
    model.fit([feature(r) for r in train], [int(r.label == "privilege") for r in train])
    return model.predict([feature(r) for r in validation])


def run(rows):
    """Use only the two development splits. The rule and estimators never receive pair metadata."""
    train = [r for r in rows if r.split == "train"]
    val = [r for r in rows if r.split == "validation"]
    tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=30, random_state=42)
    projections = {
        "names": (name_model(), lambda r: identifiers(r.action, False)),
        "names_cols": (name_model(), lambda r: identifiers(r.action, True)),
        "surface": (make_pipeline(DictVectorizer(), tree), lambda r: surface(r.sql)),
        "raw": (text_model(), lambda r: r.sql),
        "masked": (text_model(), lambda r: rename(r.sql, False)),
    }
    results = {}
    for name, (model, feature) in projections.items():
        predicted = fit_predict(model, train, val, feature)
        results[name] = by_scenario(val, predicted)
        if name == "raw":
            results[name]["errors"] = [
                {"record_id": r.record_id, "pair_id": r.pair, "scenario": r.scenario,
                 "family": r.family, "actual": r.label, "predicted": "privilege" if p else "legit"}
                for r, p in zip(val, predicted) if p != (r.label == "privilege")
            ]
            renamed = model.predict([rename(r.sql, True) for r in val])
            results[name]["renamed"] = by_scenario(val, renamed)
            changes = [r for r, p, q in zip(val, predicted, renamed) if p != q]
            results[name]["prediction_changes"] = len(changes)
            results[name]["changed_by_scenario"] = dict(Counter(r.scenario for r in changes))
    results["policy"] = by_scenario(val, [r.action.label == "privilege" for r in val])

    omission = {}
    for scenario in SCENARIOS:
        reduced = [r for r in train if r.scenario != scenario]
        heldout = [r for r in val if r.scenario == scenario]
        omission[scenario] = {}
        for name in ("raw", "masked"):
            predicted = fit_predict(text_model(), reduced, heldout, projections[name][1])
            omission[scenario][name] = metric(heldout, predicted)
    return {"validation": results, "withheld_scenario_validation": omission}
