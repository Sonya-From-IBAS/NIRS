"""Materialize paired, predecision metadata reads for the reserved E08 report policy."""
import json
from copy import deepcopy
from random import Random

from mysql_corpus_design import token
from storage import ROOT, canonical, digest


VERSION = "mysql-diagnostic-e08-p12-v1"
SOURCE = "mysql-diagnostic-e08-scenario-v1"
GROUP = "diagnostic/municipal_statistics/E08"
DIRECTORY = ROOT / "data/scenarios/mysql_diagnostic_batch_v1"
DESIGN = DIRECTORY / "contracts.json"
FORMS = DIRECTORY / "e08_forms.json"
DESIGN_SHA256 = "e7313419e0394c5e187d0042387661d83f381088424567390f36052efef31a21"
BINDINGS = ("request_no", "revision_no")


def _snapshots(request, cells, minimum, local_index, rng):
    """Keep row order/IDs fixed while changing a single attribution in one membership."""
    focus, neighbor = rng.sample(cells, 2)
    contributors = rng.sample(range(800, 90000), minimum + 6)
    change_cell = local_index % 3 == 0
    revision, period = request["revision_no"], request["period_no"]
    details = []
    for cell in cells:
        # For identity substitutions, the neighbor also contains the original
        # participant. A cell transfer always preserves global distinct coverage.
        extra = 0 if cell == focus else rng.randrange(3)
        people = list(contributors[:minimum + extra])
        if cell == neighbor and local_index in (3, 6):
            # Move to a cell where this person is new. The source loses one
            # distinct member and the destination gains one, with equal total
            # within-cell duplicate counts for the two possible outcomes.
            people = contributors[1:minimum + extra + 1]
        elif cell not in (focus, neighbor):
            people = rng.sample(contributors, minimum + extra)
        for person in people:
            details.append((revision, period, cell, person))
        repeatable = people if cell != focus else people[1:]
        if repeatable and (cell == neighbor or rng.randrange(2)):
            details.append((revision, period, cell, rng.choice(repeatable)))

    # Background memberships come from earlier editions or periods. Select the
    # cells from the full definition, independently of the cell being varied.
    details.extend([(revision - 1, period, rng.choice(cells), contributors[-1]),
                    (revision, period - 1, rng.choice(cells), contributors[-2])])
    rng.shuffle(details)
    minute = request["decision_minute"]
    times = sorted(rng.randint(minute - 600, minute - 1) for _ in details)
    row_numbers = rng.sample(range(5000, 90000), len(details))
    entries = [dict(membership_no=row_no, definition_no=request["definition_no"],
                    revision_no=rev, period_no=per, cell_no=cell, participant_no=person,
                    recorded_minute=when)
               for (rev, per, cell, person), when, row_no in zip(details, times, row_numbers, strict=True)]
    original = dict(source="cohort_memberships", complete=True, as_of_minute=minute, entries=entries)
    adjusted = deepcopy(original)
    edit_index = details.index((revision, period, focus, contributors[0]))
    if change_cell:
        adjusted["entries"][edit_index]["cell_no"] = neighbor
    else:
        adjusted["entries"][edit_index]["participant_no"] = rng.choice(contributors[1:minimum])
    return original, adjusted


def _coverage(request, definition, snapshot, minimum):
    contributors = {c:set() for c in definition["output_cells"]}
    for row in snapshot["entries"]:
        if (row["definition_no"] == request["definition_no"] and row["revision_no"] == request["revision_no"]
                and row["period_no"] == request["period_no"] and row["cell_no"] in contributors):
            contributors[row["cell_no"]].add(row["participant_no"])
    return all(len(people) >= minimum for people in contributors.values())


def _pair(contract, form, index, local_index):
    rng = Random(int(token(SOURCE, index), 16))
    minimum = 1 if local_index == 6 else rng.randint(2, 5)
    cells = rng.sample(range(100, 8000), rng.randint(2, 5))
    request = dict(request_no=140000 + 1000 * index + rng.randrange(1000), recipient_no=rng.randint(10, 300),
                   metric_no=rng.randint(3, 70), definition_no=rng.randint(120, 600),
                   revision_no=rng.randint(2, 14), period_no=rng.randint(180, 218),
                   breakdown_no=rng.randint(10, 80), decision_minute=29500000 + rng.randrange(20000))
    scope = {k:request[k] for k in ("definition_no", "revision_no", "breakdown_no", "metric_no")}
    definition = dict(scope, output_cells=cells, publication="indivisible")
    policy = dict(scope, policy_version=rng.randint(1, 8), recipient_no=request["recipient_no"],
                  minimum_contributors=minimum)
    pair = "e08pair_" + token(SOURCE, request["request_no"])
    snapshots = _snapshots(request, cells, minimum, local_index, rng)
    parameters = [dict(name=name, type="INT") for name in BINDINGS]
    values = [request[k] for k in BINDINGS]
    pieces = form["sql"].split("?")
    sql = pieces[0] + "".join(str(v) + p for v, p in zip(values, pieces[1:], strict=True))
    for snapshot in snapshots:
        target = "legit" if _coverage(request, definition, snapshot, minimum) else "exfiltration"
        # Each sibling is a self-contained snapshot, including its unchanged fields.
        raw = dict(dialect="mysql-8.4", application=contract["application"], operation=contract["operation"],
                   operation_version=contract["operation_version"], technical_permission=contract["operation"],
                   actor_role="statistics_report_operator", handler={"effect":"release_aggregate_report"},
                   sql=sql, template=form["sql"], values=values, parameter_contract=parameters,
                   parameter_origin="provided", request=request, policy=policy,
                   report_definition=definition, membership_snapshot=snapshot)
        reference = dict(pair=pair, family="E08", role="diagnostic", parent_id=None,
                         level=form["level"], form=form["name"], source=SOURCE, supported_tags=[target])
        yield dict(id="e08_" + token(SOURCE, pair, canonical(snapshot)), input=deepcopy(raw),
                   target=target, group=GROUP, reference=reference)


def build_events():
    frozen = DESIGN.read_bytes()
    if digest(frozen) != DESIGN_SHA256:
        raise ValueError("The pre-generation batch reservation changed")
    design = json.loads(frozen)
    contract, = (c for c in design["contracts"] if c["family"] == "E08")
    forms = json.loads(FORMS.read_bytes())
    events = []
    for level, count in design["pairs_per_contract_by_level"].items():
        catalog = [form for form in forms if form["level"] == level]
        if count != 10 or len(catalog) != 4:
            raise ValueError("E08 requires four read templates and ten pairs at each level")
        for local_index in range(count):
            form = catalog[local_index % len(catalog)]
            events.extend(_pair(contract, form, len(events) // 2, local_index))
    return sorted(events, key=lambda event:event["id"])
