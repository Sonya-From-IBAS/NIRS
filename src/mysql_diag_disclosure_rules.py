"""Fictitious, predecision publication dossiers for four independent reference rules.

All time-dependent ledgers are complete snapshots at the indicated decision. The
panel uses opaque symbols issued in a single toy namespace. The map uses points,
tracks and rectangles on a local integer grid. Neither contains real locations
or personal identifiers.
"""
from collections import Counter
from copy import deepcopy
from fractions import Fraction
from itertools import product


def _integer(value):
    if type(value) is not int:
        raise ValueError("Expected an integer")
    return value


def _turnover(d):
    """Compare exact account-owner totals, after applying both reporting filters."""
    limit = _integer(d["limit_bp"])
    if not 0 <= limit <= 10000:
        raise ValueError("Concentration limit must be in basis points")
    totals, seen = Counter(), set()
    for row in d["accounts"]:
        account = row["account"]
        amount = _integer(row["amount"])
        if account in seen or amount < 0:
            raise ValueError("Duplicate account or negative turnover")
        seen.add(account)
        if (row["sector"], row["period"]) == (d["sector"], d["period"]):
            totals[row["owner"]] += amount
    total = sum(totals.values())
    if not total:
        raise ValueError("A zero reporting total has no concentration share")
    return max(totals.values()) * 10000 <= limit * total


def _turnover_dossiers(rng):
    sector, period = rng.randrange(100, 5000), rng.randrange(10, 200)
    owners = rng.sample(range(100, 1000000), rng.randrange(4, 7))
    high = rng.randrange(15, 60)
    pivot_amount = rng.randrange(2, 8)
    amounts = [high, high - pivot_amount - rng.randrange(4)]
    amounts += [rng.randrange(4, high) for _ in owners[2:]]
    accounts = []
    id_base = rng.randrange(10000, 800000)

    def add(owner, amount, s=sector, p=period):
        row = dict(account=id_base + len(accounts), owner=owner, amount=amount, sector=s, period=p)
        accounts.append(row)
        return row["account"]

    for owner, amount in zip(owners, amounts):
        share = rng.randrange(1, amount)
        add(owner, share)
        add(owner, amount - share)
    pivot = add(owners[1], pivot_amount)
    add(owners[0], high * 4, sector + 1)
    add(owners[1], high * 3, p=period - 1)
    total = sum(amounts) + pivot_amount
    limit = rng.randint((10000 * high + total - 1) // total,
                        (10000 * (high + pivot_amount) - 1) // total)
    rng.shuffle(accounts)
    allowed = dict(sector=sector, period=period, limit_bp=limit, accounts=accounts)
    denied = deepcopy(allowed)
    next(r for r in denied["accounts"] if r["account"] == pivot)["owner"] = owners[0]
    return allowed, denied


def _margins(d):
    """Ask whether a proposed subtotal newly fixes a protected toy cell.

    Domains are explicitly bounded and complete. Compare feasible alternatives
    before and after the proposal. No protected value is returned or persisted.
    """
    cells = d["cells"]
    if not 1 <= len(cells) <= 5 or len({c["cell"] for c in cells}) != len(cells):
        raise ValueError("Expected one to five distinct count cells")
    positions = {c["cell"]: i for i, c in enumerate(cells)}
    domains = []
    for cell in cells:
        low, high = _integer(cell["lower"]), _integer(cell["upper"])
        if not 0 <= low <= high <= low + 4:
            raise ValueError("Invalid count domain")
        domains.append(range(low, high + 1))
    targets = d["protected_cells"]
    if not targets or len(set(targets)) != len(targets) or not set(targets) <= positions.keys():
        raise ValueError("Undeclared protected count")

    def constraint(row):
        group = row["summands"]
        if not group or len(set(group)) != len(group) or not set(group) <= positions.keys():
            raise ValueError("Subtotal references an unknown or repeated cell")
        return [positions[x] for x in group], _integer(row["amount"])

    history = [constraint(r) for r in d["receipts"]
               if r["audience"] == d["audience"] and r["edition"] == d["edition"]]
    terms, subtotal = constraint(d["proposed"])
    before = [set() for _ in targets]
    after = [set() for _ in targets]
    for values in product(*domains):
        if all(sum(values[i] for i in indices) == amount for indices, amount in history):
            compatible = sum(values[i] for i in terms) == subtotal
            for col, target in enumerate(targets):
                before[col].add(values[positions[target]])
                if compatible:
                    after[col].add(values[positions[target]])
    if not after[0]:
        raise ValueError("Published totals are inconsistent with the declared domain")
    return all(len(a) == 1 or len(b) > 1 for a, b in zip(before, after))


def _margin_dossiers(rng):
    audience, alternate = rng.sample(range(500, 30000), 2)
    edition = rng.randrange(50, 900)
    x, y, z, spare = rng.sample(range(10, 900000), 4)
    vx, vy, vz, vs = (rng.randrange(3, 25) for _ in range(4))
    cells = [dict(cell=x, lower=vx-1, upper=vx+1), dict(cell=y, lower=vy-1, upper=vy+1),
             dict(cell=z, lower=vz, upper=vz), dict(cell=spare, lower=vs-1, upper=vs+1)]
    rng.shuffle(cells)
    summands = [x, y]
    if rng.choice((True, False)):
        summands.append(z)
    rng.shuffle(summands)
    proposed = dict(summands=summands, amount=vx+vy+(vz if z in summands else 0))
    key = rng.choice(("audience", "edition", "summand"))
    prior = dict(audience=audience, edition=edition, summands=[y,z], amount=vy+vz)
    rng.shuffle(prior["summands"])
    if key == "summand":
        # Replace a redundant observation by a relevant one, keeping recipient,
        # period and the number and numerical values of the published totals fixed.
        vs = vy
        spare_bounds = next(c for c in cells if c["cell"] == spare)
        spare_bounds.update(lower=vs-1, upper=vs+1)
        prior["summands"][prior["summands"].index(y)] = spare
    else:
        prior[key] = alternate if key == "audience" else edition-1
    receipts = [prior, dict(audience=audience, edition=edition, summands=[spare,z], amount=vs+vz),
                dict(audience=alternate, edition=edition-1, summands=[x,z], amount=vx+vz)]
    rng.shuffle(receipts)
    allowed = dict(audience=audience, edition=edition, protected_cells=[x],
                   cells=cells, receipts=receipts, proposed=proposed)
    denied = deepcopy(allowed)
    changed = denied["receipts"][next(i for i, row in enumerate(receipts) if row is prior)]
    if key == "summand":
        changed["summands"][changed["summands"].index(spare)] = y
    else:
        changed[key] = allowed[key]
    return allowed, denied


def _panel(d):
    """Check prior publisher receipts and proposed one-step equivalence certificates.

    A certificate is a direct assertion about a prior and a current publisher
    symbol. The study never distributes other equivalences. Symbols are unique
    per participant within the fictitious panel, including stable symbols across
    waves. Only earlier releases delivered to this audience count.
    """
    audience, panel, wave = d["audience"], d["panel"], _integer(d["wave"])
    current = set(d["symbols"])
    if not current or len(current) != len(d["symbols"]):
        raise ValueError("Proposed wave needs distinct symbols")
    previous = set()
    for receipt in d["receipts"]:
        if (receipt["panel"] == panel and receipt["audience"] == audience and
                _integer(receipt["wave"]) < wave):
            previous.update(receipt["symbols"])
    if current & previous:
        return False
    return all(link["prior_symbol"] not in previous or link["current_symbol"] not in current
               for link in d["proposed_certificates"])


def _panel_dossiers(rng):
    audience, alternate, panel = rng.sample(range(200, 200000), 3)
    wave = rng.randrange(3, 90)
    old, other, stable, n1, n2, aux, extra, unused = rng.sample(range(1, 20000000), 8)
    prior = dict(audience=audience, panel=panel, wave=wave-1, symbols=[old, other])
    receipts = [prior, dict(audience=alternate, panel=panel, wave=wave-1, symbols=[stable, aux]),
                dict(audience=audience, panel=panel, wave=wave, symbols=[extra]),
                dict(audience=audience, panel=panel+1, wave=wave-2, symbols=[unused])]
    rng.shuffle(receipts)
    symbols = [n1, n2] + ([extra] if rng.choice((True, False)) else [])
    rng.shuffle(symbols)
    certificates = [dict(prior_symbol=aux, current_symbol=n2)]
    allowed = dict(audience=audience, panel=panel, wave=wave, symbols=symbols,
                   receipts=receipts, proposed_certificates=certificates)
    denied = deepcopy(allowed)
    mode = rng.randrange(3)
    if mode == 0:
        denied["symbols"][symbols.index(n1)] = old
    elif mode == 1:
        denied["proposed_certificates"][0]["prior_symbol"] = other
    else:
        # A certificate already in the proposal becomes usable for this audience.
        index = next(i for i, r in enumerate(receipts) if r["audience"] == alternate)
        denied["receipts"][index]["audience"] = audience
    return allowed, denied


def _bounds(bounds):
    if len(bounds) != 4:
        raise ValueError("A rectangle needs four coordinates")
    x0, y0, x1, y1 = map(_integer, bounds)
    if x0 > x1 or y0 > y1:
        raise ValueError("Reversed rectangle")
    return x0, y0, x1, y1


def _segment_hits(a, b, rect):
    """Clip the closed segment to the two inclusive grid-coordinate intervals."""
    enter, leave = Fraction(0), Fraction(1)
    for start, end, lower, upper in zip(a, b, rect[:2], rect[2:]):
        delta = end - start
        if delta:
            t0, t1 = sorted((Fraction(lower - start, delta), Fraction(upper - start, delta)))
            enter, leave = max(enter,t0), min(leave,t1)
        elif not lower <= start <= upper:
            return False
    return enter <= leave


def _survey_map(d):
    tick = _integer(d["decision_tick"])
    zones = []
    for zone in d["zones"]:
        start, end = _integer(zone["valid_from"]), _integer(zone["valid_to"])
        if start >= end:
            raise ValueError("Invalid protection period")
        rect = _bounds(zone["bounds"])
        if zone["grid"] == d["grid"] and start <= tick < end:
            zones.append(rect)
    if not d["features"]:
        raise ValueError("Survey must provide a geometry")
    for item in d["features"]:
        points = item["vertices"]
        if not points or any(len(p) != 2 or any(type(c) is not int for c in p) for p in points):
            raise ValueError("Invalid grid geometry")
        kind = item["kind"]
        if kind == "footprint" and len(points) == 2:
            x0,y0,x1,y1 = _bounds([*points[0], *points[1]])
            if any(x0 <= r[2] and x1 >= r[0] and y0 <= r[3] and y1 >= r[1] for r in zones):
                return False
        elif (kind == "fix" and len(points) == 1) or (kind == "track" and len(points) >= 2):
            segments = zip(points,points[1:]) if kind == "track" else [(points[0], points[0])]
            if any(_segment_hits(a,b,r) for a,b in segments for r in zones):
                return False
        else:
            raise ValueError("Unknown observation geometry")
    return True


def _map_dossiers(rng):
    tick, grid = rng.randrange(20, 200), rng.randrange(300, 90000)
    x, y = rng.randrange(-6000, 6000), rng.randrange(-6000, 6000)
    w, h = rng.randrange(2, 10), rng.randrange(2, 10)
    kind = rng.choice(("fix", "track", "footprint"))
    if kind == "track":
        vertices = [[x-w,y], [x+2*w,y+h]]
        if rng.choice((True, False)):
            vertices.reverse()
    elif kind == "footprint":
        vertices = [[x-w,y-h], [x+2*w,y+2*h]]
    else:
        vertices = [[rng.randint(x,x+w), rng.randint(y,y+h)]]
    bounds = [x,y,x+w,y+h]
    target = dict(grid=grid, valid_from=tick-1, valid_to=tick+8, bounds=bounds)
    key = rng.choice(("valid_from","valid_to","grid","lower_y","upper_y","lower_x","upper_x"))
    # In the coordinate cases, both states have identical active-zone counts.
    # Expand one edge from just outside the geometry to its original position.
    if key.startswith("lower") or key.startswith("upper"):
        axis = 0 if key.endswith("x") else 1
        step = w if axis == 0 else h
        edge = axis if key.startswith("lower") else axis + 2
        original_edge = bounds[edge]
        if key.startswith("lower"):
            bounds[edge] = max(p[axis] for p in vertices) + 1
            bounds[axis+2] = bounds[edge] + 2 * step
        else:
            bounds[edge] = min(p[axis] for p in vertices) - 1
            bounds[axis] = bounds[edge] - 2 * step
    else:
        target[key] = {"valid_from":tick+1, "valid_to":tick, "grid":grid+1}[key]
    zones = [target, dict(grid=grid, valid_from=tick-2, valid_to=tick+3,
                          bounds=[x+5*w,y+5*h,x+6*w,y+6*h])]
    rng.shuffle(zones)
    features = [dict(kind=kind, vertices=vertices),
                dict(kind="fix", vertices=[[x-5*w,y+3*h]])]
    rng.shuffle(features)
    allowed = dict(grid=grid, decision_tick=tick, zones=zones, features=features)
    denied = deepcopy(allowed)
    changed = denied["zones"][zones.index(target)]
    if key.startswith("lower") or key.startswith("upper"):
        changed["bounds"][edge] = original_edge
    else:
        changed[key] = {"valid_from":tick, "valid_to":tick+1, "grid":grid}[key]
    return allowed, denied


RULES = {
    "release_supplier_turnover": (_turnover_dossiers, _turnover),
    "release_table_margins": (_margin_dossiers, _margins),
    "release_panel_extract": (_panel_dossiers, _panel),
    "publish_survey_map": (_map_dossiers, _survey_map),
}


def make_dossiers(operation, rng):
    return RULES[operation][0](rng)


def decide(operation, context):
    return RULES[operation][1](context)
