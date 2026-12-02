"""Replace grouped holdout anchors with distinct recorded events of matching form."""
import csv
import gzip
import hashlib
import io
import json
import os
import shutil
import struct
import tempfile
import urllib.request
import zipfile
from collections import Counter, defaultdict, deque
from contextlib import contextmanager, ExitStack
from pathlib import Path

from data_audit import lexical_template
from plan_mysql_family_splits import split_shape
from superviz_observed_parameters import SQL_TOKENS


LOCAL = Path(__file__).resolve().parents[1] / ".local/superviz26"
URL = "https://zenodo.org/records/21068333/files/superviz26.zip?download=1"
SIZE = 2378510564
TAIL_SHA256 = "d38fb09231d01f23b2c31f726e38eb090a89359057b8ffd4b481f5ddbb4995cd"
MEMBERS = {"OurAirports": "superviz26-cd/a.csv", "sakila": "superviz26-cd/b.csv"}


def _sha(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _cache_prefix(anchors, history):
    source_dir = Path(__file__).parent
    files = ("superviz_fresh_controls.py", "data_audit.py", "plan_mysql_family_splits.py",
             "prepare_mysql_pair_pilot.py", "superviz_observed_parameters.py", "sql_views.py")
    key = hashlib.sha256()
    for name in files:
        key.update((source_dir/name).read_bytes().replace(b"\r\n", b"\n"))
    fields = ("id","application","operation","campaign","label","sql_sha","template_sha")
    for row in sorted(history, key=lambda x:x["id"]):
        key.update(json.dumps([row.get(k) for k in fields],separators=(",", ":")).encode())
    for row in anchors:
        key.update(json.dumps([row["id"],row["sql_lex"],row["sql_shape"]]).encode())
    return "grouped-evidence-"+key.hexdigest()+"-"


def _range_file(start, end):
    path = LOCAL / f"grouped-{start}-{end}.range"
    if path.exists():
        if path.stat().st_size != end-start:
            raise ValueError("Unexpected cached range size")
        return path
    request = urllib.request.Request(URL, headers={"Range": f"bytes={start}-{end-1}",
                                                   "User-Agent": "NIRS-study-data/1.0"})
    with urllib.request.urlopen(request, timeout=90) as response:
        if response.status != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end-1}/{SIZE}":
            raise ValueError("Source did not return the exact pinned archive range")
        with tempfile.NamedTemporaryFile(dir=LOCAL, delete=False) as target:
            temporary = Path(target.name)
            try:
                shutil.copyfileobj(response, target, 1024*1024)
            except BaseException:
                target.close()
                temporary.unlink(missing_ok=True)
                raise
    try:
        if temporary.stat().st_size != end-start:
            raise ValueError("Incomplete source archive range")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


class _JoinedRange:
    def __init__(self, streams):
        self.streams = deque(streams)

    def read(self, size):
        result = bytearray()
        while self.streams and len(result) < size:
            piece = self.streams[0].read(size-len(result))
            if piece:
                result.extend(piece)
            else:
                self.streams.popleft()
        return bytes(result)

    def seekable(self):
        return False


@contextmanager
def member_rows(app, phase="cd"):
    """Consume the complete ZIP member to validate its CRC against the pinned directory."""
    tail = LOCAL / "zip-tail.bin"
    if hashlib.sha256(tail.read_bytes()).hexdigest() != TAIL_SHA256:
        raise ValueError("Unexpected Superviz26 central directory")
    with zipfile.ZipFile(tail) as directory:
        info = directory.getinfo(MEMBERS[app] if phase == "cd" else f"superviz26-full/{app}.csv")
        offset = info.header_offset + SIZE-tail.stat().st_size
        following = min(item.header_offset + SIZE-tail.stat().st_size for item in directory.infolist()
                        if item.header_offset > info.header_offset)
    prefix = LOCAL / "superviz26.partial"
    with ExitStack() as stack:
        if offset < prefix.stat().st_size:
            raw = stack.enter_context(prefix.open("rb"))
            raw.seek(offset)
            extra_start = prefix.stat().st_size
        else:
            raw = stack.enter_context(_range_file(offset, following).open("rb"))
            extra_start = following
        header = struct.unpack("<IHHHHHIIIHH", raw.read(30))
        if header[0] != 0x04034B50 or raw.read(header[-2]).decode() != info.filename:
            raise ValueError("Local ZIP record does not match pinned member")
        raw.seek(header[-1], 1)
        end = offset + 30 + header[-2] + header[-1] + info.compress_size
        streams = [raw]
        if end > extra_start:
            extra = _range_file(extra_start, end)
            streams.append(stack.enter_context(extra.open("rb")))
        source = _JoinedRange(streams)
        binary = stack.enter_context(zipfile.ZipExtFile(source, "r", info))
        csv.field_size_limit(16 * 1024 * 1024)
        text = stack.enter_context(io.TextIOWrapper(binary, encoding="utf-8-sig", newline=""))
        yield csv.DictReader(text), info


def _one_statement(sql):
    seen = end = False
    for token in SQL_TOKENS.finditer(sql):
        if token.lastgroup in ("space", "line_comment", "block_comment"):
            continue
        if end:
            return False
        if token.group() == ";":
            end = True
        else:
            seen = True
    return seen


def fresh_controls(old_rows, historical_ledger, templates):
    """Match novel raw SQL to an anchor with the same operation, label, campaign and both forms.

    Source row numbers are zero-based, excluding the CSV header. Unknowns stay in
    the returned deficit and never acquire a synthetic SQL string or source ID.
    """
    anchors = sorted(old_rows, key=lambda row: row["id"])
    if len(anchors) != len({r["id"] for r in anchors}):
        raise ValueError("Duplicate holdout anchor")
    history = list(historical_ledger)
    excluded = {r[field] for r in history for field in ("sql_sha", "template_sha") if r.get(field)}
    known_rows = {app:{int(r["id"].rsplit(":",1)[1]):r for r in history
                       if r["source"] == "superviz26" and r["application"] == app} for app in MEMBERS}
    verified = Counter()
    by_app = defaultdict(lambda: defaultdict(lambda: defaultdict(deque)))
    for r in anchors:
        if r["application"] not in MEMBERS or r["label"] not in ("legit", "sqli") or r["source"] != "superviz26":
            raise ValueError("Expected Superviz26 holdout anchor in a development domain")
        if _sha(templates[r["operation"]]) != r["template_sha"]:
            raise ValueError("Anchor does not refer to the supplied trusted operation template")
        campaign = r["campaign"] if r["label"] == "sqli" else ""
        key = (r["operation"], r["label"], campaign)
        by_app[r["application"]][key][r["sql_lex"],r["sql_shape"]].append(r["id"])
    cache_prefix = _cache_prefix(anchors, history)
    cache_files = list(LOCAL.glob(cache_prefix+"*.json.gz"))
    if cache_files:
        if len(cache_files) != 1:
            raise ValueError("Unexpected alternative evidence for identical source inputs")
        artifact = cache_files[0]
        with gzip.open(artifact, "rb") as stream:
            data = stream.read()
        if artifact.name != cache_prefix+hashlib.sha256(data).hexdigest()+".json.gz":
            raise ValueError("Cached fresh event evidence checksum mismatch")
        saved = json.loads(data)
        return saved["replacements"], saved["evidence"]
    replacements = {}
    source_members = {}
    sources = [(phase,app) for phase in ("cd", "full") for app in sorted(by_app)]
    for phase, app in sources:
        groups = by_app[app]
        with member_rows(app, phase) as (rows, member):
            expected = {"label", "query_template_id", "full_query", "attack_id", "attack_technique", "statement_type"}
            if not expected <= set(rows.fieldnames or ()):
                raise ValueError("Unexpected Superviz26 source fields")
            count = 0
            for index, row in enumerate(rows):
                count += 1
                if phase == "full" and index in known_rows[app]:
                    previous = known_rows[app][index]
                    if (previous["id"] != f"sv26:{app}:{index}" or
                            _sha(row["full_query"]) != previous["sql_sha"] or
                            row["label"] != str(int(previous["label"] == "sqli")) or
                            row["attack_id"] != previous["campaign"] or
                            f"{app}:{row['query_template_id']}" != previous["operation"]):
                        raise ValueError(f"Published event differs from its stored coordinate: {previous['id']}")
                    verified[app] += 1
                    continue
                if not groups:
                    continue
                label = {"0": "legit", "1": "sqli"}.get(row["label"])
                if not label or row["statement_type"].lower() == "admin" or row["attack_technique"].lower() == "insider":
                    continue
                operation = f"{app}:{row['query_template_id']}"
                campaign = row["attack_id"] if label == "sqli" else ""
                key = (operation, label, campaign)
                required = groups.get(key)
                if not required:
                    continue
                sql = row["full_query"]
                exact = _sha(sql)
                if not sql.strip() or exact in excluded:
                    continue
                lex = _sha(lexical_template(sql))
                if not any(wanted_lex == lex for wanted_lex,_ in required):
                    continue
                shape = split_shape(sql)
                ids = required.get((lex,shape))
                if not ids or (label == "legit" and not _one_statement(sql)):
                    continue
                anchor_id = ids.popleft()
                excluded.add(exact)
                prefix = "sv26cd" if phase == "cd" else "sv26"
                replacements[anchor_id] = dict(id=f"{prefix}:{app}:{index}", sql=sql, sql_sha=exact,
                    sql_lex=lex, sql_shape=shape, source_member=member.filename, source_row=index,
                    application=app, operation=operation, campaign=campaign, label=label,
                    source_template_id=row["query_template_id"], source_attack_technique=row["attack_technique"],
                    source_statement_type=row["statement_type"], source_label=int(row["label"]))
                if not ids:
                    del required[lex,shape]
                if not required:
                    del groups[key]
            source_members[member.filename] = dict(crc32=f"{member.CRC:08x}",
                                                   uncompressed_bytes=member.file_size, data_rows=count)
    if any(verified[app] != len(known_rows[app]) for app in by_app):
        raise ValueError("Incomplete verification of historical full-member coordinates")
    chosen_texts = {v["sql"]: (oid, str(v["source_label"])) for oid, v in replacements.items()}
    conflicts = set()
    checked = {}
    for phase, app in sources:
        counts_by_label = Counter()
        with member_rows(app, phase) as (rows, member):
            fields = rows.fieldnames
            sql_col, label_col = fields.index("full_query"), fields.index("label")
            for row in rows.reader:
                counts_by_label[row[label_col]] += 1
                chosen = chosen_texts.get(row[sql_col])
                if chosen is not None and row[label_col] != chosen[1]:
                    conflicts.add(chosen[0])
        checked[member.filename] = dict(counts_by_label)
    for oid in conflicts:
        del replacements[oid]
    counts = Counter(r["label"] for r in anchors)
    actual = Counter(r["label"] for r in replacements.values())
    report = dict(doi="10.5281/zenodo.21068333", archive_size=SIZE, central_directory_tail_sha256=TAIL_SHA256,
                  members=source_members, requested=dict(counts), matched=dict(actual),
                  deficit={label:n-actual[label] for label,n in counts.items()},
                  conflicting_new_queries=len(conflicts), contradiction_check_rows=checked,
                  historical_full_coordinates_verified=dict(verified),
                  matching=["application","operation","label","campaign_for_sqli","sql_lex","sql_shape"],
                  unique_against="all historical SQL and operation template SHA-256",
                  source_row_numbering="zero-based data row after CSV header")
    data = json.dumps(dict(replacements=replacements,evidence=report),sort_keys=True,separators=(",",":")).encode()
    artifact = LOCAL / (cache_prefix+hashlib.sha256(data).hexdigest()+".json.gz")
    with tempfile.NamedTemporaryFile(dir=LOCAL, delete=False) as out:
        temporary = Path(out.name)
    try:
        with gzip.open(temporary,"wb") as stream:
            stream.write(data)
        os.replace(temporary,artifact)
    finally:
        temporary.unlink(missing_ok=True)
    return replacements, report
