"""Materialize immutable synthetic dossier sources and check their read projections."""
import hashlib
import json
from copy import deepcopy


def _encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")


def _identity(value, bits):
    fingerprint = hashlib.sha256(_encoded(value)).digest()
    return int.from_bytes(fingerprint[:8], "big") >> (64 - bits)


def _validate_request(request, snapshot_at, dossier):
    if (not isinstance(request, dict) or set(request) != {"request_no", "revision_no", "decision_at"}
            or any(type(x) is not int or x <= 0 for x in request.values())
            or max(request["request_no"], request["revision_no"]) > 2147483647
            or type(snapshot_at) is not int or snapshot_at >= request["decision_at"]
            or not isinstance(dossier, dict) or not dossier
            or not all(isinstance(k, str) and k for k in dossier)
            or snapshot_at < len(dossier)):
        raise ValueError("Invalid request, capture clock or dossier sections")


def _snapshot_no(request, snapshot_at, dossier):
    return _identity(["r8:snapshot", request["request_no"], request["revision_no"], snapshot_at, dossier], 63)


def _document_no(request, ordinal, capture, key, value):
    # The source ordinal preserves document issuance order inside a request. The suffix
    # distinguishes source bytes across requests, revisions and counterfactual snapshots.
    return (ordinal << 48) | _identity(["r8:doc", request["request_no"], request["revision_no"], capture, key, value], 48)


def materialize(request, snapshot_at, dossier):
    _validate_request(request, snapshot_at, dossier)
    snapshot_no = _snapshot_no(request, snapshot_at, dossier)
    header = dict(request_no=request["request_no"], revision_no=request["revision_no"], snapshot_no=snapshot_no)
    manifest, documents = [], []
    for ordinal, key in enumerate(sorted(dossier), 1):
        value = dossier[key]
        capture = snapshot_at - len(dossier) + ordinal
        document_no = _document_no(request, ordinal, capture, key, value)
        manifest.append(dict(snapshot_no=snapshot_no, ordinal=ordinal, document_no=document_no))
        documents.append(dict(document_no=document_no, section_key=key, section_payload=deepcopy(value),
                              source_kind=key, source_epoch=request["revision_no"], captured_tick=capture))
    return dict(requests=[header], manifest=manifest, documents=documents)


def _project(rows, contract):
    # Stable multiple-key sorting reproduces ASC/DESC for this restricted catalog.
    # All order keys are integers or the ASCII section identifiers of the source.
    ordered = list(rows)
    for key in reversed(contract["order_keys"]):
        field, *direction = key.split()
        if direction not in ([], ["DESC"]):
            raise ValueError("Unsupported sort direction in sealed source contract")
        ordered.sort(key=lambda row: row[field], reverse=bool(direction))
    return [[row[field] for field in contract["projection"]] for row in ordered]


def verify_snapshot(snapshot, request, snapshot_at, dossier, contract):
    """Verify source identities, per-section coverage and the three frozen view definitions."""
    _validate_request(request, snapshot_at, dossier)
    snapshot_no = _snapshot_no(request, snapshot_at, dossier)
    header = dict(request_no=request["request_no"], revision_no=request["revision_no"], snapshot_no=snapshot_no)
    if (not isinstance(snapshot, dict) or set(snapshot) != {"requests", "manifest", "documents"}
            or _encoded(snapshot["requests"]) != _encoded([header])
            or any(type(snapshot[t]) is not list or len(snapshot[t]) != len(dossier)
                   for t in ("manifest", "documents"))):
        raise ValueError("Request binding or snapshot coverage differs")
    ordinal_for = {key: i for i, key in enumerate(sorted(dossier), 1)}
    documents, seen_sections = {}, set()
    for doc in snapshot["documents"]:
        if not isinstance(doc, dict) or set(doc) != {
                "document_no", "section_key", "section_payload", "source_kind", "source_epoch", "captured_tick"}:
            raise ValueError("Wrong document schema")
        key = doc["section_key"]
        if not isinstance(key, str) or key not in dossier or key in seen_sections:
            raise ValueError("Unknown or duplicate dossier section")
        seen_sections.add(key)
        capture = snapshot_at - len(dossier) + ordinal_for[key]
        identity = _document_no(request, ordinal_for[key], capture, key, dossier[key])
        if (type(doc["document_no"]) is not int or doc["document_no"] != identity or identity in documents
                or type(doc["captured_tick"]) is not int or doc["captured_tick"] != capture
                or doc["source_kind"] != key or type(doc["source_epoch"]) is not int
                or doc["source_epoch"] != request["revision_no"] or _encoded(doc["section_payload"]) != _encoded(dossier[key])):
            raise ValueError("Unlinked immutable source document")
        documents[identity] = doc
    linked, snapshot_view = set(), []
    for entry in snapshot["manifest"]:
        if (type(entry) is not dict or set(entry) != {"snapshot_no", "ordinal", "document_no"}
                or any(type(n) is not int for n in entry.values()) or entry["snapshot_no"] != snapshot_no
                or entry["document_no"] in linked or entry["document_no"] not in documents):
            raise ValueError("Invalid or repeated snapshot membership")
        doc = documents[entry["document_no"]]
        if entry["ordinal"] != ordinal_for[doc["section_key"]]:
            raise ValueError("Wrong source ordinal")
        linked.add(entry["document_no"])
        snapshot_view.append({**entry, **doc})

    if (len(contract["forms"]) != 3 or {f["difficulty"] for f in contract["forms"]} != {"easy", "medium", "hard"}
            or not {"section_key", "section_payload"} <= set(contract["projection"])):
        raise ValueError("Incomplete source projection contract")
    # Easy: the request-wide view keyed by the two supplied binds.
    request_view = [{**header, **doc, "ordinal": ordinal_for[doc["section_key"]]} for doc in documents.values()]
    # Medium: select the already materialized snapshot-parts relation by the bound header.
    by_snapshot = [row for row in snapshot_view if row["snapshot_no"] == header["snapshot_no"]]
    # Hard: independently join immutable header, manifest and source sections.
    expanded = [{**member, **doc} for member in snapshot["manifest"] for doc in snapshot["documents"]
                if member["snapshot_no"] == header["snapshot_no"] and member["document_no"] == doc["document_no"]]
    expected = _encoded(_project(request_view, contract))
    if any(_encoded(_project(rows, contract)) != expected for rows in (by_snapshot, expanded)):
        raise ValueError("Read paths disagree on ordered source projection")
    return dict(sections=len(dossier), projected_rows_sha256=hashlib.sha256(expected).hexdigest())
