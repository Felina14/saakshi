"""Policy and checklist grounding.

Production: a Gemini Enterprise (Vertex AI Search) data store holds the completion checklists (one
document per complaint type), the verification policy and the consumer glossary. Each lookup returns the
document id and version so every proposal cites what it relied on, and where it came from ("via").
If the data store is not configured or cannot be reached, the same documents are read from data/*.json
and the source says "local". scripts/setup_grounding.py builds the data store from documents() below.
"""
import json
import logging
import os
import threading
import time

from . import config

log = logging.getLogger("saakshi.grounding")
TTL = 300  # seconds; documents change rarely, and a lookup must not slow down the start of a call
_cache: dict[str, tuple[float, tuple]] = {}
_refreshing: set[str] = set()
_client = None


def _local(name):
    with open(os.path.join(config.DATA_DIR, name), encoding="utf-8") as f:
        return json.load(f)


def documents() -> list[dict]:
    """The data store documents: {id, structData}. The full document travels as JSON in `body`."""
    checklists, policy, glossary = _local("checklists.json"), _local("policy.json"), _local("glossary.json")
    docs = []
    for t, spec in checklists["types"].items():
        text = f"completion checklist {t} {spec['label']}: " + "; ".join(i["label"] for i in spec["items"])
        docs.append({"id": f"checklist-{t}".lower().replace("_", "-"), "structData": {
            "kind": "checklist", "ticket_type": t, "title": f"Completion checklist: {spec['label']}", "text": text,
            "doc_id": checklists["doc_id"], "version": checklists["version"], "body": json.dumps(spec, ensure_ascii=False)}})
    docs.append({"id": "verification-policy", "structData": {
        "kind": "policy", "title": "Verification policy", "text": "verification policy rules " + " ".join(policy["rules"]),
        "doc_id": policy["doc_id"], "version": policy["version"], "body": json.dumps(policy, ensure_ascii=False)}})
    contacts, outages = _local("contacts.json"), _local("outages.json")
    docs.append({"id": "contacts", "structData": {
        "kind": "contacts", "title": "Helpline, emergency and section contacts",
        "text": "contact phone number helpline emergency section office assistant engineer " + " ".join(contacts["sections"]),
        "doc_id": contacts["doc_id"], "version": contacts["version"], "body": json.dumps(contacts, ensure_ascii=False)}})
    docs.append({"id": "planned-outages", "structData": {
        "kind": "outages", "title": "Planned outages and maintenance shutdowns",
        "text": "planned outage shutdown maintenance " + " ".join(o["section"] + " " + " ".join(o["areas"]) for o in outages["outages"]),
        "doc_id": outages["doc_id"], "version": outages["version"], "body": json.dumps(outages, ensure_ascii=False)}})
    docs.append({"id": "consumer-glossary", "structData": {
        "kind": "glossary", "title": "Consumer glossary", "text": "consumer glossary words " + " ".join(glossary["terms"]),
        "doc_id": glossary["doc_id"], "version": glossary["version"], "body": json.dumps(glossary, ensure_ascii=False)}})
    return docs


def _search(query: str) -> list[dict]:
    """Query the Gemini Enterprise data store. Returns the structData of the top hits."""
    from google.cloud import discoveryengine_v1 as de

    global _client
    _client = _client or de.SearchServiceClient(transport="rest")  # REST, not gRPC: no fork deadlocks, no stuck channel
    client = _client
    req = de.SearchRequest(serving_config=config.SEARCH_SERVING_CONFIG, query=query, page_size=5)
    return [dict(r.document.struct_data or {}) for r in client.search(req, timeout=4).results]


def _lookup(key: str, query: str, match, fallback):
    """Data store hit that `match` accepts, cached; otherwise the local document. Returns (body, source).
    An expired entry is still served while a background thread refreshes it, so a call never waits."""
    if key in _cache:
        if time.monotonic() - _cache[key][0] >= TTL and key not in _refreshing:
            _refreshing.add(key)
            threading.Thread(target=_refresh, args=(key, query, match, fallback), daemon=True).start()
        return _cache[key][1]
    return _fetch(key, query, match, fallback)


def _refresh(*args):
    try:
        _fetch(*args)
    finally:
        _refreshing.discard(args[0])


def _fetch(key, query, match, fallback):
    now = time.monotonic()
    if config.SEARCH_SERVING_CONFIG:
        try:
            hit = next((h for h in _search(query) if match(h)), None)
            if hit:
                out = (json.loads(hit["body"]), {"doc_id": hit["doc_id"], "version": hit["version"],
                                                 "via": "gemini-enterprise"})
                _cache[key] = (now, out)
                return out
            log.warning("data store had no match for %s; using local copy", key)
        except Exception as e:  # never fail a call because the data store is slow or down
            log.warning("data store lookup failed for %s (%s); using local copy", key, e)
    doc = fallback()
    out = (doc, {"doc_id": doc.pop("_doc_id", doc.get("doc_id")), "version": doc.pop("_version", doc.get("version")),
                 "via": "local"})
    if config.SEARCH_SERVING_CONFIG:  # data store down: serve the local copy, retry in the background after TTL
        _cache[key] = (now, out)
    return out


def _local_checklist(ticket_type):
    doc = _local("checklists.json")
    spec = dict(doc["types"][ticket_type])
    spec.update(_doc_id=doc["doc_id"], _version=doc["version"])
    return spec


def get_checklist(ticket_type: str, connection: str) -> dict:
    spec, source = _lookup(f"checklist:{ticket_type}", f"completion checklist {ticket_type}",
                           lambda h: h.get("kind") == "checklist" and h.get("ticket_type") == ticket_type,
                           lambda: _local_checklist(ticket_type))
    items = [i for i in spec["items"] if i.get("applies_if") in (None, connection)]
    return {"source": source, "label": spec["label"], "items": items}


def get_policy() -> dict:
    return get_policy_with_source()[0]


def get_policy_with_source():
    return _lookup("policy", "verification policy rules", lambda h: h.get("kind") == "policy",
                   lambda: _local("policy.json"))


def get_glossary() -> dict:
    return get_glossary_with_source()[0]


def get_glossary_with_source():
    return _lookup("glossary", "consumer glossary words", lambda h: h.get("kind") == "glossary",
                   lambda: _local("glossary.json"))


def get_contacts_with_source():
    return _lookup("contacts", "contact phone number helpline emergency section office", lambda h: h.get("kind") == "contacts",
                   lambda: _local("contacts.json"))


def get_outages_with_source():
    return _lookup("outages", "planned outage shutdown maintenance", lambda h: h.get("kind") == "outages",
                   lambda: _local("outages.json"))


def warm():
    """Load every document once at server start, so the first call does not wait on the data store."""
    if not config.SEARCH_SERVING_CONFIG:
        return
    for t in _local("checklists.json")["types"]:
        get_checklist(t, "")
    get_policy()
    get_glossary()
    get_contacts_with_source()
    get_outages_with_source()
    log.info("grounding warm: %s", {k: v[1][1]["via"] for k, v in _cache.items()})


def sources(checklist: dict) -> list[dict]:
    """Everything a proposal relied on: the checklist, the policy and the glossary."""
    return [dict(checklist["source"], name="checklist"), dict(get_policy_with_source()[1], name="policy"),
            dict(get_glossary_with_source()[1], name="glossary")]
