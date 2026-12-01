"""Policy and checklist grounding.

Production: a Gemini Enterprise / Vertex AI Search data store holds the checklist, policy
and glossary documents. Each lookup returns the document id and version so every proposal
can cite what it relied on. Locally, the same documents are read from data/*.json.
"""
import json
import os

from . import config


def _local(name):
    with open(os.path.join(config.DATA_DIR, name), encoding="utf-8") as f:
        return json.load(f)


def _search(query: str) -> list[dict]:
    """Query the Gemini Enterprise data store. Returns [{doc_id, version, content}]."""
    from google.cloud import discoveryengine_v1 as de

    client = de.SearchServiceClient()
    req = de.SearchRequest(serving_config=config.SEARCH_SERVING_CONFIG, query=query, page_size=3)
    out = []
    for r in client.search(req).results:
        data = dict(r.document.struct_data or {})
        out.append({"doc_id": data.get("doc_id", r.document.id), "version": data.get("version", ""), "content": data})
    return out


def get_checklist(ticket_type: str, connection: str) -> dict:
    if config.SEARCH_SERVING_CONFIG:
        for hit in _search(f"completion checklist {ticket_type}"):
            types = hit["content"].get("types", {})
            if ticket_type in types:
                doc = {"doc_id": hit["doc_id"], "version": hit["version"], "types": types}
                break
        else:
            doc = _local("checklists.json")
    else:
        doc = _local("checklists.json")
    spec = doc["types"][ticket_type]
    items = [i for i in spec["items"] if i.get("applies_if") in (None, connection)]
    return {"source": {"doc_id": doc["doc_id"], "version": doc["version"]}, "label": spec["label"], "items": items}


def get_policy() -> dict:
    return _local("policy.json")


def get_glossary() -> dict:
    return _local("glossary.json")
