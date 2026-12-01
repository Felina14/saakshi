"""Write the checklist, policy and glossary as JSONL for a Gemini Enterprise (Vertex AI Search) data store.

Upload the output to Cloud Storage and import it into a structured data store, then put the
engine's serving config path in SEARCH_SERVING_CONFIG.
"""
import json, os
DATA = os.path.join(os.path.dirname(__file__), "..", "backend", "data")
with open(os.path.join(os.path.dirname(__file__), "..", "datastore_docs.jsonl"), "w", encoding="utf-8") as out:
    for name in ("checklists.json", "policy.json", "glossary.json"):
        doc = json.load(open(os.path.join(DATA, name), encoding="utf-8"))
        out.write(json.dumps({"id": doc["doc_id"], "structData": doc}, ensure_ascii=False) + "\n")
print("Wrote datastore_docs.jsonl")
