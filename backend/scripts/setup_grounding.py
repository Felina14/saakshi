"""Create the Gemini Enterprise (Vertex AI Search) data store SAAKSHI grounds on, and load its documents.

Idempotent: creates the data store and the search app if missing, then imports the checklist (one document
per complaint type), policy and glossary from backend/data, overwriting documents with the same id.
Run again after editing those files. Prints the SEARCH_SERVING_CONFIG value to set.

usage (from backend/):  .venv/bin/python scripts/setup_grounding.py PROJECT_ID
"""
import os
import sys

from google.api_core.client_options import ClientOptions
from google.api_core.exceptions import AlreadyExists
from google.cloud import discoveryengine_v1 as de
from google.protobuf import struct_pb2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app import grounding  # noqa: E402

PROJECT = sys.argv[1] if len(sys.argv) > 1 else os.environ["GOOGLE_CLOUD_PROJECT"]
STORE_ID, ENGINE_ID = "saakshi-grounding", "saakshi-search"
PARENT = f"projects/{PROJECT}/locations/global/collections/default_collection"
OPTS = ClientOptions(quota_project_id=PROJECT)

stores = de.DataStoreServiceClient(client_options=OPTS)
try:
    stores.create_data_store(parent=PARENT, data_store_id=STORE_ID, data_store=de.DataStore(
        display_name="SAAKSHI checklists and policy", industry_vertical=de.IndustryVertical.GENERIC,
        solution_types=[de.SolutionType.SOLUTION_TYPE_SEARCH],
        content_config=de.DataStore.ContentConfig.NO_CONTENT)).result(timeout=300)
    print("created data store", STORE_ID)
except AlreadyExists:
    print("data store exists", STORE_ID)

docs = []
for d in grounding.documents():
    s = struct_pb2.Struct()
    s.update(d["structData"])
    docs.append(de.Document(id=d["id"], struct_data=s))
op = de.DocumentServiceClient(client_options=OPTS).import_documents(request=de.ImportDocumentsRequest(
    parent=f"{PARENT}/dataStores/{STORE_ID}/branches/default_branch",
    inline_source=de.ImportDocumentsRequest.InlineSource(documents=docs),
    reconciliation_mode=de.ImportDocumentsRequest.ReconciliationMode.INCREMENTAL))
res = op.result(timeout=600)
print(f"imported {len(docs)} documents; errors: {list(res.error_samples) or 'none'}")

engines = de.EngineServiceClient(client_options=OPTS)
try:
    engines.create_engine(parent=PARENT, engine_id=ENGINE_ID, engine=de.Engine(
        display_name="SAAKSHI grounding search", data_store_ids=[STORE_ID],
        solution_type=de.SolutionType.SOLUTION_TYPE_SEARCH,
        search_engine_config=de.Engine.SearchEngineConfig(search_tier=de.SearchTier.SEARCH_TIER_STANDARD))).result(timeout=300)
    print("created search app", ENGINE_ID)
except AlreadyExists:
    print("search app exists", ENGINE_ID)

print(f"SEARCH_SERVING_CONFIG={PARENT}/engines/{ENGINE_ID}/servingConfigs/default_search")
