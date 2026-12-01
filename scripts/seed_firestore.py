"""Load data/tickets.json into Firestore. Run from backend/: python ../scripts/seed_firestore.py"""
import os, sys
sys.path.insert(0, os.getcwd())
os.environ["STORE_BACKEND"] = "firestore"
from app.store import FirestoreStore
FirestoreStore().seed()
print("Seeded tickets.")
