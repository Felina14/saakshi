"""Persistence for tickets, calls and review proposals.

Two backends with the same interface:
- MemoryStore: seeded from data/tickets.json, for local runs and tests.
- FirestoreStore: Cloud Firestore collections tickets / calls / reviews.
"""
import copy
import json
import os
import threading
from datetime import datetime, timezone

from . import config


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class MemoryStore:
    """In-process store. With a snapshot path, it reloads from that JSON file on start and
    persist() writes it back (after each call, each decision, and on shutdown)."""

    def __init__(self, snapshot_path: str | None = None):
        self._lock = threading.Lock()
        self.snapshot_path = snapshot_path
        with open(os.path.join(config.DATA_DIR, "tickets.json"), encoding="utf-8") as f:
            self.tickets = {t["id"]: t for t in json.load(f)}
        self.calls: dict[str, dict] = {}
        self.reviews: dict[str, dict] = {}
        self.crm_log: list[dict] = []
        self.audit: list[dict] = []
        snap = None
        if snapshot_path and os.path.exists(snapshot_path):
            with open(snapshot_path, encoding="utf-8") as f:
                snap = json.load(f)
        if config.DEMO_SEED and not (snap and snap.get("demo_seed")):
            # start from the recorded demo state; an older local snapshot without it is set aside
            snap = demo_snapshot()
        if snap:
            self.tickets.update(snap.get("tickets", {}))  # seed tickets added later still appear
            self.calls = snap.get("calls", {})
            self.reviews = snap.get("reviews", {})
            self.crm_log = snap.get("crm_log", [])
            self.audit = snap.get("audit", [])

    def persist(self):
        if not self.snapshot_path:
            return
        with self._lock:
            data = json.dumps({"saved_at": now_iso(), "demo_seed": config.DEMO_SEED, "tickets": self.tickets, "calls": self.calls,
                               "reviews": self.reviews, "crm_log": self.crm_log,
                               "audit": self.audit}, ensure_ascii=False)
        os.makedirs(os.path.dirname(self.snapshot_path), exist_ok=True)
        tmp = self.snapshot_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(data)
        os.replace(tmp, self.snapshot_path)

    # tickets
    def get_ticket(self, tid):
        t = self.tickets.get(tid)
        return copy.deepcopy(t) if t else None

    def list_tickets(self):
        return [copy.deepcopy(t) for t in self.tickets.values()]

    def create_ticket(self, t):
        with self._lock:
            if t["id"] in self.tickets:
                raise ValueError(f"ticket {t['id']} exists")
            self.tickets[t["id"]] = copy.deepcopy(t)

    def update_ticket(self, tid, expected_version, changes):
        """Optimistic update: fails if someone changed the ticket since it was read."""
        with self._lock:
            t = self.tickets[tid]
            if t["version"] != expected_version:
                raise VersionConflict(tid, expected_version, t["version"])
            t.update(changes)
            t["version"] += 1
            return copy.deepcopy(t)

    # calls
    def put_call(self, call):
        with self._lock:
            self.calls[call["id"]] = copy.deepcopy(call)

    def get_call(self, cid):
        c = self.calls.get(cid)
        return copy.deepcopy(c) if c else None

    def list_calls(self):
        return [copy.deepcopy(c) for c in self.calls.values()]

    # reviews
    def put_review(self, review):
        with self._lock:
            self.reviews[review["id"]] = copy.deepcopy(review)

    def get_review(self, rid):
        r = self.reviews.get(rid)
        return copy.deepcopy(r) if r else None

    def list_reviews(self, status=None):
        rs = [copy.deepcopy(r) for r in self.reviews.values()]
        return [r for r in rs if status is None or r["status"] == status]

    def decide_review(self, rid, expected_status, changes):
        with self._lock:
            r = self.reviews[rid]
            if r["status"] != expected_status:
                raise AlreadyDecided(rid, r["status"])
            r.update(changes)
            return copy.deepcopy(r)

    def update_review(self, rid, changes):
        """For fields added after the decision (the consumer message). Never changes the status."""
        changes = {k: v for k, v in changes.items() if k != "status"}
        with self._lock:
            self.reviews[rid].update(copy.deepcopy(changes))
            return copy.deepcopy(self.reviews[rid])

    # mock complaint system
    def crm_write(self, entry):
        with self._lock:
            self.crm_log.append(entry)

    # audit trail: append-only, there is no method to edit or remove an entry
    def add_audit(self, entry):
        with self._lock:
            self.audit.append(copy.deepcopy(entry))

    def list_audit(self, ticket_id=None):
        with self._lock:
            return [copy.deepcopy(e) for e in self.audit if ticket_id is None or e["ticket_id"] == ticket_id]


class FirestoreStore:
    def __init__(self):
        from google.cloud import firestore
        self.db = firestore.Client(project=config.PROJECT or None)
        self._fs = firestore

    def get_ticket(self, tid):
        d = self.db.collection("tickets").document(tid).get()
        return d.to_dict() if d.exists else None

    def list_tickets(self):
        return [d.to_dict() for d in self.db.collection("tickets").stream()]

    def create_ticket(self, t):
        self.db.collection("tickets").document(t["id"]).create(t)

    def update_ticket(self, tid, expected_version, changes):
        ref = self.db.collection("tickets").document(tid)
        tx = self.db.transaction()

        @self._fs.transactional
        def run(tx):
            snap = ref.get(transaction=tx)
            t = snap.to_dict()
            if t["version"] != expected_version:
                raise VersionConflict(tid, expected_version, t["version"])
            t.update(changes)
            t["version"] += 1
            tx.set(ref, t)
            return t

        return run(tx)

    def put_call(self, call):
        self.db.collection("calls").document(call["id"]).set(call)

    def get_call(self, cid):
        d = self.db.collection("calls").document(cid).get()
        return d.to_dict() if d.exists else None

    def list_calls(self):
        return [d.to_dict() for d in self.db.collection("calls").stream()]

    def put_review(self, review):
        self.db.collection("reviews").document(review["id"]).set(review)

    def get_review(self, rid):
        d = self.db.collection("reviews").document(rid).get()
        return d.to_dict() if d.exists else None

    def list_reviews(self, status=None):
        q = self.db.collection("reviews")
        if status:
            q = q.where("status", "==", status)
        return [d.to_dict() for d in q.stream()]

    def decide_review(self, rid, expected_status, changes):
        ref = self.db.collection("reviews").document(rid)
        tx = self.db.transaction()

        @self._fs.transactional
        def run(tx):
            r = ref.get(transaction=tx).to_dict()
            if r["status"] != expected_status:
                raise AlreadyDecided(rid, r["status"])
            r.update(changes)
            tx.set(ref, r)
            return r

        return run(tx)

    def update_review(self, rid, changes):
        changes = {k: v for k, v in changes.items() if k != "status"}
        ref = self.db.collection("reviews").document(rid)
        ref.set(changes, merge=True)
        return ref.get().to_dict()

    def crm_write(self, entry):
        self.db.collection("crm_log").add(entry)

    def add_audit(self, entry):
        self.db.collection("audit").add(entry)

    def list_audit(self, ticket_id=None):
        q = self.db.collection("audit")
        if ticket_id:
            q = q.where("ticket_id", "==", ticket_id)
        return sorted((d.to_dict() for d in q.stream()), key=lambda e: e["at"])

    def load_demo(self):
        """DEMO_SEED=true on Cloud Run: write the recorded demo state once, into an empty database."""
        snap = demo_snapshot()
        if not snap or next(iter(self.db.collection("calls").limit(1).stream()), None):
            return False
        for t in snap["tickets"].values():
            self.db.collection("tickets").document(t["id"]).set(t)
        for c in snap["calls"].values():
            self.put_call(c)
        for r in snap["reviews"].values():
            self.put_review(r)
        for e in snap["audit"]:
            self.add_audit(e)
        return True

    def seed(self):
        with open(os.path.join(config.DATA_DIR, "tickets.json"), encoding="utf-8") as f:
            for t in json.load(f):
                self.db.collection("tickets").document(t["id"]).set(t)


class VersionConflict(Exception):
    def __init__(self, tid, expected, actual):
        super().__init__(f"Ticket {tid} changed since review was created (expected v{expected}, now v{actual})")


class AlreadyDecided(Exception):
    def __init__(self, rid, status):
        super().__init__(f"Review {rid} is already {status}")


_store = None


def demo_snapshot() -> dict | None:
    """The demo seed from scripts/make_demo_seed.py: real Gemini test calls, synthetic consumer voice."""
    path = os.path.join(config.DATA_DIR, "demo", "seed.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def get_store():
    global _store
    if _store is None:
        _store = FirestoreStore() if config.STORE_BACKEND == "firestore" else MemoryStore(config.STORE_SNAPSHOT or None)
        if config.DEMO_SEED and isinstance(_store, FirestoreStore):
            _store.load_demo()
    return _store


def reset_memory_store():
    """Tests only (no snapshot file)."""
    global _store
    _store = MemoryStore(None)
    return _store
