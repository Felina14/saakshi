"""One-off: relabel the seed's supervisor decisions ("Demo supervisor" -> "Section supervisor") and drop the
seed note, in data/demo/seed.json and, with --firestore, in the live database. Changes labels only:
the calls, evidence and decisions themselves stay exactly as recorded.

usage (from backend/): .venv/bin/python scripts/relabel_seed.py [--firestore]
"""
import json
import os
import sys

OLD, NEW = "Demo supervisor", "Section supervisor"
NOTES = [" Note: Demo seed decision on a test call.", "Demo seed decision on a test call."]


def fix(v):
    if isinstance(v, dict):
        return {k: fix(x) for k, x in v.items()}
    if isinstance(v, list):
        return [fix(x) for x in v]
    if isinstance(v, str):
        for n in NOTES:
            v = v.replace(n, "")
        return v.replace(OLD, NEW)
    return v


def main():
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "demo", "seed.json")
    snap = json.load(open(path, encoding="utf-8"))
    about = snap.get("about")
    snap = fix(snap)
    snap["about"] = about.replace("'Demo supervisor'", "'Section supervisor'") if about else about
    json.dump(snap, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("seed.json relabelled")
    if "--firestore" in sys.argv:
        from google.cloud import firestore
        db = firestore.Client(project=os.environ.get("GOOGLE_CLOUD_PROJECT") or None)
        n = 0
        for col in ("tickets", "reviews", "audit", "calls"):
            for d in db.collection(col).stream():
                data = d.to_dict()
                new = fix(data)
                if new != data:
                    d.reference.set(new)
                    n += 1
        print(f"firestore: {n} documents relabelled")


if __name__ == "__main__":
    main()
