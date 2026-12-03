"""Earlier complaints at the same service connection, from the complaint system (simulated: Minnagam's
history lives in data/complaint_history.json). Shown to the supervisor: a third phase fault in a month
points at a root cause, not a one-off fix. Read only."""
import json
import os
from datetime import datetime, timedelta

from . import config

WINDOW_DAYS = 90


def _load(name):
    with open(os.path.join(config.DATA_DIR, name), encoding="utf-8") as f:
        return json.load(f)


def service_no(ticket: dict) -> str | None:
    if ticket.get("service_no"):
        return ticket["service_no"]
    seed = next((t for t in _load("tickets.json") if t["id"] == ticket.get("id")), {})  # tickets stored before the field existed
    return seed.get("service_no")


def for_ticket(ticket: dict) -> dict | None:
    """{service_no, earlier: [...], same_type_30d, count_90d} or None if there is no earlier complaint."""
    sno = service_no(ticket)
    earlier = _load("complaint_history.json")["connections"].get(sno or "", [])
    opened = datetime.fromisoformat(ticket.get("opened_at") or datetime.now().astimezone().isoformat())
    recent = [e for e in earlier if opened - timedelta(days=WINDOW_DAYS) <= datetime.fromisoformat(e["opened_at"]) < opened]
    if not recent:
        return None
    same30 = [e for e in recent if e["type"] == ticket.get("type")
              and datetime.fromisoformat(e["opened_at"]) >= opened - timedelta(days=30)]
    return {"service_no": sno, "earlier": recent, "count_90d": len(recent), "same_type_30d": len(same30)}
