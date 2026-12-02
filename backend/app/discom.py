"""The power distributor SAAKSHI is deployed for. One profile per distributor in data/discoms/<id>.json,
picked by DISCOM (default tnpdcl). Names here reach the agent's prompt, the SMS sender and the console;
everything else (agent, tools, approval) is the same for every distributor."""
import json
import os
from functools import lru_cache

from . import config

REQUIRED = ("id", "short_name", "full_name", "state", "complaint_system", "default_language", "languages")


@lru_cache(maxsize=None)
def get() -> dict:
    path = os.path.join(config.DATA_DIR, "discoms", f"{config.DISCOM}.json")
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    missing = [k for k in REQUIRED if not d.get(k)]
    if missing:
        raise ValueError(f"{path}: missing {', '.join(missing)}")
    return d
