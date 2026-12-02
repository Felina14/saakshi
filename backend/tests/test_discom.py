"""The distributor's names come from one profile (data/discoms/<id>.json), not from the code."""
import json
import os

import pytest

from app import config, discom, messages, prompt


@pytest.fixture
def other_discom(tmp_path, monkeypatch):
    os.makedirs(tmp_path / "discoms")
    (tmp_path / "discoms" / "kesco.json").write_text(json.dumps({
        "id": "kesco", "short_name": "KESCO", "full_name": "Example Electricity Supply Co", "state": "Example",
        "complaint_system": "HelpDesk", "default_language": "kn", "languages": ["kn", "en"]}))
    for name in ("checklists.json", "policy.json", "glossary.json"):
        (tmp_path / name).write_text(open(os.path.join(config.DATA_DIR, name), encoding="utf-8").read())
    monkeypatch.setattr(config, "DATA_DIR", str(tmp_path))
    monkeypatch.setattr(config, "DISCOM", "kesco")
    discom.get.cache_clear()
    yield
    discom.get.cache_clear()


def test_default_is_tnpdcl():
    d = discom.get()
    assert d["short_name"] == "TNPDCL" and d["complaint_system"] == "Minnagam" and d["default_language"] == "ta"


def test_prompt_and_sms_follow_the_profile(other_discom):
    from app import grounding
    ticket = {"id": "TN-1", "language": "en", "type": "NO_SUPPLY", "connection": "single_phase", "section": "X"}
    checklist = grounding.get_checklist("NO_SUPPLY", "single_phase")
    text = prompt.system_instruction(ticket, checklist)
    assert "(KESCO)" in text and "TNPDCL" not in text
    assert messages.registered(ticket)["text"].startswith("KESCO: ")


def test_profile_must_be_complete(tmp_path, monkeypatch):
    os.makedirs(tmp_path / "discoms")
    (tmp_path / "discoms" / "bad.json").write_text(json.dumps({"id": "bad", "short_name": "BAD"}))
    monkeypatch.setattr(config, "DATA_DIR", str(tmp_path))
    monkeypatch.setattr(config, "DISCOM", "bad")
    discom.get.cache_clear()
    try:
        with pytest.raises(ValueError, match="missing"):
            discom.get()
    finally:
        discom.get.cache_clear()
