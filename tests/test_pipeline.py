"""Unit tests. They use a fake LLM client, so no API key or internet is needed.
Run: pytest -q
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import db  # noqa: E402
from app.pipeline import keyword_flags, process_call  # noqa: E402
from app.schemas import CallResult  # noqa: E402
from scripts.evaluate import compute_metrics  # noqa: E402


class FakeLLM:
    """Mimics client.chat.completions.create and returns a fixed JSON reply."""

    def __init__(self, reply: dict | str):
        content = reply if isinstance(reply, str) else json.dumps(reply)
        msg = SimpleNamespace(message=SimpleNamespace(content=content))
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=lambda **_: SimpleNamespace(choices=[msg]))
        )


GOOD_REPLY = {
    "intent": "will_pay",
    "sentiment": "neutral",
    "promised_date": "2026-12-06",
    "promised_amount": 8500,
    "compliance_flag": False,
    "compliance_reason": None,
    "summary": "Borrower promised to pay the full EMI on 6 December.",
}


def test_keyword_flags_detects_threats():
    t = "Agent: we will send police and you will go to jail. We know where you live."
    flags = keyword_flags(t)
    assert "police" in flags and "jail" in flags and "we know where you live" in flags


def test_keyword_flags_hinglish():
    assert "sharam" in keyword_flags("Agent: Sharam nahi aati?")
    assert keyword_flags("Agent: Thank you sir, have a nice day.") == []


def test_process_call_parses_llm_json():
    analysis, flags = process_call("Agent: hello\nBorrower: I'll pay", FakeLLM(GOOD_REPLY))
    assert analysis.intent.value == "will_pay"
    assert analysis.promised_amount == 8500
    assert flags == []


def test_process_call_handles_code_fenced_json():
    fenced = "```json\n" + json.dumps(GOOD_REPLY) + "\n```"
    analysis, _ = process_call("Agent: hi", FakeLLM(fenced))
    assert analysis.promised_date == "2026-12-06"


def test_keyword_check_overrides_missed_llm_flag():
    transcript = "Agent: Pay now or we will tell your family. You idiot."
    analysis, flags = process_call(transcript, FakeLLM(GOOD_REPLY))
    assert analysis.compliance_flag is True
    assert "idiot" in flags


def test_invalid_intent_rejected():
    bad = dict(GOOD_REPLY, intent="maybe")
    with pytest.raises(Exception):
        process_call("Agent: hi", FakeLLM(bad))


def test_db_roundtrip(tmp_path):
    analysis, flags = process_call("Agent: hi", FakeLLM(GOOD_REPLY))
    path = str(tmp_path / "test.db")
    call_id = db.save(CallResult(filename="a.mp3", transcript="Agent: hi",
                                 analysis=analysis, keyword_flags=flags), path)
    loaded = db.get_call(call_id, path)
    assert loaded.analysis.promised_amount == 8500
    assert len(db.list_calls(path)) == 1


def test_compute_metrics():
    rows = [
        {"label": {"intent": "will_pay", "promised_date": "2026-12-06", "promised_amount": 100,
                   "compliance_flag": False},
         "pred": {"intent": "will_pay", "promised_date": "2026-12-06", "promised_amount": 100.0,
                  "compliance_flag": False}},
        {"label": {"intent": "refuses", "promised_date": None, "promised_amount": None,
                   "compliance_flag": True},
         "pred": {"intent": "dispute", "promised_date": None, "promised_amount": None,
                  "compliance_flag": True}},
    ]
    m = compute_metrics(rows)
    assert m["intent_accuracy"] == 0.5
    assert m["date_accuracy"] == 1.0
    assert m["compliance_recall"] == 1.0
