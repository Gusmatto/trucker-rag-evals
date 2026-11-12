import json
import re

import pytest

from src import config

FIELDS = {"id", "topic", "question", "answer", "source"}
ID_PATTERN = re.compile(r"^([A-Z]+)-\d{3}$")
PREFIX_TO_TOPIC = {
    "HOS": "hours_of_service",
    "ELD": "eld",
    "CDL": "licensing",
    "DA": "drug_alcohol",
    "INS": "inspection",
}


def load_entries(path=config.KNOWLEDGE_BASE_PATH):
    return json.loads(path.read_text(encoding="utf-8"))


def duplicate_ids(entries):
    ids = [entry["id"] for entry in entries]
    return sorted({i for i in ids if ids.count(i) > 1})


ENTRIES = load_entries()


def test_knowledge_base_is_not_empty():
    assert len(ENTRIES) > 0


@pytest.mark.parametrize("entry", ENTRIES, ids=lambda e: e.get("id", "?"))
def test_entry_has_exactly_the_required_fields(entry):
    assert set(entry) == FIELDS
    for field in FIELDS:
        assert isinstance(entry[field], str) and entry[field].strip(), field


@pytest.mark.parametrize("entry", ENTRIES, ids=lambda e: e.get("id", "?"))
def test_id_format_and_prefix_match_topic(entry):
    match = ID_PATTERN.match(entry["id"])
    assert match, f"bad id format: {entry['id']}"
    assert PREFIX_TO_TOPIC.get(match.group(1)) == entry["topic"]


def test_ids_are_unique():
    assert duplicate_ids(ENTRIES) == []


def test_duplicate_detection_catches_a_repeated_id():
    assert duplicate_ids(ENTRIES + [ENTRIES[0]]) == [ENTRIES[0]["id"]]
