import json
import re

import pytest

from src import config
from src.dataset import load_golden_dataset

FIELDS = {"id", "input", "expected_output", "expected_sources", "category"}
STRING_FIELDS = ("id", "input", "expected_output", "category")
ID_PATTERN = re.compile(r"^GD-\d{3}$")
OUT_OF_SCOPE = "out_of_scope"

CASES = load_golden_dataset()
KB_ENTRIES = json.loads(config.KNOWLEDGE_BASE_PATH.read_text(encoding="utf-8"))
KB_TOPIC_BY_ID = {entry["id"]: entry["topic"] for entry in KB_ENTRIES}
VALID_CATEGORIES = set(KB_TOPIC_BY_ID.values()) | {OUT_OF_SCOPE}


def duplicate_ids(cases):
    ids = [case["id"] for case in cases]
    return sorted({i for i in ids if ids.count(i) > 1})


def unknown_sources(cases, known_ids):
    return sorted(
        {s for case in cases for s in case["expected_sources"] if s not in known_ids}
    )


def category_problems(case, topic_by_id):
    """Return a list of problems with a case's category vs its sources."""
    problems = []
    category = case["category"]
    sources = case["expected_sources"]
    if category == OUT_OF_SCOPE:
        if sources:
            problems.append("out_of_scope case must have empty expected_sources")
    else:
        if not sources:
            problems.append("in-scope case must have at least one expected source")
        elif topic_by_id.get(sources[0]) != category:
            problems.append("category does not match topic of first expected source")
    return problems


def test_golden_dataset_is_not_empty():
    assert len(CASES) > 0


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.get("id", "?"))
def test_case_has_exactly_the_required_fields(case):
    assert set(case) == FIELDS
    for field in STRING_FIELDS:
        assert isinstance(case[field], str) and case[field].strip(), field
    sources = case["expected_sources"]
    assert isinstance(sources, list)
    assert all(isinstance(s, str) and s.strip() for s in sources)


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.get("id", "?"))
def test_id_format(case):
    assert ID_PATTERN.match(case["id"]), f"bad id format: {case['id']}"


def test_ids_are_unique():
    assert duplicate_ids(CASES) == []


def test_every_expected_source_exists_in_knowledge_base():
    assert unknown_sources(CASES, set(KB_TOPIC_BY_ID)) == []


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.get("id", "?"))
def test_category_is_valid_and_consistent_with_sources(case):
    assert case["category"] in VALID_CATEGORIES
    assert category_problems(case, KB_TOPIC_BY_ID) == []


def test_dataset_has_both_in_scope_and_out_of_scope_cases():
    categories = {case["category"] for case in CASES}
    assert OUT_OF_SCOPE in categories
    assert categories - {OUT_OF_SCOPE}


# Negative tests: prove the checks above actually catch bad data.


def test_duplicate_detection_catches_a_repeated_id():
    assert duplicate_ids(CASES + [CASES[0]]) == [CASES[0]["id"]]


def test_unknown_source_detection_catches_a_typo():
    bad = dict(CASES[0], expected_sources=["HOS-999"])
    assert unknown_sources([bad], set(KB_TOPIC_BY_ID)) == ["HOS-999"]


def test_category_check_catches_mismatches():
    in_scope = next(c for c in CASES if c["category"] != OUT_OF_SCOPE)
    wrong_topic = dict(in_scope, category="eld" if in_scope["category"] != "eld" else "licensing")
    no_sources = dict(in_scope, expected_sources=[])
    out_with_sources = dict(in_scope, category=OUT_OF_SCOPE)
    assert category_problems(wrong_topic, KB_TOPIC_BY_ID)
    assert category_problems(no_sources, KB_TOPIC_BY_ID)
    assert category_problems(out_with_sources, KB_TOPIC_BY_ID)
