import pytest

from src import config
from src.dataset import load_golden_dataset
from src.retriever import Retriever, tokenize

RETRIEVER = Retriever()
CASES = load_golden_dataset()
IN_SCOPE = [c for c in CASES if c["expected_sources"]]

# Measured with the plain BM25 retriever (no stemming, no threshold): none of the
# expected sources appear in the top 3. Vocabulary mismatch between how drivers
# ask and how the CFR text is worded. strict xfail: if retrieval improves and one
# of these starts passing, the test fails loudly so the list gets updated.
KNOWN_MISSES = {
    "GD-001": "'10 off' vs '10 consecutive hours off duty'",
    "GD-003": "'nap'/'clock' share no terms with HOS-002",
    "GD-004": "'pull over' vs 'interruption of 30 consecutive minutes'",
    "GD-007": "'get them back' vs 'reset'/'restart'",
    "GD-013": "'e-log' tokenizes to 'e' + 'log', KB says ELD",
    "GD-014": "'e-log' tokenizes to 'e' + 'log', KB says ELD",
    "GD-020": "'test' vs 'tested'/'testing' (no stemming)",
}
MIN_HIT_RATE = 0.65  # measured: 16/23 = 0.70


def hit(case, k=config.TOP_K):
    got = {r["id"] for r in RETRIEVER.retrieve(case["input"], k=k)}
    return bool(got & set(case["expected_sources"]))


# --- Unit tests on the retriever itself ---------------------------------


def test_returns_at_most_top_k():
    assert len(RETRIEVER.retrieve("driving hours on duty")) <= config.TOP_K


def test_respects_custom_k():
    assert len(RETRIEVER.retrieve("driving hours on duty", k=1)) == 1


def test_results_sorted_by_descending_score():
    scores = [r["score"] for r in RETRIEVER.retrieve("driving hours on duty")]
    assert scores == sorted(scores, reverse=True)


def test_results_have_kb_fields_and_positive_score():
    for r in RETRIEVER.retrieve("driving hours on duty"):
        assert {"id", "topic", "question", "answer", "source", "score"} <= set(r)
        assert r["score"] > 0


def test_empty_query_returns_nothing():
    assert RETRIEVER.retrieve("") == []


def test_stopword_only_query_returns_nothing():
    assert RETRIEVER.retrieve("what is the") == []


def test_query_with_no_kb_terms_returns_nothing():
    assert RETRIEVER.retrieve("xyzzy plugh") == []


def test_retrieval_is_deterministic():
    q = "how long can I drive after 10 hours off"
    assert RETRIEVER.retrieve(q) == RETRIEVER.retrieve(q)


def test_tokenizer_lowercases_keeps_numbers_drops_stopwords():
    assert tokenize("The 34-hour RESTART") == ["34", "hour", "restart"]


# --- Golden-driven retrieval quality ------------------------------------
# Out-of-scope cases are deliberately not asserted here: BM25 scores for
# out-of-scope noise overlap with scores of correct matches, so no threshold
# separates them. Refusing out-of-scope questions is the generator's job
# (steps 6-8).


def _param(case):
    marks = []
    if case["id"] in KNOWN_MISSES:
        marks.append(
            pytest.mark.xfail(strict=True, reason=KNOWN_MISSES[case["id"]])
        )
    return pytest.param(case, id=case["id"], marks=marks)


@pytest.mark.parametrize("case", [_param(c) for c in IN_SCOPE])
def test_an_expected_source_is_in_top_k(case):
    assert hit(case)


def test_aggregate_hit_rate_at_top_k():
    rate = sum(hit(c) for c in IN_SCOPE) / len(IN_SCOPE)
    assert rate >= MIN_HIT_RATE, f"hit@{config.TOP_K} = {rate:.2f}"


def test_known_misses_are_all_in_scope_golden_ids():
    assert set(KNOWN_MISSES) <= {c["id"] for c in IN_SCOPE}
