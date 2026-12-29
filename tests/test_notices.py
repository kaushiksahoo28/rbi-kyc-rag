"""The "Coming up" notice, with the real models."""
from datetime import date

import pytest

from rag.models import missing_files
from rag.search import Searcher, load_records

if missing_files():
    pytest.skip("models not downloaded: python -m rag.models", allow_module_level=True)

TODAY = date(2026, 12, 29)


@pytest.fixture(scope="module")
def searcher():
    return Searcher(load_records())


def coming(searcher, question, entity="bank", day=TODAY):
    return [n["paragraph"] for n in searcher.search(question, entity, day).coming_up]


def test_money_mule_question_returns_todays_rule_and_flags_the_new_one(searcher):
    found = searcher.search("What must a bank do about money mule accounts?", "bank", TODAY)
    assert found.results[0]["id"] == "bank_directions_2026-10-01#68"
    replaced = [n for n in found.coming_up if n["kind"] == "replaced"]
    assert [(n["paragraph"], n["start_date"], n["early_adoption"]) for n in replaced] == [("68", "2027-07-01", True)]


def test_a_brand_new_rule_is_flagged(searcher):
    assert "5(2)(via)" in coming(searcher, "What is a debit hold?")


@pytest.mark.parametrize("question", [
    "Can someone open an account under a fake name?",
    "How often must KYC be updated?",
    "How long must identity records be kept after an account closes?",
    "Who approves opening an account for a politician?",
    "How quickly must KYC records go to CKYCR?",
    "What is the most a small account can hold?",
    # A future paragraph is in the top 5 for these, but never first.
    "When must a suspicious transaction report be filed?",
    "How are complaints about KYC handled?",
    "What must be done with dormant accounts?",
    "Who is the Principal Officer?",
])
def test_unrelated_questions_get_no_notice(searcher, question):
    assert coming(searcher, question) == []


def test_no_notice_for_nbfcs_or_once_the_rule_has_started(searcher):
    assert coming(searcher, "What must an NBFC do about money mule accounts?", "nbfc") == []
    assert coming(searcher, "What must a bank do about money mule accounts?", day=date(2027, 7, 1)) == []


def test_no_notice_of_a_rule_not_yet_issued_on_that_day(searcher):
    assert coming(searcher, "What must a bank do about money mule accounts?", day=date(2026, 11, 26)) == []
    assert coming(searcher, "What are the rules on money mules?", day=date(2025, 9, 1)) == []


def test_the_notice_is_the_same_whichever_method_ranks_the_results(searcher):
    question = "What must a bank do about money mule accounts?"
    notices = [searcher.search(question, "bank", TODAY, method=m).coming_up for m in ("bm25", "vector", "hybrid")]
    assert notices[0] and all(n == notices[0] for n in notices)
