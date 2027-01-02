"""Filters, headings and warnings, on the real paragraphs. No models are needed here."""
from datetime import date

import pytest

from rag.answer import Answerer
from rag.answer import make_parser as answer_parser
from rag.search import IDEA, METHODS, Searcher, load_records
from rag.search import make_parser as search_parser

TODAY = date(2026, 12, 29)
SWITCH = date(2027, 7, 1)
OLD_DAY = date(2025, 9, 1)
OLD_68 = "bank_directions_2026-10-01#68"
NEW_68_3 = "bank_directions_2026-11-27#68(3)"
MULES = "What must a bank do about money mule accounts?"


@pytest.fixture(scope="module")
def searcher():
    return Searcher(load_records())


def pool(searcher, entity, day, **switches):
    return {r["id"]: r for r in searcher.pool(entity, day, **switches)}


def test_only_rules_in_force_for_the_entity_are_searched(searcher):
    for entity, doc in (("bank", "bank_directions_2026-10-01"), ("nbfc", "nbfc_directions_2025-12-29")):
        found = pool(searcher, entity, TODAY)
        assert found and {r["doc_id"] for r in found.values()} == {doc}


def test_bank_68_swaps_on_1_july_2027(searcher):
    before, after = pool(searcher, "bank", date(2027, 6, 30)), pool(searcher, "bank", SWITCH)
    assert OLD_68 in before and NEW_68_3 not in before
    assert NEW_68_3 in after and OLD_68 not in after


@pytest.mark.parametrize("entity", ["bank", "nbfc"])
def test_rules_for_all_entities_are_included(searcher, entity):
    found = pool(searcher, entity, OLD_DAY)
    assert {r["entity"] for r in found.values()} == {"all"}
    assert {"all_directions_2016#38", "all_directions_2016#59"} <= set(found)
    first = searcher.search("What are the rules on money mules?", entity, OLD_DAY, method="bm25", notices=False).results[0]
    assert first["id"] == "all_directions_2016#59"


def test_merged_amendments_are_left_out_unless_asked_for(searcher):
    assert not [r for r in pool(searcher, "bank", TODAY).values() if r["role"] == "evidence"]
    added = set(pool(searcher, "bank", TODAY, amendments=True)) - set(pool(searcher, "bank", TODAY))
    assert any(i.startswith("bank_amendment_2025-12-29") for i in added)


def test_each_filter_switches_off_on_its_own(searcher):
    no_entity = pool(searcher, "bank", TODAY, entity_filter=False)
    assert {r["entity"] for r in no_entity.values()} == {"bank", "nbfc"}
    no_date = pool(searcher, "bank", TODAY, date_filter=False)
    assert {"bank_directions_2026-10-01", "bank_directions_2026-11-27", "bank_draft_2026-09-11",
            "all_directions_2016"} == {r["doc_id"] for r in no_date.values()}


def test_headings_are_not_results_but_reach_the_paragraphs_below(searcher):
    found = pool(searcher, "bank", TODAY)
    assert "bank_directions_2026-10-01#42(3)" not in found          # "Individuals:"
    assert "bank_directions_2026-10-01#41" in found                 # a short but complete rule
    assert "bank_directions_2026-10-01#45" in found                 # holds a definition
    limit = found["bank_directions_2026-10-01#28(3)"]
    assert "small account" not in limit["text"].lower()
    assert "bank account" in searcher.search_text(limit)


def test_missing_old_wording_is_reported(searcher):
    early = searcher.search("risk based approach", "bank", date(2026, 9, 1), method="bm25", notices=False)
    assert {"5(1)(v)", "11"} == {g["paragraph"] for g in early.missing}
    assert searcher.search("risk based approach", "bank", TODAY, method="bm25", notices=False).missing == []


def test_dates_and_choices_we_cannot_serve_are_refused(searcher):
    with pytest.raises(ValueError):
        searcher.search(MULES, "bank", date(2025, 8, 13), method="bm25")
    with pytest.raises(ValueError):
        searcher.search(MULES, "insurer", TODAY, method="bm25")
    with pytest.raises(ValueError):
        searcher.search(MULES, "bank", TODAY, method="magic")


def test_future_rules_never_mix_with_todays_results(searcher):
    found = searcher.search("debit hold", "bank", TODAY, method="bm25", top=50, notices=False).results
    assert all(r["start_date"] <= "2026-12-29" for r in found)


def test_the_new_idea_reranks_the_top_10_from_each_search_once():
    class Fixed(Searcher):
        def by_words(self, question, pool):
            return [f"w{n}" for n in range(1, 21)]

        def by_meaning(self, question, pool):
            return ["w1"] + [f"m{n}" for n in range(1, 20)]

        def rerank(self, question, ids):
            self.read = ids
            return [(i, 0.0) for i in reversed(ids)]

    fixed = Fixed([])
    ranked = fixed.rank("made up", [], IDEA)
    assert sorted(fixed.read) == sorted([f"w{n}" for n in range(1, 11)] + [f"m{n}" for n in range(1, 10)])
    assert ranked == fixed.read[::-1]
    assert IDEA not in METHODS


def test_hybrid_with_the_reranker_is_the_default_everywhere():
    asked = []

    class Notes(Searcher):
        def rank(self, question, pool, method):
            asked.append(method)
            return []

        def coming_up(self, *a):
            return []

    Notes([]).search("made up", "bank", TODAY)
    assert Answerer(Notes([]), None).answer("made up", "bank", TODAY).status == "not_found"
    assert asked == ["hybrid-rerank", "hybrid-rerank"]
    for parser in (search_parser(), answer_parser()):
        assert parser.parse_args(["made up", "--entity", "bank"]).method == "hybrid-rerank"
