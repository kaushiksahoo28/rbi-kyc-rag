import pytest

from rag.models import missing_files
from rag.search import main
from tests.trial_questions import TRIAL, find_rank, load_records

if missing_files():
    pytest.skip("models not downloaded: python -m rag.models", allow_module_level=True)

MULES = "What must a bank do about money mule accounts?"


def test_a_search_shows_the_rule_its_link_its_end_and_the_notice(capsys):
    main([MULES, "--entity", "bank", "--as-of", "2026-12-29"])
    shown = capsys.readouterr().out
    first = shown.index("1. Paragraph 68")
    assert "NotificationPreVersion.aspx?id=13141&Histid=369" in shown
    assert "ends on 2027-07-01" in shown[first:]
    assert "Coming up" in shown and "may adopt it earlier" in shown


def test_compare_runs_all_four_methods(capsys):
    main([MULES, "--entity", "bank", "--as-of", "2026-12-29", "--compare"])
    shown = capsys.readouterr().out
    assert all(f"== {m} " in shown for m in ("bm25", "vector", "hybrid", "hybrid-rerank"))


def test_filters_can_be_switched_off_from_the_command(capsys):
    main([MULES, "--entity", "bank", "--as-of", "2026-12-29", "--method", "bm25", "--top", "20",
          "--no-entity-filter", "--no-date-filter", "--include-amendments"])
    shown = capsys.readouterr().out
    assert "nbfc_directions_2025-12-29" in shown and "repealed" in shown and "bank_amendment_" in shown


def test_missing_old_wording_is_shown(capsys):
    main(["risk based approach", "--entity", "bank", "--as-of", "2026-09-01", "--method", "bm25"])
    assert "earlier wording is not saved: 5(1)(v), 11" in capsys.readouterr().out


def test_there_are_15_trial_questions_with_real_answers():
    ids = {r["id"] for r in load_records()}
    assert len(TRIAL) == 15 and all(t["expected"] in ids for t in TRIAL)


def test_rank_is_none_when_the_answer_is_not_found():
    assert find_rank([{"id": "a"}, {"id": "b"}], "b") == 2
    assert find_rank([{"id": "a"}], "b") is None
