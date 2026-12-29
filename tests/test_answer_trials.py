from datetime import date

from rag.answer import Answer
from rag.search import load_records
from tests.answer_trials import TRIALS, most_requests, problems

IDS = {r["id"]: r for r in load_records()}


def made(number, status, text="", cited=(), notices=()):
    return problems(TRIALS[number - 1], Answer(status, date(2026, 12, 29), text, [IDS[i] for i in cited],
                                               coming_up=[IDS[i] for i in notices]))


def test_there_are_11_trials_and_every_expected_paragraph_exists():
    assert len(TRIALS) == 11
    assert all(p in IDS for t in TRIALS for p in t["cites"] + t["wrong"])


def test_question_6_needs_the_whole_condition():
    rule = ["bank_directions_2026-11-27#68(8)"]
    good = ("The bank must remove the hold on the 31st day if it is satisfied with the enhanced due diligence. "
            "Otherwise the hold continues.")
    assert made(6, "future_only", good, rule) == []
    assert made(6, "future_only", "The hold ends on the 31st day.", rule)
    assert made(6, "future_only", "It ends on the 31st day if the bank is satisfied with the due diligence.", rule)
    assert made(6, "not_found")


def test_question_4_needs_the_right_paragraph_or_the_situation():
    nbfc = "nbfc_directions_2025-12-29#27(2)"
    assert made(4, "answered", "Within three working days.", [nbfc + "(viii)"]) == []
    assert made(4, "answered", "Within three working days.", [nbfc + "(ix)"])
    assert made(4, "answered", "Within 3 working days, if it cannot be completed in one go.", [nbfc + "(ix)"]) == []
    assert made(4, "answered", "Within five days.", [nbfc + "(viii)"])


def test_corrected_conditions_keep_a_note_of_the_old_ones():
    assert [n for n, t in enumerate(TRIALS, 1) if t["was"]] == [4, 7]


def test_the_request_estimate_is_the_most_that_could_be_needed():
    # one answer, one more if a later rule may answer, and one check
    assert most_requests([0, 0, 3], second_check=False) == 4
    assert most_requests([0, 0, 3], second_check=True) == 7


def test_wrong_paragraphs_numbers_and_statuses_are_caught():
    small = ["bank_directions_2026-10-01#28(2)"]
    assert made(1, "answered", "Ten thousand rupees.", small) == []
    assert made(1, "answered", "₹50,000.", small) and made(1, "answered", "₹10,000.", []) and made(1, "not_found")
    tipping = "nbfc_directions_2025-12-29#"
    assert made(7, "not_found") == [] and made(7, "answered", "No.", [tipping + "52"]) == []
    assert made(7, "answered", "No.", [tipping + "20(4)"]) and made(7, "answered", "No.", [tipping + "19"])
    assert made(7, "answered", "No.", [tipping + "52", tipping + "19"])
    assert made(10, "not_found", notices=["bank_directions_2026-11-27#68(3)"])
    assert made(11, "not_found") == [] and made(11, "not_verified") == []
    assert made(11, "answered", "Banks may skip identity checks.", ["bank_directions_2026-10-01#1"])
