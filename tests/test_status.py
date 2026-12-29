from datetime import date

import pytest

from rag.status import status

OLD = {"doc_type": "direction", "start_date": "2025-11-28", "end_date": "2027-07-01", "end_reason": "replaced"}
NEW = {"doc_type": "direction", "start_date": "2027-07-01", "end_date": None, "end_reason": None}


def test_rules_swap_over_on_the_start_day():
    assert (status(OLD, date(2027, 6, 30)), status(NEW, date(2027, 6, 30))) == ("in_force", "not_yet_in_force")
    assert (status(OLD, date(2027, 7, 1)), status(NEW, date(2027, 7, 1))) == ("replaced", "in_force")


def test_as_of_defaults_to_today():
    today = date.today().isoformat()
    assert status({**NEW, "start_date": today}) == "in_force"


@pytest.mark.parametrize("kind", ["draft", "press_release"])
def test_a_draft_is_never_in_force(kind):
    assert status({"doc_type": kind, "start_date": None, "end_date": None, "end_reason": None}, date(2030, 1, 1)) == "draft"


def test_dates_before_the_collection_are_refused():
    with pytest.raises(ValueError, match="2025-08-14"):
        status(OLD, date(2025, 8, 13))
