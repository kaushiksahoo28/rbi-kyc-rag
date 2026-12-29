"""Work out a rule's status on a given day. The status itself is never stored."""
from datetime import date

EARLIEST = date(2025, 8, 14)    # the oldest saved wording; we hold nothing for earlier days


def status(record, as_of=None):
    day = as_of or date.today()
    if day < EARLIEST:
        raise ValueError(f"The collection only covers dates from {EARLIEST}")
    if record["doc_type"] in ("draft", "press_release"):
        return "draft"
    if day < date.fromisoformat(record["start_date"]):
        return "not_yet_in_force"
    if record["end_date"] and day >= date.fromisoformat(record["end_date"]):
        return record["end_reason"]     # "repealed" or "replaced"
    return "in_force"
