"""15 trial questions, scored four ways: python -m tests.trial_questions
They check that search works. They are too few to pick a winner, and stay out of the final 100."""
import statistics
import sys
import time
from datetime import date

from rag.search import METHODS, Searcher, load_records

TODAY = date(2026, 12, 29)
SWITCH = date(2027, 7, 1)
OLD_DAY = date(2025, 9, 1)
BANK, NBFC, OLD = "bank_directions_2026-10-01#", "nbfc_directions_2025-12-29#", "all_directions_2016#"
NEW = "bank_directions_2026-11-27#"

# notice: the paragraph the "Coming up" notice must name, or None for no notice.
# by_notice: no rule in force answers this, so only the notice is checked.
TRIAL = [dict(zip(("entity", "as_of", "question", "expected", "notice", "by_notice"), row)) for row in [
    ("bank", TODAY, "What must a bank do about money mule accounts?", BANK + "68", "68", False),
    ("bank", SWITCH, "How soon must a customer be told about a debit hold?", NEW + "68(3)", None, False),
    ("bank", TODAY, "What is a debit hold?", NEW + "5(2)(via)", "5(2)(via)", True),
    ("nbfc", TODAY, "What must an NBFC do about money mule accounts?", NBFC + "65", None, False),
    ("bank", OLD_DAY, "What are the rules on money mules?", OLD + "59", None, False),
    ("bank", OLD_DAY, "How often must KYC be updated?", OLD + "38", None, False),
    ("bank", TODAY, "How often must KYC be updated?", BANK + "42(1)", None, False),
    ("nbfc", TODAY, "How long must transaction records be kept?", NBFC + "47(1)", None, False),
    ("bank", TODAY, "How long must identity records be kept after an account closes?", BANK + "50(2)", None, False),
    ("bank", TODAY, "Can someone open an account under a fake name?", BANK + "17(1)", None, False),
    ("bank", TODAY, "Who approves opening an account for a politician?", BANK + "45(1)(iii)", None, False),
    ("bank", TODAY, "How quickly must KYC records go to CKYCR?", BANK + "65(2)", None, False),
    ("nbfc", TODAY, "Who is the beneficial owner of a trust?", NBFC + "5(1)(iv)(d)", None, False),
    ("bank", TODAY, "What is the most a small account can hold?", BANK + "28(3)", None, False),
    ("nbfc", TODAY, "Where must video KYC recordings be stored?", NBFC + "27(3)(i)", None, False),
]]


def find_rank(results, expected):
    return next((n for n, r in enumerate(results, start=1) if r["id"] == expected), None)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    searcher = Searcher(load_records())
    searcher.warm_up()
    for t in TRIAL:                                         # build the word indexes before timing
        searcher.search(t["question"], t["entity"], t["as_of"], "hybrid", notices=False)
    ranks, times, notice_times = {m: [] for m in METHODS}, {m: [] for m in METHODS}, []
    print(f"{'#':>2} " + "".join(f"{m:>15}" for m in METHODS) + "  notice  question")
    for number, t in enumerate(TRIAL, start=1):
        row = ""
        for m in METHODS:
            start = time.perf_counter()
            found = searcher.search(t["question"], t["entity"], t["as_of"], m, top=20, notices=False)
            times[m].append((time.perf_counter() - start) * 1000)
            if t["by_notice"]:
                row += f"{'-':>15}"
                continue
            rank = find_rank(found.results, t["expected"])
            ranks[m].append(rank)
            row += f"{rank or 'not in 20':>15}"
        start = time.perf_counter()
        named = [n["paragraph"] for n in searcher.coming_up(t["question"], t["entity"], t["as_of"])]
        notice_times.append((time.perf_counter() - start) * 1000)
        right = t["notice"] in named if t["notice"] else not named
        print(f"{number:>2} {row}  {'ok' if right else 'WRONG':<6}  {t['question']}")
    for label, limit in (("first", 1), ("in top 5", 5)):
        print(f"{label:<9}" + "  ".join(f"{m}: {sum(bool(r) and r <= limit for r in ranks[m])}/{len(ranks[m])}"
                                      for m in METHODS))
    print("typical ms (slowest)  " + "  ".join(
        f"{m}: {statistics.median(times[m]):.0f} ({max(times[m]):.0f})" for m in METHODS))
    print(f"notice ms: {statistics.median(notice_times):.0f} ({max(notice_times):.0f})")


if __name__ == "__main__":
    main()
