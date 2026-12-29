"""Checks on the 15 real RBI pages."""
import re
import shutil
from collections import Counter
from datetime import date

import pytest

from rag.build import DATA, build, check_files, load_documents, load_paragraph_dates, parse_document
from rag.status import status

NOW, LATER = date(2026, 12, 29), date(2027, 7, 1)
NOVEMBER = ["5(2)(via)", "5(2)(viia)", "5(2)(viib)", "5(2)(viiia)", "5(2)(ixa)", "5(2)(ixb)", "50(1A)", "68"]
OCT, NOV = "bank_directions_2026-10-01", "bank_directions_2026-11-27"


@pytest.fixture(scope="module")
def docs():
    return load_documents()


@pytest.fixture(scope="module")
def parsed(docs):
    return {d["doc_id"]: parse_document(d) for d in docs}


@pytest.fixture(scope="module")
def records():
    return build()


def texts(parsed_doc):
    return {p.label: re.sub(r"\s+", "", p.text) for p in parsed_doc.paragraphs}


def test_all_files_match_their_title_reference_and_hash(docs):
    assert len(docs) == 15
    check_files(docs)


def test_a_changed_file_is_detected(docs, tmp_path):
    shutil.copytree(DATA / "raw", tmp_path / "raw")
    f = tmp_path / "raw" / "all_directions_2016.html"
    f.write_bytes(f.read_bytes().replace(b"\r\n", b"\n"))
    with pytest.raises(ValueError, match="all_directions_2016.*hash"):
        check_files(docs, tmp_path / "raw")


@pytest.mark.parametrize("doc_id,last,skipped", [
    (OCT, 83, set()), (NOV, 83, set()), ("nbfc_directions_2025-12-29", 76, set()),
    ("all_directions_2016", 74, {33}), ("nbfc_draft_2025", 78, {73, 74, 75})])
def test_no_main_paragraph_is_missing(parsed, doc_id, last, skipped):
    got = [int(p.label) for p in parsed[doc_id].paragraphs if p.label.isdigit()]
    assert got == [n for n in range(1, last + 1) if n not in skipped]


def test_2016_direction_has_33a_and_33b_but_no_33(parsed):
    assert {"33A", "33B"} <= {p.label for p in parsed["all_directions_2016"].paragraphs}


@pytest.mark.parametrize("doc_id", [OCT, NOV, "nbfc_directions_2025-12-29"])
def test_no_reference_is_repeated_in_current_rules(parsed, doc_id):
    assert [k for k, n in Counter(p.label for p in parsed[doc_id].paragraphs).items() if n > 1] == []


def test_every_record_has_its_own_id(records):
    assert [k for k, n in Counter(r["id"] for r in records).items() if n > 1] == []


@pytest.mark.parametrize("doc_id,start", [
    (OCT, "These Directions shall be called"), (NOV, "These Directions shall be called"),
    ("nbfc_directions_2025-12-29", "These Directions shall be called"), ("all_directions_2016", "Short Title")])
def test_paragraph_1_is_the_short_title(parsed, doc_id, start):
    assert parsed[doc_id].paragraphs[0].text.startswith(start)


@pytest.mark.parametrize("doc_id", [OCT, NOV, "nbfc_directions_2025-12-29"])
def test_rbis_own_cross_references_lead_to_real_paragraphs(parsed, doc_id):
    """RBI writes "sub-clause (xiv) of clause (1) of paragraph 5": 5(1)(xiv) must exist."""
    labels = {p.label for p in parsed[doc_id].paragraphs}
    found = set()
    for p in parsed[doc_id].paragraphs:
        for sub, clause, para in re.findall(r"(?:sub-clause \((\w+)\) of )?clause \((\w+)\) of paragraph (\d+)", p.text):
            found.add(f"{para}({clause})" + (f"({sub})" if sub else ""))
        found |= set(re.findall(r"paragraph (\d+(?:\(\w+\))*)(?=[ ,.;)])(?! of (?:the )?(?!these|this))", p.text))
    assert len(found) >= 10 and found - labels == set()


def test_no_text_is_lost(parsed):
    """Compare letter counts of the page with everything we kept. Letters that
    can appear in labels, such as (viii), are left out because labels are moved."""
    def letters(s):
        return Counter(c for c in s.lower() if c in "opqrstuwyz")
    for doc_id, d in parsed.items():
        kept = " ".join([d.front, d.after, *d.headings, *(p.text for p in d.paragraphs)])
        assert letters(kept) == letters(d.source), doc_id


def test_november_changes_are_exactly_the_listed_paragraphs(parsed):
    old, new = texts(parsed[OCT]), texts(parsed[NOV])
    changed = {k for k in old.keys() | new.keys() if old.get(k) != new.get(k)}
    assert {k for k in changed if not any(k == p or k.startswith(p + "(") for p in NOVEMBER)} == set()
    assert set(NOVEMBER) <= changed


@pytest.mark.parametrize("label", NOVEMBER)
def test_november_paragraphs_start_on_1_july_2027(records, label):
    [r] = [r for r in records if r["doc_id"] == NOV and r["paragraph"] == label]
    assert (status(r, NOW), status(r, date(2027, 6, 30)), status(r, LATER)) == ("not_yet_in_force", "not_yet_in_force", "in_force")
    assert r["early_adoption"] is True


def test_only_november_changes_are_taken_from_the_november_page(records):
    got = {r["paragraph"] for r in records if r["doc_id"] == NOV}
    assert all(any(g == p or g.startswith(p + "(") for p in NOVEMBER) for g in got)
    assert "68(9)(iv)" in got


def test_old_money_mule_rule_applies_until_then(records):
    [r] = [r for r in records if r["doc_id"] == OCT and r["paragraph"] == "68"]
    assert "Money Mules" in r["text"] and r["early_adoption"] is True
    assert (status(r, NOW), status(r, LATER)) == ("in_force", "replaced")


def test_start_date_comes_from_the_amendment_itself(parsed):
    clause = {p.label: p.text for p in parsed["bank_amendment_2026-11-27"].paragraphs}["3(2)"]
    assert "July 1, 2027, or on such earlier date, as a bank may decide" in clause


def test_repeal_notice_names_the_2016_direction(parsed):
    text = " ".join(p.text for p in parsed["repeal_kyc2016_2025-11-28"].paragraphs)
    assert "today, repealed the RBI Master Direction DBR.AML.BC.No.81/14.01.001/2015-16" in text


@pytest.mark.parametrize("day", [NOW, LATER])
def test_repealed_and_draft_text_is_never_in_force(records, day):
    bad = [r["id"] for r in records if ("draft" in r["doc_id"] or r["doc_id"].startswith("all_")) and status(r, day) == "in_force"]
    assert bad == []


def test_one_version_of_each_rule_is_in_force_on_any_day(records):
    for day in (NOW, LATER):
        keys = Counter((r["entity"], r["paragraph"]) for r in records if r["role"] == "search" and status(r, day) == "in_force")
        assert [k for k, n in keys.items() if n > 1] == []


def test_every_dated_footnote_has_a_date_row(parsed):
    rows = load_paragraph_dates()
    for doc_id in (OCT, NOV, "nbfc_directions_2025-12-29"):
        for p in parsed[doc_id].paragraphs:
            if any("effect from" in f or "w.e.f" in f for f in p.footnotes):
                assert any(p.label == r["paragraph"] or p.label.startswith(r["paragraph"] + "(") for r in rows), (doc_id, p.label)


def test_every_date_row_matches_a_real_paragraph(parsed):
    for r in load_paragraph_dates():
        assert r["paragraph"] in {p.label for p in parsed[r["doc_id"]].paragraphs}


def test_status_is_not_stored(records):
    assert all("status" not in r for r in records)


@pytest.mark.parametrize("doc_id,label", [(OCT, "65(10)"), ("nbfc_directions_2025-12-29", "63(9)")])
def test_december_2025_explanation_is_filed_and_dated_on_its_own_sub_paragraph(records, doc_id, label):
    """The amendments add it "after sub-paragraph" (10) or (9) and leave the items inside unchanged."""
    rows = {r["paragraph"]: r for r in records if r["doc_id"] == doc_id}
    assert "Explanation: The RE that has last uploaded" in rows[label]["text"]
    assert rows[label]["start_date"] == "2025-12-29"
    inside = [r for k, r in rows.items() if k.startswith(label + "(")]
    assert inside and {r["start_date"] for r in inside} == {"2025-11-28"}
    assert not any("last uploaded or updated" in r["text"] for r in inside)
