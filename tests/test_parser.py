"""Small made-up pages, one numbering rule per test."""
from rag.parser import parse_html


def page(body):
    return f"<html><body><table><tr><td>{body}</td></tr></table></body></html>".encode()


def parse(body, **kw):
    return {p.label: p for p in parse_html(page(body), **kw).paragraphs}


def test_nested_labels_are_joined_into_one_reference():
    got = parse("<p>5. Definitions</p><p>(1) In these</p><p>(i) Act means</p><p>(a) first</p><p>(b) second</p><p>(ii) Bank</p><p>(2) Other</p>")
    assert list(got) == ["5", "5(1)", "5(1)(i)", "5(1)(i)(a)", "5(1)(i)(b)", "5(1)(ii)", "5(2)"]


def test_inserted_labels_stay_at_the_same_level():
    got = parse("<p>5. D</p><p>(1) W</p><p>(2) X</p><p>" + "</p><p>".join(f"({r}) t" for r in "i ii iii iv v vi via vii viia viib viii viiia ix ixa ixb x".split()) + "</p>")
    assert "5(2)(via)" in got and "5(2)(viib)" in got and "5(2)(ixb)" in got and "5(2)(x)" in got


def test_number_with_letter_is_an_inserted_sub_paragraph():
    assert list(parse("<p>50. R</p><p>(1) a</p><p>(1A) b</p><p>(2) c</p>")) == ["50", "50(1)", "50(1A)", "50(2)"]


def test_letter_i_after_h_is_a_letter_not_a_roman_numeral():
    got = parse("<p>3. X</p>" + "".join(f"<p>({c}) t</p>" for c in "abcdefghij"))
    assert "3(i)" in got and "3(j)" in got and "3(h)(i)" not in got


def test_browser_generated_list_labels_are_worked_out():
    got = parse('<p>4. X</p><p>(a) Y</p><ol type="i"><li><p>one</p></li><span><li><p>two</p></li></span></ol><p>(b) Z</p>')
    assert got["4(a)(ii)"].text == "two" and "4(b)" in got


def test_list_start_number_is_respected():
    assert "4(c)" in parse('<p>4. X</p><ol type="a" start="3"><li><p>third</p></li></ol>')


def test_unnumbered_text_joins_the_paragraph_above():
    assert parse("<p>7. Rule.</p><p>Provided that Y.</p>")["7"].text == "Rule.\nProvided that Y."


def test_explanation_of_the_paragraph_joins_the_main_paragraph():
    got = parse("<p>7. Rule.</p><p>(1) Part.</p><p>Explanation: For the purpose of this paragraph, Z.</p>")
    assert "Explanation" in got["7"].text and "Explanation" not in got["7(1)"].text


def test_explanation_of_the_clause_joins_the_roman_clause():
    got = parse("<p>5. D</p><p>(1) X</p><p>(i) OVD</p><p>(a) sub</p><p>Explanation: For the purpose of this clause, Z.</p>")
    assert "Explanation" in got["5(1)(i)"].text


def test_footnote_mark_is_removed_and_its_note_kept():
    p = parse('<p>68. <sup title="Inserted with effect from X"><a>6</a></sup>Title on the 31<sup>st</sup> day</p>')["68"]
    assert p.text == "Title on the 31st day" and p.footnotes == ["Inserted with effect from X"]


def test_quoted_replacement_text_is_not_a_new_paragraph():
    got = parse("<p>4. Amend</p><p>(1) Paragraph 68 is replaced:</p><p>“68. New rule</p>")
    assert "68" not in got and "“68. New rule" in got["4(1)"].text


def test_headings_and_parent_text_are_kept_as_context():
    p = parse('<p class="head">Chapter I – Preliminary</p><p class="head">B. Applicability</p><p>3. These apply to:</p><p>(1) banks</p>')["3(1)"]
    assert (p.chapter, p.section, p.lead_in) == ("Chapter I – Preliminary", "B. Applicability", "These apply to:")


def test_annex_numbering_is_kept_apart_from_the_main_text():
    got = parse('<p>4. Insert:</p><p class="head">“Annex III - SOP</p><p class="head">1. Background</p><p>This SOP</p>')
    assert got["Annex III 1"].text == "Background\nThis SOP"


def test_parsing_can_stop_at_a_heading():
    assert list(parse('<p>1. A</p><p class="head">Annex I Digital</p><p>2. B</p>', stop_at="Annex I")) == ["1"]


def test_signature_ends_the_document():
    assert parse("<p>1. A</p><p>(A Name)<br>Chief General Manager</p><p>2026</p>")["1"].text == "A"


def test_table_rows_keep_their_cells_apart():
    assert "Type | PAN" in parse("<p>1. A</p><table class='tablebg'><tr><td>Type</td><td>PAN</td></tr></table>")["1"].text


def test_a_skipped_numeral_still_continues_the_list():
    assert "3(xii)" in parse("<p>3. D</p>" + "".join(f"<p>{r}. t</p>" for r in "i ii iii iv v vi vii viii ix x xii".split()))


def test_two_labels_on_one_line_are_both_read():
    got = parse("<p>4. (a) First</p><p>(b) Second</p>")
    assert got["4(a)"].text == "First" and got["4(b)"].text == "Second" and got["4"].text == ""


def test_double_letters_are_inserted_between_letters():
    assert list(parse("<p>16. X</p><p>(a) p</p><p>(aa) q</p><p>(ab) r</p><p>(b) s</p>")) == ["16", "16(a)", "16(aa)", "16(ab)", "16(b)"]


def test_capital_letters_are_labels_in_text_but_not_in_headings():
    got = parse('<p>41. X</p><p>A. one</p><p>B. two</p><p class="head">C. Next topic</p><p>42. Y</p>')
    assert list(got) == ["41", "41(A)", "41(B)", "42"] and got["42"].section == "C. Next topic"


def test_numbering_restarts_at_chapter_one():
    doc = parse_html(page('<p>Intro</p><p>2. In India</p><p class="head">CHAPTER I PRELIMINARY</p><p class="head">1. Short Title</p><p>2. Applies</p>'))
    assert [(p.label, p.text) for p in doc.paragraphs] == [("1", "Short Title"), ("2", "Applies")]
    assert "In India" in doc.front
