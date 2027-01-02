"""The evaluation, on made-up rules and made-up questions. Nothing here searches data/questions.csv."""
import csv
import json
from datetime import date

import pytest

from rag import evaluate
from rag.answer import SEND, Answerer
from rag.evaluate import (ROUNDS, SWITCHES, Metered, Round, answer_all, answer_table, choose, choose_number, examples,
                          faults, filters_off, load_questions, position, problems, run_search, save_rows, search_table)
from rag.llm import LLMError
from rag.search import DEFAULT, IDEA, METHODS, Searcher, load_records

TODAY = date(2026, 12, 29)


def rule(name, entity="bank", start="2026-01-01", end="", reason="", doc_type="direction"):
    return {"id": name, "doc_id": name.split("#")[0], "paragraph": name.split("#")[1], "text": f"Text of {name}.",
            "section": "", "lead_in": "", "entity": entity, "role": "search", "doc_type": doc_type,
            "start_date": start, "end_date": end, "end_reason": reason, "issued": "2026-01-01",
            "early_adoption": False, "url": f"https://example.org/{name}", "title": f"Title of {name}"}


RULES = [rule(f"bank#{n}") for n in range(1, 9)] + [
    rule("nbfc#1", "nbfc"), rule("old#1", "all", "2025-08-14", "2026-01-01", "repealed"),
    rule("new#1", start="2027-07-01"), rule("draft#1", start="", doc_type="draft")]


def ask(name, expected="answered", right=("bank#1",), entity="bank", checked="by AI", part="final", kind="everyday"):
    return {"id": name, "checked": checked, "type": kind, "entity": entity, "as_of": TODAY, "question": f"Made up {name}?",
            "expected_result": expected, "acceptable_paragraphs": list(right), "expected_answer": "", "condition": "",
            "set": part}


class Scripted(Searcher):
    """Made-up rules, with every ranking fixed by the test: {(question id, method): paragraph ids}."""

    def __init__(self, ranks=None, notices=(), later=()):
        super().__init__(RULES)
        self.ranks, self.notices, self.later, self.searched = ranks or {}, notices, later, []

    def warm_up(self):
        pass

    def rank(self, question, pool, method):
        self.searched.append((question, method))
        allowed = {r["id"] for r in pool}
        wanted = self.ranks.get((question.split()[2][:-1], method), [f"bank#{n}" for n in range(1, 9)])
        return [i for i in wanted if i in allowed]

    def coming_up(self, *a):
        return [{**self.record(i), "kind": "new"} for i in self.notices]

    def rank_later(self, *a):
        return [self.record(i) for i in self.later]


# The questions file

def write_questions(path, *rows):
    save_rows(path, [{**r, "as_of": r["as_of"].isoformat(),
                      "acceptable_paragraphs": "; ".join(r["acceptable_paragraphs"])} for r in rows])


def test_questions_are_read_with_dates_and_lists(tmp_path):
    write_questions(tmp_path / "q.csv", ask("a", right=["bank#1", "bank#2"]), ask("b", "not_found", []))
    a, b = load_questions(tmp_path / "q.csv")
    assert a["as_of"] == TODAY and a["acceptable_paragraphs"] == ["bank#1", "bank#2"]
    assert b["acceptable_paragraphs"] == []


def test_mistakes_in_the_questions_file_are_named():
    s = Scripted()
    assert problems([ask("a"), ask("b", "future_only", ["new#1"]), ask("c", "not_found", [])], s) == []
    for wrong in (ask("x", right=["bank#99"]), ask("x", right=["nbfc#1"]), ask("x", right=["new#1"]), ask("x", right=[]),
                  ask("x", "not_found", ["bank#1"]), ask("x", "future_only", ["bank#1"]), ask("x", entity="insurer"),
                  ask("x", part="later"), ask("x", "maybe"), ask("x", checked="soon"), ask("x", checked="yes")):
        found = problems([wrong], s)
        assert len(found) == 1 and found[0].startswith("x:"), wrong
    assert problems([ask("a"), ask("a")], s) == ["a: used twice"]
    assert s.searched == []


def test_the_real_questions_file_has_no_mistakes():
    # This reads the file and looks paragraphs up by number. It does not search.
    s, final = Searcher(load_records()), {}
    for number, choosing in ((1, 20), (2, 35), (3, 115)):
        questions = load_questions(ROUNDS[number].questions)
        assert problems(questions, s) == []
        final[number] = {q["question"] for q in questions if q["set"] == "final"}
        assert len(final[number]) == 40 and sum(q["set"] == "choosing" for q in questions) == choosing
    everything = {q["question"] for q in load_questions(ROUNDS[1].questions)}
    assert len(everything | final[2] | final[3]) == 140         # the 40 new questions of each round are all different


def test_round_3_chooses_on_every_question_used_before():
    first, second, third = ({q["id"]: q for q in load_questions(ROUNDS[n].questions)} for n in (1, 2, 3))
    choosing = {name: {**q, "set": ""} for name, q in third.items() if q["set"] == "choosing"}
    assert choosing == {name: {**q, "set": ""} for name, q in (first | second).items()}


# Scoring search

def test_position_is_the_first_acceptable_paragraph():
    assert position(["x", "b", "a"], ["a", "b"]) == 2
    assert position(["x"], ["a"]) is None and position([], ["a"]) is None


def test_a_run_keeps_the_top_five_and_what_was_acceptable_that_day():
    questions = [ask("a", right=["bank#6"]), ask("b", "not_found", []), ask("c", "future_only", ["new#1"])]
    run = run_search(Scripted(notices=["new#1"], later=["new#1"]), questions, METHODS)
    assert set(run["results"]) == set(METHODS)
    assert run["results"]["bm25"]["a"]["top"] == [f"bank#{n}" for n in range(1, 6)]
    assert run["results"]["bm25"]["b"]["ms"] >= 0
    assert run["answered"] == {"a": ["bank#6"]} and run["future"] == {"c": ["new#1"]}
    assert run["later"] == {"c": ["new#1"]}
    json.dumps(run)


def test_a_future_rule_counts_only_if_the_tool_would_look_at_later_rules():
    questions = [ask("c", "future_only", ["new#1"])]
    assert run_search(Scripted(later=["new#1"]), questions, ["bm25"])["later"] == {"c": []}


def test_the_reranker_starts_fresh_for_every_timing():
    class Remembers(Scripted):
        def rank(self, *a):
            seen.append(self.last_reranked[0] is None)
            self.last_reranked = ("kept", []), []
            return super().rank(*a)
    seen = []
    run_search(Remembers(), [ask("a")], ["hybrid-rerank", IDEA])
    assert len(seen) > 6 and all(seen[-6:])         # two methods, timed three times each


def test_models_are_warm_and_methods_take_turns_so_that_noise_does_not_favour_one():
    s = Scripted()
    run_search(s, [ask("a"), ask("b")], ["vector", "hybrid"])
    order = [(q.split()[2][0], m) for q, m in s.searched]
    turns = ["vector", "hybrid"] * 3
    assert order[-12:] == [("a", m) for m in turns] + [("b", m) for m in turns]
    assert {q for q, m in order[:-12] if m == "hybrid"} == {"a", "b"}      # every question once, untimed


# The decision rules

def results(ms, **found):
    """Made-up results for questions 1 to 6: which were found by each method, and its time."""
    return {m.replace("_", "-"): {str(n): {"top": ["right"] if n in hits else ["other"], "ms": ms[m]}
                                  for n in range(1, 7)} for m, hits in found.items()}


SIX = {str(n): ["right"] for n in range(1, 7)}
SPEED = {"bm25": 5, "vector": 20, "hybrid": 25, "hybrid_rerank": 700, "each_rerank": 700}


def test_most_right_paragraphs_wins():
    assert choose(results(SPEED, bm25={1}, vector={1, 2}, hybrid={1, 2, 3}, hybrid_rerank={1, 2, 3, 4, 5}), SIX) \
        == "hybrid-rerank"


def test_the_faster_wins_if_within_one_question():
    assert choose(results(SPEED, bm25={1, 2}, vector={1, 2, 3, 4}, hybrid={5}, hybrid_rerank={1, 2, 3, 4, 5}), SIX) \
        == "vector"


def test_the_one_that_found_more_wins_if_the_times_are_equal():
    same = {**SPEED, "bm25": 20}
    assert choose(results(same, bm25={1}, vector={1, 2}, hybrid=set(), hybrid_rerank=set()), SIX) == "vector"


def test_the_new_idea_must_gain_two_and_lose_none():
    base = {"bm25": {1}, "vector": {1, 2, 3}, "hybrid": {1}, "hybrid_rerank": {1}}
    assert IDEA == "each-rerank"
    assert choose(results(SPEED, **base, each_rerank={1, 2, 3, 4, 5}), SIX) == IDEA
    assert choose(results(SPEED, **base, each_rerank={1, 2, 3, 4}), SIX) == "vector"
    assert choose(results(SPEED, **base, each_rerank={1, 2, 4, 5, 6}), SIX) == "vector"


def test_questions_without_a_paragraph_do_not_count():
    r = results(SPEED, bm25={1, 2, 3, 4}, vector={5, 6}, hybrid=set(), hybrid_rerank=set())
    assert choose(r, {"5": ["right"], "6": ["right"]}) == "vector"


def test_the_search_table_counts_first_and_top_five():
    run = {"answered": {"a": ["p"], "b": ["p"]}, "results": {"bm25": {
        "a": {"top": ["p"], "ms": 4}, "b": {"top": ["x", "p"], "ms": 10}, "n": {"top": ["x"], "ms": 6}}}}
    assert "| Word search (BM25) | 1 of 2 | 2 of 2 | 6 ms | 10 ms |" in search_table(run, run["answered"])


# Filters off

def test_faults_name_what_is_wrong_with_a_result():
    q, by_id = ask("a"), {r["id"]: r for r in RULES}
    assert faults(by_id["bank#1"], q) == []
    assert faults(by_id["nbfc#1"], q) == ["wrong entity"]
    assert faults(by_id["old#1"], q) == ["repealed or replaced"]
    assert faults(by_id["new#1"], q) == ["not yet in force"]
    assert faults(by_id["draft#1"], q) == ["draft"]
    assert faults(by_id["new#1"], {**q, "entity": "nbfc"}) == ["wrong entity", "not yet in force"]


def test_each_filter_is_switched_off_and_the_first_result_kept():
    s = Scripted({("a", "bm25"): ["nbfc#1", "old#1", "bank#1"], ("b", "bm25"): ["draft#1", "bank#2"]})
    first = filters_off(s, [ask("a"), ask("b")], "bm25")
    assert first == {"on": {"a": "bank#1", "b": "bank#2"}, "entity off": {"a": "nbfc#1", "b": "bank#2"},
                     "date off": {"a": "old#1", "b": "draft#1"}, "both off": {"a": "nbfc#1", "b": "draft#1"}}
    assert set(first) == set(SWITCHES)


def test_examples_show_different_faults_first_and_at_most_three():
    names = ["nbfc#1", "nbfc#1", "old#1", "bank#1", "draft#1"]
    questions = [ask(str(n)) for n in range(5)]
    chosen = examples({"both off": {str(n): i for n, i in enumerate(names)}}, questions, {r["id"]: r for r in RULES})
    assert [r["id"] for _, r in chosen] == ["nbfc#1", "old#1", "draft#1"]


# Answers

class FakeLLM:
    """One reply per request: a dictionary, or an error to raise."""
    model = "made-up-model"

    def __init__(self, *replies):
        self.replies, self.asked, self.last = list(replies), 0, None

    def ask(self, *a, **k):
        self.asked += 1
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        self.last = {"usage": {"prompt_tokens": 1000, "completion_tokens": 100}, "seconds": 2.0}
        return reply


NO = {"answered": False, "answer": "", "citations": []}
YES = {"answered": True, "answer": "Yes.", "citations": [{"label": "P1", "quote": "Text of bank#1."}]}


def run_answers(path, questions, *replies, searcher=None):
    llm = FakeLLM(*replies)
    metered = Metered(llm)
    finished = answer_all(questions, Answerer(searcher or Scripted(), metered), metered, "bm25", path)
    return finished, llm, list(csv.DictReader(open(path, encoding="utf-8", newline=""))) if path.exists() else []


def test_answers_are_saved_with_time_and_tokens(tmp_path):
    finished, _, rows = run_answers(tmp_path / "r.csv", [ask("a"), ask("b", "not_found", [])], YES, NO)
    assert finished and [r["status"] for r in rows] == ["answered", "not_found"]
    assert rows[0]["answer"] == "Yes." and rows[0]["cited"] == 'bank#1: "Text of bank#1."'
    assert (rows[0]["input_tokens"], rows[0]["output_tokens"], rows[0]["requests"]) == ("1000", "100", "1")
    assert 2.0 <= float(rows[0]["seconds"]) < 3 and rows[0]["mark"] == ""


def test_both_requests_count_when_later_rules_are_asked_about(tmp_path):
    later = {**YES, "citations": [{"label": "P1", "quote": "Text of new#1."}]}
    _, _, rows = run_answers(tmp_path / "r.csv", [ask("c", "future_only", ["new#1"])], NO, later,
                             searcher=Scripted(notices=["new#1"], later=["new#1"]))
    assert rows[0]["status"] == "future_only" and rows[0]["requests"] == "2" and rows[0]["input_tokens"] == "2000"


def test_a_daily_limit_stops_the_run_and_the_next_run_carries_on(tmp_path):
    path, questions = tmp_path / "r.csv", [ask("a"), ask("b"), ask("c")]
    finished, _, rows = run_answers(path, questions, YES, LLMError("daily_limit", "used up"))
    assert not finished and [r["id"] for r in rows] == ["a"]
    finished, llm, rows = run_answers(path, questions, YES, YES)
    assert finished and llm.asked == 2 and [r["id"] for r in rows] == ["a", "b", "c"]


def test_a_broken_reply_is_a_result_and_not_a_reason_to_stop(tmp_path):
    finished, _, rows = run_answers(tmp_path / "r.csv", [ask("a"), ask("b")], LLMError("cut_off", "Cut off."), YES)
    assert finished and rows[0]["status"] == "unavailable" and rows[0]["reason"] == "Cut off."


def answer(name, status, mark="", seconds="2", tokens=("1000", "100")):
    return {"id": name, "status": status, "mark": mark, "seconds": seconds, "input_tokens": tokens[0],
            "output_tokens": tokens[1], "requests": "1"}


def test_the_answer_table_counts_marks_not_found_time_tokens_and_cost():
    questions = [ask("a"), ask("b"), ask("c", "not_found", []), ask("d", "not_found", [])]
    rows = [answer("a", "answered", "right", "1"), answer("b", "not_found", "wrong", "2"),
            answer("c", "not_found", "right", "3"), answer("d", "answered", "wrong", "8")]
    text = answer_table(questions, rows, {"input": 0.5, "output": 5.0, "looked_up": "2026-12-29", "url": "https://x"})
    assert "| 2 of 4 | 0 of 4 | 2 of 4 | 2.5 s | 8.0 s | 4,400 | $0.0040 |" in text
    assert 'said "not found" 2 times and was right 1 time' in text
    assert "1 of the 2 questions with no answer" in text


def test_the_answer_table_says_what_is_missing():
    questions = [ask("a"), ask("b")]
    text = answer_table(questions, [answer("a", "answered")], None)
    assert "1 of 2 questions answered so far" in text and "1 answer not marked yet" in text
    assert "price not looked up" in text
    with pytest.raises(ValueError):
        answer_table(questions, [answer("a", "answered", "mostly")], None)


# The commands

@pytest.fixture
def files(tmp_path, monkeypatch):
    """The commands with made-up questions, rules and replies, saving to a temporary folder."""
    def use(*questions, replies=(), ranks=None, second=()):
        write_questions(tmp_path / "questions.csv", *questions)
        searcher, llm = Scripted(ranks), FakeLLM(*replies)
        (tmp_path / "round2").mkdir(exist_ok=True)
        write_questions(tmp_path / "round2" / "questions.csv", *(second or questions))
        monkeypatch.setattr(evaluate, "ROUNDS", {1: Round(tmp_path), 2: Round(tmp_path / "round2", (5, 8, 10))})
        monkeypatch.setattr(evaluate, "SEND", 5)        # whatever the tool sends today
        monkeypatch.setattr(evaluate, "load_records", lambda: RULES)
        monkeypatch.setattr(evaluate, "Searcher", lambda records: searcher)
        monkeypatch.setattr(evaluate, "ready_llm", lambda: llm)
        return searcher, llm
    use.folder = tmp_path
    return use


@pytest.mark.parametrize("command", ["choose", "final"])
def test_nothing_is_searched_until_every_question_is_checked(files, command):
    searcher, llm = files(ask("a", part="choosing"), ask("b", checked="no"))
    with pytest.raises(SystemExit) as stopped:
        evaluate.main([command])
    assert "1 of 2 questions" in str(stopped.value) and "Nothing was searched" in str(stopped.value)
    assert searcher.searched == [] and llm.asked == 0
    assert not (files.folder / "searches.json").exists()


def test_a_question_may_be_checked_by_me_or_by_ai(files):
    searcher, _ = files(ask("a", part="choosing", checked="by me"), ask("b", checked="by AI"))
    evaluate.main(["choose"])
    assert searcher.searched and (files.folder / "searches.json").exists()


def test_github_check_is_skipped_until_there_is_something_to_compare(files, capsys):
    searcher, _ = files(ask("a", part="choosing", checked="no"))
    evaluate.main(["check"])
    assert "Skipped" in capsys.readouterr().out and searcher.searched == []
    searcher, _ = files(ask("a", part="choosing"))
    evaluate.main(["check"])
    assert "Skipped" in capsys.readouterr().out and searcher.searched == []


def test_choose_searches_only_the_choosing_questions(files, capsys):
    searcher, _ = files(ask("a", part="choosing"), ask("b"))
    evaluate.main(["choose"])
    assert {q for q, _ in searcher.searched} == {"Made up a?"}
    assert {m for _, m in searcher.searched} == {*METHODS, IDEA}
    saved = json.loads((files.folder / "searches.json").read_text(encoding="utf-8"))
    assert saved["choosing"]["chosen"] in METHODS and "final" not in saved
    assert "Chosen" in capsys.readouterr().out


def test_final_needs_a_chosen_method_first(files):
    searcher, _ = files(ask("a", part="choosing"), ask("b"))
    with pytest.raises(SystemExit, match="choose"):
        evaluate.main(["final"])
    assert searcher.searched == []


def test_final_runs_once_on_the_final_questions_only(files, capsys):
    searcher, llm = files(ask("a", part="choosing"), ask("b"), replies=[YES])
    evaluate.main(["choose"])
    searcher.searched.clear()
    evaluate.main(["final"])
    assert {q for q, _ in searcher.searched} == {"Made up b?"} and llm.asked == 1
    searcher.searched.clear()
    for command in ("final", "choose"):
        with pytest.raises(SystemExit, match="already"):
            evaluate.main([command])
    assert searcher.searched == [] and llm.asked == 1


def test_an_unfinished_final_run_continues_without_searching_for_scores_again(files):
    searcher, llm = files(ask("a", part="choosing"), ask("b"), ask("c"),
                          replies=[YES, LLMError("daily_limit", "used up"), YES])
    evaluate.main(["choose"])
    with pytest.raises(SystemExit, match="1 of 2"):
        evaluate.main(["final"])
    before = (files.folder / "searches.json").read_text(encoding="utf-8")
    searcher.searched.clear()
    evaluate.main(["final"])
    assert (files.folder / "searches.json").read_text(encoding="utf-8") == before
    assert {q for q, _ in searcher.searched} == {"Made up c?"} and llm.asked == 3


def test_github_check_fails_only_when_search_gets_worse(files, capsys):
    searcher, _ = files(ask("a", part="choosing"), ask("b", part="choosing"), ask("c"))
    evaluate.main(["choose"])
    searcher.searched.clear()
    evaluate.main(["check"])
    assert "2 of 2" in capsys.readouterr().out and not any("Made up c?" in q for q, _ in searcher.searched)
    searcher.ranks = {("a", m): ["bank#7"] for m in (*METHODS, IDEA)}
    with pytest.raises(SystemExit, match="worse"):
        evaluate.main(["check"])


def test_the_plain_command_prints_saved_results_without_searching(files, capsys):
    searcher, llm = files(ask("a", part="choosing"), ask("b"), replies=[YES])
    evaluate.main([])
    assert "No results yet" in capsys.readouterr().out
    evaluate.main(["choose"])
    evaluate.main(["final"])
    capsys.readouterr()
    searcher.searched.clear()
    evaluate.main([])
    text = capsys.readouterr().out
    assert searcher.searched == [] and llm.asked == 1
    for words in ("Choosing questions", "Final questions", "Filters off", "Answers"):
        assert words in text


def test_a_paragraph_added_after_the_run_gives_both_scores(files, capsys):
    files(ask("a", part="choosing"), ask("b", right=["bank#7"]), replies=[YES])
    evaluate.main(["choose"])
    evaluate.main(["final"])
    capsys.readouterr()
    evaluate.main([])
    assert "after the run" not in capsys.readouterr().out
    write_questions(files.folder / "questions.csv", ask("a", part="choosing"), ask("b", right=["bank#7", "bank#1"]))
    evaluate.main([])
    text = capsys.readouterr().out
    assert "| 0 of 1 | 0 of 1 |" in text and "| 1 of 1 | 1 of 1 |" in text and "after the run" in text


# Round 2

def ranked(places, ms):
    """Made-up results: where the right paragraph came for each question, or None."""
    return {f"q{n}": {"top": ["right" if n_ == place else f"x{n_}" for n_ in range(1, 11)], "ms": ms}
            for n, place in enumerate(places)}


def made_up_run(vector, reranked):
    results = {"bm25": ranked([None] * 5, 1), "vector": ranked(vector, 2), "hybrid": ranked([None] * 5, 3),
               "hybrid-rerank": ranked(reranked, 900)}
    return results, {f"q{n}": ["right"] for n in range(5)}


def test_more_paragraphs_are_sent_only_if_that_finds_enough_more():
    # 3 in the top 5, 4 in the top 10: within one, so 5 is enough and nothing changes.
    assert choose_number(*made_up_run([1, 1, 1, 9, None], [None] * 5)) == (5, "vector")
    # 2 in the top 5, 4 in the top 8, 5 in the top 10: 8 is the smallest within one of the best.
    assert choose_number(*made_up_run([1, 1, 7, 7, 9], [None] * 5)) == (8, "vector")


def test_another_method_wins_only_with_two_more_than_round_1():
    assert choose_number(*made_up_run([1, 1, None, None, None], [1, 1, 1, None, None])) == (5, "vector")
    assert choose_number(*made_up_run([1, 1, None, None, None], [1, 1, 1, 1, None])) == (5, "hybrid-rerank")


def test_round_2_uses_its_own_files_and_leaves_round_1_alone(files, capsys):
    searcher, llm = files(ask("a", part="choosing"), ask("b"), replies=[YES, YES],
                          second=[ask("a", part="choosing"), ask("c")])
    evaluate.main(["choose"])
    evaluate.main(["final"])
    before = {p.name: p.read_bytes() for p in files.folder.glob("*.*")}
    searcher.searched.clear()
    evaluate.main(["choose", "--round", "2"])
    assert {m for _, m in searcher.searched} == set(METHODS) and {q for q, _ in searcher.searched} == {"Made up a?"}
    assert "Top 8" in capsys.readouterr().out
    evaluate.main(["final", "--round", "2"])
    assert "Made up b?" not in {q for q, _ in searcher.searched} and llm.asked == 2
    assert {p.name: p.read_bytes() for p in files.folder.glob("*.*")} == before
    assert [r["id"] for r in evaluate.load_rows(files.folder / "round2" / "results.csv")] == ["c"]
    with pytest.raises(SystemExit, match="already"):
        evaluate.main(["final", "--round", "2"])


def test_the_final_run_refuses_a_number_of_paragraphs_the_tool_does_not_send(files):
    searcher, llm = files(ask("a", part="choosing"), ask("b"))
    evaluate.main(["choose", "--round", "2"])
    path = files.folder / "round2" / "searches.json"
    saved = json.loads(path.read_text(encoding="utf-8"))
    saved["choosing"]["send"] = 8
    path.write_text(json.dumps(saved), encoding="utf-8")
    searcher.searched.clear()
    with pytest.raises(SystemExit, match="8 paragraphs"):
        evaluate.main(["final", "--round", "2"])
    assert searcher.searched == [] and llm.asked == 0


# Round 3: the tool may send more than 5 paragraphs

def choose_eight(files):
    """A second round that chose 8 paragraphs, where the right one comes 7th."""
    searcher, llm = files(ask("z", part="choosing"), ask("y"), replies=[YES],
                          second=[ask("a", right=["bank#7"], part="choosing"), ask("b", right=["bank#7"])])
    evaluate.main(["choose", "--round", "2"])
    path = files.folder / "round2" / "searches.json"
    saved = json.loads(path.read_text(encoding="utf-8"))
    saved["choosing"]["send"] = 8
    path.write_text(json.dumps(saved), encoding="utf-8")
    return searcher, llm, path


def test_github_check_counts_as_many_paragraphs_as_the_round_chose(files, capsys):
    searcher, _, _ = choose_eight(files)
    capsys.readouterr()
    evaluate.main(["check", "--round", "2"])
    assert "1 of 1 questions have a right paragraph in the top 8. The saved run had 1." in capsys.readouterr().out
    searcher.ranks = {("a", m): ["bank#1"] for m in METHODS}
    with pytest.raises(SystemExit, match="worse"):
        evaluate.main(["check", "--round", "2"])


def test_the_final_run_keeps_and_shows_as_many_paragraphs_as_are_sent(files, capsys, monkeypatch):
    _, _, path = choose_eight(files)
    monkeypatch.setattr(evaluate, "SEND", 8)
    capsys.readouterr()
    evaluate.main(["final", "--round", "2"])
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert len(saved["final"]["results"]["bm25"]["b"]["top"]) == 8
    final = capsys.readouterr().out.split("## Final questions")[1]
    assert "| Word search (BM25) | 0 of 1 | 0 of 1 |" in final      # first, and in the top 5
    assert "| Method | Top 5 | Top 8 |" in final and "| Word search (BM25) | 0 of 1 | 1 of 1 |" in final


def test_the_tool_uses_what_round_3_chose():
    chosen = evaluate.load_saved(ROUNDS[3])["choosing"]
    assert (DEFAULT, SEND) == (chosen["chosen"], chosen["send"])
