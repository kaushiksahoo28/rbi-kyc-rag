"""Measure search and answers on the 140 questions, in three rounds.

python -m rag.evaluate          print the tables from saved results: no models, key or requests
python -m rag.evaluate choose   search the choosing questions and apply the decision rules
python -m rag.evaluate final    run the final questions, once
python -m rag.evaluate check    for GitHub: has search got worse on the choosing questions?

Add --round 2 or --round 3 for a later round. Each round keeps its questions and results in its own folder.
Nothing is searched until every question is marked under checked, as "by me" or "by AI"."""
import argparse
import csv
import json
import statistics
import sys
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from rag.answer import SEND, Answerer
from rag.llm import LLM, LLMError
from rag.search import DATA, ENTITIES, IDEA, METHODS, Searcher, load_records
from rag.status import status

TOP = 5                                 # the tables count the top 5, however many the tool sends
BEFORE = ("vector", TOP)                # the method and number of paragraphs that rounds 1 and 2 used
RUNS = 3                                # each search is timed this often, and the middle time counts
GAIN = 2                                # how many more questions the new idea must find
MARKS = ("right", "incomplete", "wrong")
CHECKED = ("by me", "by AI")            # who checked a question against RBI's text
# Groq's price in dollars for a million tokens
PRICE = {"input": 0.33, "output": 0.71, "looked_up": "2026-12-30",
         "url": "https://console.groq.com/docs/model/openai/gpt-oss-120b"}

NAMES = {"bm25": "Word search (BM25)", "vector": "Vector", "hybrid": "Hybrid",
         "hybrid-rerank": "Hybrid with reranker", IDEA: "New idea: rerank the top 10 from each"}
SWITCHES = {"on": {}, "entity off": {"entity_filter": False}, "date off": {"date_filter": False},
            "both off": {"entity_filter": False, "date_filter": False}}
FAULTS = {"not_yet_in_force": "not yet in force", "draft": "draft"}
FAULT_NAMES = ("wrong entity", "repealed or replaced", "not yet in force", "draft")


@dataclass(frozen=True)
class Round:
    folder: Path
    numbers: tuple = (TOP,)    # how many paragraphs to try sending to the LLM

    @property
    def questions(self):
        return self.folder / "questions.csv"

    @property
    def searches(self):         # what each search returned
        return self.folder / "searches.json"

    @property
    def answers(self):          # the final answers and their marks
        return self.folder / "results.csv"


ROUNDS = {1: Round(DATA), 2: Round(DATA / "round2", (5, 8, 10)),
          3: Round(DATA / "round3", (5, 8, 10))}


# The questions

def load_rows(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def save_rows(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def load_questions(path):
    return [{**row, "as_of": date.fromisoformat(row["as_of"]),
             "acceptable_paragraphs": [i for i in row["acceptable_paragraphs"].split("; ") if i]}
            for row in load_rows(path)]


def problem(q, searcher):
    """The first mistake in a question, or None. Paragraphs are looked up by number, not searched for."""
    for name, allowed in (("entity", ENTITIES), ("set", ("choosing", "final")), ("checked", (*CHECKED, "no")),
                          ("expected_result", ("answered", "future_only", "not_found"))):
        if q[name] not in allowed:
            return f"{name} must be one of: {', '.join(allowed)}"
    paragraphs, expected = q["acceptable_paragraphs"], q["expected_result"]
    if bool(paragraphs) == (expected == "not_found"):
        return "a paragraph is needed, unless the expected result is not_found"
    find = searcher.later_rules if expected == "future_only" else searcher.pool
    known = {r["id"] for r in find(q["entity"], q["as_of"])}
    unknown = [i for i in paragraphs if i not in known]
    return f"not among the rules for that entity and date: {', '.join(unknown)}" if unknown else None


def problems(questions, searcher):
    names = [q["id"] for q in questions]
    found = [f"{name}: used twice" for name in dict.fromkeys(names) if names.count(name) > 1]
    return found + [f"{q['id']}: {p}" for q in questions if (p := problem(q, searcher))]


def acceptable(questions, expected):
    return {q["id"]: q["acceptable_paragraphs"] for q in questions if q["expected_result"] == expected}


# Search

def position(ids, right):
    """Where the first acceptable paragraph is, counting from 1, or None."""
    return next((n for n, i in enumerate(ids, start=1) if i in right), None)


def search_once(searcher, q, method, top=TOP, **switches):
    return [r["id"] for r in searcher.search(q["question"], q["entity"], q["as_of"], method, top=top,
                                             notices=False, **switches).results]


def timed_searches(searcher, q, methods, keep):
    """The results of each method. They take turns, so that a slow moment does not count against only one."""
    top, times = {}, {m: [] for m in methods}
    for _ in range(RUNS):
        for m in methods:
            searcher.last_reranked = (None, [])     # otherwise the reranker would only work the first time
            start = time.perf_counter()
            top[m] = search_once(searcher, q, m, keep)
            times[m].append((time.perf_counter() - start) * 1000)
    return {m: {"top": top[m], "ms": round(statistics.median(times[m]), 1)} for m in methods}


def later_search(searcher, q):
    """The later rules the LLM would be shown. There are none unless the "Coming up" notice appears."""
    if not searcher.coming_up(q["question"], q["entity"], q["as_of"]):
        return []
    return [r["id"] for r in searcher.rank_later(q["question"], q["entity"], q["as_of"], SEND)]


def run_search(searcher, questions, methods, keep=TOP):
    """Every method on every question, with the paragraphs that were acceptable at the time."""
    searcher.warm_up()
    # The first uses of a model are slower, and the first search for a date builds its word index.
    search_once(searcher, questions[0], "hybrid-rerank")
    for q in questions:
        search_once(searcher, q, "hybrid")
    timed = {q["id"]: timed_searches(searcher, q, methods, keep) for q in questions}
    future = acceptable(questions, "future_only")
    return {
        "run_on": date.today().isoformat(),
        "answered": acceptable(questions, "answered"),
        "future": future,
        "results": {m: {name: found[m] for name, found in timed.items()} for m in methods},
        "later": {q["id"]: later_search(searcher, q) for q in questions if q["id"] in future},
    }


def found_by(results, answered, top=TOP):
    """The questions with an acceptable paragraph in the top results."""
    return {name for name, right in answered.items() if position(results[name]["top"][:top], right)}


def typical_ms(results):
    return statistics.median(r["ms"] for r in results.values())


def choose(results, answered, top=TOP):
    """The rules fixed in the README before any search was run."""
    found = {m: found_by(results[m], answered, top) for m in results}
    most = max(len(found[m]) for m in METHODS)
    close = [m for m in METHODS if len(found[m]) >= most - 1]
    winner = min(close, key=lambda m: (typical_ms(results[m]), -len(found[m])))
    if IDEA in found and found[IDEA] >= found[winner] and len(found[IDEA] - found[winner]) >= GAIN:
        return IDEA
    return winner


def choose_number(results, answered, numbers=(5, 8, 10)):
    """Rounds 2 and 3: how many paragraphs to send, and the method. The rules are in data/round2/plan.md."""
    best = {n: max(len(found_by(results[m], answered, n)) for m in METHODS) for n in numbers}
    send = next(n for n in numbers if best[n] >= best[numbers[-1]] - 1)
    method = choose(results, answered, send)
    old_method, old_send = BEFORE
    before = len(found_by(results[old_method], answered, old_send))
    enough = len(found_by(results[method], answered, send)) >= before + GAIN
    return (send, method) if enough else (old_send, old_method)


# Filters off

def faults(record, q):
    """Why a paragraph does not apply to the question's entity and date."""
    state = status(record, q["as_of"])
    return (["wrong entity"] if record["entity"] not in (q["entity"], "all") else []) + (
        [] if state == "in_force" else [FAULTS.get(state, "repealed or replaced")])


def filters_off(searcher, questions, method):
    """The first result for every question, with each filter on or off."""
    return {name: {q["id"]: next(iter(search_once(searcher, q, method, **switches)), None) for q in questions}
            for name, switches in SWITCHES.items()}


def examples(first, questions, records, most=3):
    """Real cases with both filters off. A kind of fault not shown yet comes first."""
    cases = [(q, records[i]) for q in questions if (i := first["both off"][q["id"]]) and faults(records[i], q)]
    chosen, seen = [], set()
    for q, r in cases:
        if tuple(faults(r, q)) not in seen:
            seen.add(tuple(faults(r, q)))
            chosen.append((q, r))
    return (chosen + [c for c in cases if c not in chosen])[:most]


# Answers

class Metered:
    """The LLM, adding up the time, tokens and requests of one answer."""

    def __init__(self, llm):
        self.llm = llm
        self.reset()

    def reset(self):
        self.outside = self.seconds = 0     # time spent in ask, and the part of it that was not waiting
        self.input = self.output = self.requests = 0
        self.error = None

    def ask(self, *a, **k):
        start = time.perf_counter()
        try:
            reply = self.llm.ask(*a, **k)
        except LLMError as error:
            self.error = error.kind
            raise
        finally:
            self.outside += time.perf_counter() - start
        usage = self.llm.last["usage"] or {}
        self.seconds += self.llm.last["seconds"]
        self.input += usage.get("prompt_tokens", 0)
        self.output += usage.get("completion_tokens", 0)
        self.requests += 1
        return reply


def answer_all(questions, answerer, metered, method, path):
    """Answer the questions not answered yet, saving each one at once. False if a limit or a fault stopped it."""
    rows = load_rows(path) if path.exists() else []
    done = {r["id"] for r in rows}
    for q in questions:
        if q["id"] in done:
            continue
        metered.reset()
        start = time.perf_counter()
        result = answerer.answer(q["question"], q["entity"], q["as_of"], method)
        seconds = time.perf_counter() - start - metered.outside + metered.seconds
        # A reply in the wrong format is a result. Anything else, such as a limit, is not the answer's fault.
        if metered.error not in (None, "bad_reply", "cut_off"):
            print(f"Stopped at {q['id']}: {result.reason}")
            return False
        rows.append({
            "id": q["id"], "question": q["question"], "status": result.status, "answer": result.text,
            "cited": "\n".join(f'{c["id"]}: "{c["quote"]}"' for c in result.citations), "reason": result.reason,
            "seconds": round(seconds, 1), "input_tokens": metered.input, "output_tokens": metered.output,
            "requests": metered.requests, "model": metered.llm.model, "mark": ""})
        save_rows(path, rows)
        print(f"{q['id']}: {result.status}")
    return True


# The tables

def times(n):
    return f"{n} time" + ("" if n == 1 else "s")


def search_table(run, answered):
    lines = ["| Method | Right paragraph first | In the top 5 | Typical time | Slowest |", "|---|---|---|---|---|"]
    for method, results in run["results"].items():
        places = [position(results[name]["top"][:TOP], right) for name, right in answered.items()]
        lines.append(f"| {NAMES[method]} | {places.count(1)} of {len(places)} | {len(places) - places.count(None)} of "
                     f"{len(places)} | {typical_ms(results):.0f} ms | {max(r['ms'] for r in results.values()):.0f} ms |")
    return "\n".join(lines)


def numbers_table(run, numbers):
    """How many questions have a right paragraph if more paragraphs are sent."""
    lines = [f"| Method | {' | '.join(f'Top {n}' for n in numbers)} |", "|---" * (len(numbers) + 1) + "|"]
    for method, results in run["results"].items():
        counts = [len(found_by(results, run["answered"], n)) for n in numbers]
        lines.append(f"| {NAMES[method]} | " + " | ".join(f"{c} of {len(run['answered'])}" for c in counts) + " |")
    return "\n".join(lines)


def search_report(run, questions):
    """The scores as run, and again if acceptable paragraphs were changed afterwards."""
    lines = [search_table(run, run["answered"]), ""]
    if run["future"]:
        found = sum(bool(position(run["later"][name], right)) for name, right in run["future"].items())
        lines += [f"Rules that start later: found for {found} of {len(run['future'])} questions. The reranker always "
                  "finds these, whichever method is chosen, so they are not in the table.", ""]
    now = {name: right for name, right in acceptable(questions, "answered").items() if name in run["answered"]}
    if now != run["answered"]:
        lines += ["The acceptable paragraphs were changed after the run. With the changed list:", "",
                  search_table(run, now), ""]
    return lines


def filters_table(first, questions, records):
    lines = [f"| Filters | {' | '.join(n.capitalize() for n in FAULT_NAMES)} | Any of these |", "|---" * 6 + "|"]
    for name in SWITCHES:
        found = [faults(records[i], q) for q in questions if (i := first[name][q["id"]])]
        counts = [sum(n in f for f in found) for n in FAULT_NAMES] + [sum(map(bool, found))]
        lines.append(f"| {name.capitalize()} | " + " | ".join(f"{c} of {len(questions)}" for c in counts) + " |")
    return "\n".join(lines)


def answer_table(questions, rows, price):
    unknown = {r["mark"] for r in rows} - {*MARKS, ""}
    if unknown:
        raise ValueError(f"A mark must be one of {', '.join(MARKS)}, not {', '.join(sorted(unknown))}")
    marks, seconds = [r["mark"] for r in rows], [float(r["seconds"]) for r in rows]
    used = [sum(int(r[f"{kind}_tokens"]) for r in rows) for kind in ("input", "output")]
    cost = "price not looked up" if not price else \
        f"${(used[0] * price['input'] + used[1] * price['output']) / 1_000_000:.4f}"
    lines = ["| Right | Incomplete | Wrong | Typical time | Slowest | Tokens | Cost at the paid price |",
             "|---" * 7 + "|",
             "| " + " | ".join(f"{marks.count(m)} of {len(rows)}" for m in MARKS) +
             f" | {statistics.median(seconds):.1f} s | {max(seconds):.1f} s | {sum(used):,} | {cost} |", ""]
    if len(rows) < len(questions):
        lines.append(f"{len(rows)} of {len(questions)} questions answered so far.")
    if missing := marks.count(""):
        lines.append(f"{missing} answer{'' if missing == 1 else 's'} not marked yet.")
    no_answer = {q["id"] for q in questions if q["expected_result"] == "not_found"}
    said = {r["id"] for r in rows if r["status"] == "not_found"}
    lines.append(f'The tool said "not found" {times(len(said))} and was right {times(len(said & no_answer))}. '
                 f"It said so for {len(said & no_answer)} of the {len(no_answer)} questions with no answer.")
    lines.append("It cost nothing on the free tier." + (
        f" Paid price from {price['url']} on {price['looked_up']}." if price else ""))
    return "\n".join(lines)


def report(questions, saved, rows, records, numbers=(TOP,)):
    if not saved:
        return "No results yet. Run the choose command first."
    parts = {name: [q for q in questions if q["set"] == name] for name in ("choosing", "final")}
    chosen, send = NAMES[saved["choosing"]["chosen"]], saved["choosing"].get("send", TOP)
    lines = [f"## Choosing questions ({len(parts['choosing'])})", "",
             *search_report(saved["choosing"], parts["choosing"])]
    if len(numbers) > 1:
        lines += [numbers_table(saved["choosing"], numbers), ""]
    lines += [f"Chosen by the rules: {chosen}, sending {send} paragraphs.", ""]
    if "final" in saved:
        by_id, first = {r["id"]: r for r in records}, saved["final"]["filters"]
        lines += [f"## Final questions ({len(parts['final'])})", "", *search_report(saved["final"], parts["final"])]
        if send > TOP:
            lines += [numbers_table(saved["final"], (TOP, send)), ""]
        lines += ["## Filters off: how often the first result does not apply", "", f"Search method: {chosen}.", "",
                  filters_table(first, parts["final"], by_id), ""]
        for q, r in examples(first, parts["final"], by_id):
            lines += [f"- \"{q['question']}\" ({q['entity']}, {q['as_of']}): the first result was paragraph "
                      f"{r['paragraph']} of {r['title']}, {' and '.join(faults(r, q))}. {r['url']}"]
        lines.append("")
    if rows:
        lines += [f"## Answers ({', '.join(sorted({r['model'] for r in rows}))})", "",
                  answer_table(parts["final"], rows, PRICE)]
    return "\n".join(lines)


# The commands

def ready_llm():
    llm = LLM()
    if not llm.local and not llm._key:
        raise LLMError("no_key", "No API key found. Add LLM_API_KEY to the .env file.")
    return llm


def load_saved(files):
    return json.loads(files.searches.read_text(encoding="utf-8")) if files.searches.exists() else {}


def save_searches(files, saved):
    files.searches.write_text(json.dumps(saved, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")


def load_answers(files):
    return load_rows(files.answers) if files.answers.exists() else []


def unchecked(questions):
    return sum(q["checked"] not in CHECKED for q in questions)


def ready_searcher(questions):
    """A searcher, only if every question is checked and has no mistakes."""
    if left := unchecked(questions):
        sys.exit(f"{left} of {len(questions)} questions are not checked yet. Nothing was searched.")
    searcher = Searcher(load_records())
    if found := problems(questions, searcher):
        sys.exit("\n".join(["Fix the questions file first. Nothing was searched.", *found]))
    return searcher


def run_choose(files, questions, saved):
    if "final" in saved:
        sys.exit("The final questions have already been run, so the choice cannot change.")
    choosing, more = [q for q in questions if q["set"] == "choosing"], len(files.numbers) > 1
    run = run_search(ready_searcher(questions), choosing, METHODS if more else (*METHODS, IDEA), files.numbers[-1])
    if more:
        run["send"], run["chosen"] = choose_number(run["results"], run["answered"], files.numbers)
    else:
        run["chosen"] = choose(run["results"], run["answered"])
    save_searches(files, {"choosing": run})


def run_final(files, questions, saved):
    final = [q for q in questions if q["set"] == "final"]
    answered = {r["id"] for r in load_answers(files)}
    if "final" in saved and all(q["id"] in answered for q in final):
        sys.exit("The final questions have already been run. They are only run once.")
    searcher = ready_searcher(questions)
    if "choosing" not in saved:
        sys.exit("Run the choose command first.")
    if (send := saved["choosing"].get("send", TOP)) != SEND:
        sys.exit(f"The rules chose {send} paragraphs, but rag/answer.py sends {SEND}. Change SEND first.")
    chosen, llm = saved["choosing"]["chosen"], ready_llm()
    if "final" not in saved:
        run = run_search(searcher, final, (*METHODS, IDEA) if chosen == IDEA else METHODS, send)
        run["filters"] = filters_off(searcher, final, chosen)
        saved["final"] = run
        save_searches(files, saved)
    metered = Metered(llm)
    if not answer_all(final, Answerer(searcher, metered), metered, chosen, files.answers):
        sys.exit(f"{len(load_answers(files))} of {len(final)} answered. Run the same command again later to carry on.")


def run_check(files, questions, saved):
    """Compare search now with the saved run, on the choosing questions and the chosen method only."""
    if unchecked(questions) or "choosing" not in saved:
        print("Skipped: the questions are not all checked yet, or there is no saved run to compare with.")
        return
    searcher, run = ready_searcher(questions), saved["choosing"]
    choosing = [q for q in questions if q["set"] == "choosing"]
    answered, method, send = acceptable(choosing, "answered"), run["chosen"], run.get("send", TOP)
    searcher.warm_up()
    now = {q["id"]: {"top": search_once(searcher, q, method, send)} for q in choosing if q["id"] in answered}
    before, after = (len(found_by(found, answered, send)) for found in (run["results"][method], now))
    print(f"{NAMES[method]}: {after} of {len(answered)} questions have a right paragraph in the top {send}. "
          f"The saved run had {before}.")
    if after < before:
        sys.exit("Search got worse.")


def main(arguments=None):
    parser = argparse.ArgumentParser(prog="python -m rag.evaluate", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", nargs="?", choices=("choose", "final", "check"))
    parser.add_argument("--round", type=int, choices=tuple(ROUNDS), default=1)
    a = parser.parse_args(arguments)
    files = ROUNDS[a.round]
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    questions, saved = load_questions(files.questions), load_saved(files)
    if a.command == "check":
        return run_check(files, questions, saved)
    try:
        if a.command:
            {"choose": run_choose, "final": run_final}[a.command](files, questions, saved)
        print(report(questions, load_saved(files), load_answers(files), load_records(), files.numbers))
    except LLMError as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
