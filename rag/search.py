"""Search the paragraphs: python -m rag.search "your question" --entity bank"""
import argparse
import csv
import hashlib
import json
import sys
import time
from dataclasses import dataclass, field
from datetime import date
from functools import cached_property
from pathlib import Path

import numpy as np

from rag.bm25 import BM25
from rag.fusion import fuse
from rag.status import status

DATA = Path(__file__).parent.parent / "data"
VECTORS = Path(__file__).parent.parent / "models" / "vectors.npz"
ENTITIES = ("bank", "nbfc")
METHODS = ("bm25", "vector", "hybrid", "hybrid-rerank")
DEFAULT = "hybrid-rerank"   # chosen in round 3
IDEA = "each-rerank"        # tested in step 4 and not used: rerank the top 10 from each search
FUSE_TOP = 50       # how many results of each search go into fusion
RERANK_TOP = 20     # how many fused results the reranker reads
EACH_TOP = 10       # how many results of each search IDEA reranks
REPLACED_TOP = 3    # flag a replacement when the ending rule is this high
NEW_TOP = 3         # show at most this many brand-new paragraphs


@dataclass
class Found:
    results: list
    coming_up: list = field(default_factory=list)   # issued rules that start later
    missing: list = field(default_factory=list)     # paragraphs whose wording on that day is not saved


def load_records():
    """The paragraphs, each with the day it was issued. Later changes carry their amendment's date."""
    with open(DATA / "documents.csv", encoding="utf-8", newline="") as f:
        documents = {row["doc_id"]: row for row in csv.DictReader(f)}
    with open(DATA / "paragraphs.jsonl", encoding="utf-8") as f:
        records = [json.loads(line) for line in f]
    for r in records:
        source = (r["date_source"] or "").split(" ")[0]
        r["issued"] = documents.get(source, documents[r["doc_id"]])["issued"]
        r["title"] = documents[r["doc_id"]]["title"]
    return records


class Searcher:
    def __init__(self, records):
        self.records = records
        self.position = {r["id"]: i for i, r in enumerate(records)}
        parents = set()
        for r in records:
            name = r["paragraph"]
            while "(" in name:
                name = name[:name.rindex("(")]
                parents.add((r["doc_id"], name))
        self.headings = {r["id"] for r in records if (r["doc_id"], r["paragraph"]) in parents
                         and len(r["text"].split()) <= 25 and not r["text"].rstrip().endswith(".")}
        self.bm25_indexes = {}
        self.last_reranked = (None, [])

    # What may be searched

    def pool(self, entity, as_of, entity_filter=True, date_filter=True, amendments=False):
        """The paragraphs to rank. Rules for "all" entities count for banks and NBFCs alike."""
        return [r for r in self.records
                if r["id"] not in self.headings
                and (not entity_filter or r["entity"] in (entity, "all"))
                and (not date_filter or status(r, as_of) == "in_force")
                and (amendments or r["role"] != "evidence")]

    def later_rules(self, entity, as_of):
        """Rules already issued on that day which start later."""
        return [r for r in self.records if r["entity"] in (entity, "all") and r["role"] != "evidence"
                and status(r, as_of) == "not_yet_in_force" and r["issued"] <= as_of.isoformat()]

    def missing_wording(self, entity, as_of):
        """Changed paragraphs whose earlier wording was in force on that day but is not saved."""
        day = as_of.isoformat()
        live = {r["doc_id"] for r in self.records if r["role"] == "search" and status(r, as_of) == "in_force"}
        late = [r for r in self.records if r["role"] == "search" and r["doc_id"] in live
                and r["entity"] in (entity, "all") and r["start_date"] > day]
        names = {(r["doc_id"], r["paragraph"]) for r in late}
        return [r for r in late if not any(r["paragraph"].startswith(p + "(") and d == r["doc_id"] for d, p in names)]

    # Ranking

    @staticmethod
    def parent_text(r):
        return " ".join(t for t in (r["section"], r["lead_in"]) if t)

    def search_text(self, r):
        return f"{self.parent_text(r)} {r['text']}".strip()

    @cached_property
    def embedder(self):
        from rag.models import Embedder
        return Embedder()

    @cached_property
    def reranker(self):
        from rag.models import Reranker
        return Reranker()

    @cached_property
    def vectors(self):
        """A vector for every piece of text, and the record each belongs to. Saved after the first run."""
        from rag.models import FILES, split_long
        pieces, owners = [], []
        for i, r in enumerate(self.records):
            for piece in split_long(self.parent_text(r), r["text"], self.embedder.count_tokens):
                pieces.append(piece)
                owners.append(i)
        key = hashlib.sha256(json.dumps([FILES[0][3], pieces]).encode()).hexdigest()
        if VECTORS.exists():
            with np.load(VECTORS) as saved:
                if str(saved["key"]) == key:
                    return saved["vectors"], np.array(owners)
        print("Making vectors. This happens once and takes a minute or two.")
        unique = list(dict.fromkeys(pieces))
        made = dict(zip(unique, self.embedder.passages(unique)))
        vectors = np.array([made[p] for p in pieces])
        np.savez(VECTORS, key=key, vectors=vectors)
        return vectors, np.array(owners)

    def warm_up(self):
        """Load the models now, so that timings cover searching only."""
        self.vectors
        self.reranker

    def by_words(self, question, pool):
        ids = tuple(r["id"] for r in pool)
        if ids not in self.bm25_indexes:
            self.bm25_indexes[ids] = BM25([self.search_text(r) for r in pool])
        return [ids[i] for i in self.bm25_indexes[ids].rank(question)]

    def by_meaning(self, question, pool):
        vectors, owners = self.vectors
        best = np.full(len(self.records), -1.0)
        np.maximum.at(best, owners, vectors @ self.embedder.question(question))     # best piece counts
        return sorted((r["id"] for r in pool), key=lambda i: -best[self.position[i]])

    def rerank(self, question, ids):
        """(id, score) pairs, best first."""
        if not ids:
            return []
        if (question, ids) != self.last_reranked[0]:        # the notice often needs the list just scored
            scores = self.reranker.scores(question, [self.search_text(self.record(i)) for i in ids])
            self.last_reranked = (question, ids), [
                (ids[i], float(scores[i])) for i in np.argsort(-scores, kind="stable")]
        return self.last_reranked[1]

    def record(self, record_id):
        return self.records[self.position[record_id]]

    def by_both(self, question, pool):
        return fuse([self.by_words(question, pool)[:FUSE_TOP], self.by_meaning(question, pool)[:FUSE_TOP]])

    def rank(self, question, pool, method):
        if method == "bm25":
            return self.by_words(question, pool)
        if method == "vector":
            return self.by_meaning(question, pool)
        if method == "hybrid":
            return self.by_both(question, pool)
        if method == IDEA:
            both = self.by_words(question, pool)[:EACH_TOP] + self.by_meaning(question, pool)[:EACH_TOP]
            return [i for i, _ in self.rerank(question, list(dict.fromkeys(both)))]
        return [i for i, _ in self.rerank(question, self.by_both(question, pool)[:RERANK_TOP])]

    # The "Coming up" notice

    def replacements(self, old, entity, as_of):
        """The issued rule that takes over from this one: same paragraph, starting the day this one ends."""
        return [{**r, "kind": "replaced"} for r in self.later_rules(entity, as_of)
                if old["end_date"] == r["start_date"] and old["entity"] == r["entity"]
                and old["paragraph"] == r["paragraph"]]

    def rank_later(self, question, entity, as_of, top=5):
        """The later rules closest to the question."""
        later = [r["id"] for r in self.later_rules(entity, as_of) if r["id"] not in self.headings]
        return [self.record(i) for i, _ in self.rerank(question, later)[:top]]

    def coming_up(self, question, entity, as_of):
        """Later rules worth mentioning. The reranker always decides, so the notice does not
        depend on the method or filters chosen for the results.

        replaced: a rule in today's top 3 ends on the day a new version of the same paragraph starts.
        new: a later paragraph scores higher than every rule in force today."""
        later = self.later_rules(entity, as_of)
        if not later:
            return []
        today = self.rerank(question, self.by_both(question, self.pool(entity, as_of))[:RERANK_TOP])
        notices = []
        for record_id, _ in today[:REPLACED_TOP]:
            notices += self.replacements(self.record(record_id), entity, as_of)
        best_today = today[0][1] if today else float("-inf")
        ranked = self.rerank(question, [r["id"] for r in later if r["id"] not in self.headings])
        notices += [{**self.record(i), "kind": "new"} for i, score in ranked if score > best_today][:NEW_TOP]
        return notices

    def search(self, question, entity, as_of=None, method=DEFAULT, top=5, notices=True, **switches):
        if entity not in ENTITIES:
            raise ValueError(f"Entity must be one of {ENTITIES}")
        if method not in (*METHODS, IDEA):
            raise ValueError(f"Method must be one of {(*METHODS, IDEA)}")
        as_of = as_of or date.today()
        ranked = self.rank(question, self.pool(entity, as_of, **switches), method)
        return Found([self.record(i) for i in ranked[:top]],
                     self.coming_up(question, entity, as_of) if notices else [],
                     self.missing_wording(entity, as_of))


def show(found, as_of, top):
    for n, r in enumerate(found.results[:top], start=1):
        state = status(r, as_of).replace("_", " ")
        ends = f", ends on {r['end_date']}" if r["end_date"] else ""
        print(f"{n}. Paragraph {r['paragraph']} ({r['doc_id']}, {state}{ends})")
        if r["lead_in"]:
            print(f"   Under: {r['lead_in']}")
        print(f"   {r['text']}\n   {r['url']}\n")
    if not found.results:
        print("Nothing matched.\n")


def show_notes(found):
    if found.missing:
        names = ", ".join(r["paragraph"] for r in found.missing)
        print(f"Note: these paragraphs changed after that day and their earlier wording is not saved: {names}\n")
    if found.coming_up:
        print("Coming up")
    for r in found.coming_up:
        what = "replaces today's paragraph" if r["kind"] == "replaced" else "is new"
        early = " A bank may adopt it earlier." if r["early_adoption"] else ""
        print(f"- Paragraph {r['paragraph']} {what} from {r['start_date']}.{early}\n  {r['text']}\n  {r['url']}")


def make_parser():
    parser = argparse.ArgumentParser(prog="python -m rag.search", description="Search RBI's KYC rules.")
    parser.add_argument("question")
    parser.add_argument("--entity", choices=ENTITIES, required=True)
    parser.add_argument("--as-of", type=date.fromisoformat, default=date.today(), help="YYYY-MM-DD, default today")
    parser.add_argument("--method", choices=METHODS, default=DEFAULT)
    parser.add_argument("--compare", action="store_true", help="show all four methods")
    parser.add_argument("--top", type=int, default=5)
    parser.add_argument("--no-entity-filter", action="store_true", help="search banks and NBFCs together")
    parser.add_argument("--no-date-filter", action="store_true", help="include old, future and draft rules")
    parser.add_argument("--include-amendments", action="store_true", help="include amendments and notices")
    return parser


def main(arguments=None):
    a = make_parser().parse_args(arguments)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")      # the rupee sign fails on some Windows consoles
    switches = {"entity_filter": not a.no_entity_filter, "date_filter": not a.no_date_filter,
                "amendments": a.include_amendments}
    searcher = Searcher(load_records())
    methods = METHODS if a.compare else (a.method,)
    if set(methods) != {"bm25"}:
        searcher.warm_up()
    for method in methods:
        start = time.perf_counter()
        found = searcher.search(a.question, a.entity, a.as_of, method, a.top, notices=False, **switches)
        print(f"== {method} ({(time.perf_counter() - start) * 1000:.0f} ms)\n")
        show(found, a.as_of, a.top)
    found.coming_up = searcher.coming_up(a.question, a.entity, a.as_of)
    show_notes(found)


if __name__ == "__main__":
    main()
