"""Build data/paragraphs.jsonl from the saved pages. Run: python -m rag.build"""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from bs4 import BeautifulSoup

from rag.parser import parse_html

DATA = Path(__file__).resolve().parent.parent / "data"
STOP_AT = {"all_directions_2016": "Annex I"}    # its annexes are other bodies' orders and forms


def read_csv(name):
    with open(DATA / name, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_documents():
    return read_csv("documents.csv")


def load_paragraph_dates():
    return read_csv("paragraph_dates.csv")


def squash(s):
    return "".join(s.split())


def check_files(docs, raw=DATA / "raw"):
    """Stop if a file is missing, extra, changed, or not the document we think it is."""
    if (names := {f.stem for f in raw.iterdir()}) != (listed := {d["doc_id"] for d in docs}):
        raise ValueError(f"Files and table differ: {sorted(names ^ listed)}")
    for d in docs:
        content = (raw / f"{d['doc_id']}.html").read_bytes()
        if hashlib.sha256(content).hexdigest() != d["sha256"]:
            raise ValueError(f"{d['doc_id']}: hash does not match, so the file has changed")
        text = squash(BeautifulSoup(content, "lxml", from_encoding="utf-8").get_text())
        for wanted in (d["title"], d["rbi_ref"]):
            if squash(wanted) not in text:
                raise ValueError(f"{d['doc_id']}: page does not contain {wanted!r}")


def parse_document(doc, raw=DATA / "raw"):
    return parse_html((raw / f"{doc['doc_id']}.html").read_bytes(), STOP_AT.get(doc["doc_id"]))


def date_row(rows, doc_id, label):
    """The dates listed for this paragraph, or for one that contains it if the row says so."""
    for r in rows:
        inside = r["covers_items_inside"] == "yes" and label.startswith(r["paragraph"] + "(")
        if r["doc_id"] == doc_id and (label == r["paragraph"] or inside):
            return r
    return None


def build():
    docs, rows, records, used = load_documents(), load_paragraph_dates(), [], Counter()
    check_files(docs)
    for d in docs:
        for p in parse_document(d).paragraphs:
            if not p.text:
                continue        # a bare number such as "4." followed at once by "(a)"
            row = date_row(rows, d["doc_id"], p.label)
            if d["role"] == "search_changes_only" and row is None:
                continue        # same wording as in the earlier version
            dates = row or d
            record_id = f"{d['doc_id']}#{p.label}"
            used[record_id] += 1    # the 2016 page has two paragraphs that both read as 23(i)
            records.append({
                "id": record_id if used[record_id] == 1 else f"{record_id}~{used[record_id]}", "doc_id": d["doc_id"], "paragraph": p.label,
                "entity": d["entity"], "doc_type": d["doc_type"],
                "role": "evidence" if d["role"] == "evidence" else "search",
                "start_date": dates["start_date"] or None, "end_date": dates["end_date"] or None,
                "end_reason": dates["end_reason"] or None,
                "early_adoption": bool(row and row["early_adoption"] == "yes"),
                "date_source": row["source"] if row else d["status_source"],
                "chapter": p.chapter, "section": p.section, "lead_in": p.lead_in,
                "text": p.text, "footnotes": p.footnotes, "url": d["url"],
            })
    return records


if __name__ == "__main__":
    out = build()
    with open(DATA / "paragraphs.jsonl", "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in out)
    print(f"Wrote {len(out)} paragraphs to {DATA / 'paragraphs.jsonl'}")
