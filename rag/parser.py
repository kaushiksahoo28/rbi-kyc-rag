"""Turn one saved RBI web page into numbered paragraphs.

The page is read from top to bottom. Each line either starts with a label, such
as "68." or "(ii)", or is plain text that belongs to the label above it. The
parser remembers where it is, for example 5 > (1) > (ii), and joins those labels
into one reference: 5(1)(ii).
"""
import re
from dataclasses import dataclass, field

from bs4 import BeautifulSoup, NavigableString, Tag

LABEL = re.compile(r"\s*(?:\(\s*(\w{1,6})\s*\)\s*|(\w{1,6})([.)])\s+)")
SIGNATURE = re.compile(r"\([^)]+\)\s*(Chief )?General Manager")
ANNEX = re.compile(r"[“\"]?(Annex [IVX]+)\b")
EXPLANATION_OF = re.compile(r"\[?\s*Explanation.{0,6}For the purpose of this (paragraph|clause)\b", re.I)
ROMAN = {"i": 1, "v": 5, "x": 10, "l": 50}


@dataclass
class Paragraph:
    label: str
    chapter: str = ""
    section: str = ""
    lead_in: str = ""
    text: str = ""
    footnotes: list = field(default_factory=list)


@dataclass
class Document:
    paragraphs: list
    front: str      # everything before the first numbered paragraph
    headings: list
    after: str      # signature, footnotes and anything past the stopping point
    source: str     # the whole text of the content area, for checking nothing was lost


@dataclass(frozen=True)
class Label:
    kind: str       # "1", "a", "A" or "i"
    number: int
    suffix: str     # "a" in (viia), "A" in (1A)
    text: str

    def follows(self, other):
        if self.kind != other.kind:
            return False
        if self.number == other.number:
            before = other.suffix or chr(ord("A" if self.kind == "1" else "a") - 1)
            return self.suffix == chr(ord(before) + 1)
        return self.number == other.number + 1 and not self.suffix

    def skips_ahead_of(self, other):
        """True for (xii) after (x): RBI sometimes leaves a number out."""
        return self.kind == other.kind != "a" and not self.suffix and other.number < self.number <= other.number + 3


def roman_to_int(s):
    values = [ROMAN[c] for c in s]
    return sum(-v if v < max(values[i:]) else v for i, v in enumerate(values))


def int_to_roman(n):
    out = ""
    for value, letters in ((50, "l"), (40, "xl"), (10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i")):
        while n >= value:
            out, n = out + letters, n - value
    return out


def possible_labels(s):
    """All ways to read a label. "(i)" can be the letter i or the roman numeral 1."""
    out = []
    if m := re.fullmatch(r"(\d{1,3})([A-Z]?)", s):
        out.append(Label("1", int(m[1]), m[2], s))
    if m := re.fullmatch(r"([a-z])([a-h]?)", s):
        out.append(Label("a", ord(m[1]) - 96, m[2], s))
    if re.fullmatch(r"[A-H]", s):
        out.append(Label("A", ord(s) - 64, "", s))
    if m := re.fullmatch(r"([ivxl]+)([a-h]?)", s):
        number = roman_to_int(m[1])
        if int_to_roman(number) == m[1]:
            out.append(Label("i", number, m[2], s))
    return out


def clean(s):
    return re.sub(r"\s+", " ", s).strip()


def take_text(el):
    """Text of an element, with footnote marks removed, plus the notes they point to."""
    notes, parts = [], []
    for node in el.descendants if isinstance(el, Tag) else [el]:
        if type(node) is not NavigableString:
            continue
        sup = node.find_parent("sup")
        if sup is not None and sup.get_text(strip=True).isdigit():
            if clean(sup.get("title", "")) and sup.get("title") not in notes:
                notes.append(sup["title"])
            continue
        parts.append(str(node))
    return clean("".join(parts)), [clean(n) for n in notes]


class Reader:
    def __init__(self, stop_at):
        self.stop_at = stop_at
        self.paragraphs, self.by_label, self.headings = [], {}, []
        self.front, self.after = [], []
        self.path = []          # where we are now, e.g. [5, (1), (ii)]
        self.annex = ""
        self.chapter = self.section = ""
        self.stopped = False

    # --- walking the page -------------------------------------------------
    def walk(self, node, given=None):
        """Visit blocks in order. `given` is a list label to use for the first block."""
        for child in node.children:
            if isinstance(child, NavigableString):
                if type(child) is NavigableString and child.strip():
                    self.block(child, given)
                    given = None
            elif child.name == "table":
                self.table(child)
            elif child.name == "ol":
                self.numbered_list(child)
            elif child.name == "ul":
                for item in child.find_all("li"):
                    self.add_text("• " + take_text(item)[0], take_text(item)[1])
            elif child.name == "p" or not child.find(["p", "ol", "ul", "table", "li"]):
                if take_text(child)[0]:
                    self.block(child, given)
                    given = None
            else:
                given = self.walk(child, given)
        return given

    def numbered_list(self, ol):
        """The browser, not RBI's text, shows these labels, so count them here."""
        base, kind = list(self.path), ol.get("type", "1").lower()
        number = int(ol.get("start", 1))
        for item in ol.find_all("li"):
            if item.find_parent("ol") is not ol:
                continue
            number = int(item.get("value", number))
            shown = {"1": str, "a": lambda n: chr(96 + n), "i": int_to_roman}[kind](number)
            self.path = list(base)
            self.walk(item, Label(kind, number, "", shown))
            number += 1
        self.path = base

    def table(self, table):
        for row in table.find_all("tr"):
            cells = [take_text(c)[0] for c in row.find_all(["td", "th"], recursive=False)]
            if any(cells):
                self.add_text(" | ".join(cells))

    # --- deciding what one block is ---------------------------------------
    def block(self, el, given):
        text, notes = take_text(el)
        is_heading = isinstance(el, Tag) and "head" in (el.get("class") or [])
        if is_heading and self.stop_at and text.startswith(self.stop_at):
            self.stopped = True
        if self.path and SIGNATURE.match(text):
            self.stopped = True
        if self.stopped:
            self.after.append(text)
            return
        if given is not None and self.path:
            self.open(self.path + [given], text, notes)
            return
        if is_heading and (m := ANNEX.match(text)) and self.path:
            self.annex, self.path = m[1] + " ", []
            self.heading(text, chapter=True)
            return
        if m := LABEL.match(text):
            path = self.find_place(m[1] or m[2], m[3] == ".", is_heading)
            if path:
                self.open_all(path, text[m.end():], notes)
                return
        if is_heading:
            self.heading(text, chapter=text.lower().startswith("chapter"))
        else:
            self.add_text(text, notes)

    def open_all(self, path, text, notes):
        """Open a paragraph. "4. (a) Text" holds two labels, so open both."""
        m = LABEL.match(text)
        first = [o for o in possible_labels(m[1]) if o.number == 1 and not o.suffix] if m and m[1] else []
        if first:
            self.open(path, "", [])
            self.open_all(path + [first[-1]], text[m.end():], notes)
        else:
            self.open(path, text, notes)

    def find_place(self, raw, top_style, is_heading):
        options = [o for o in possible_labels(raw) if not (is_heading and o.kind == "A")]
        last = self.path[0] if self.path else None
        if top_style and options and options[0].kind == "1":
            top = options[0]
            if last is None or (top.follows(last) or last.number < top.number <= last.number + 4):
                return [top]
        if not self.path:
            return None
        for depth in range(len(self.path) - 1, 0, -1):          # carry on a list we are in
            for option in options:
                if option.follows(self.path[depth]):
                    return self.path[:depth] + [option]
        for depth in range(len(self.path) - 1, 0, -1):
            for option in options:
                if option.skips_ahead_of(self.path[depth]):
                    return self.path[:depth] + [option]
        for option in reversed(options):                        # start a deeper list
            if option.number == 1 and not option.suffix:
                return self.path + [option]
        return None

    # --- storing ----------------------------------------------------------
    def name(self, path):
        return self.annex + path[0].text + "".join(f"({p.text})" for p in path[1:])

    def open(self, path, text, notes):
        self.path = path
        parents = [self.by_label[self.name(path[:n])] for n in range(1, len(path)) if self.name(path[:n]) in self.by_label]
        p = Paragraph(self.name(path), self.chapter, self.section, " > ".join(q.text.split("\n")[0] for q in parents), text, notes)
        self.paragraphs.append(p)
        self.by_label[p.label] = p

    def heading(self, text, chapter):
        if re.match(r"chapter I\b", text, re.I) and self.paragraphs:
            # The introduction had its own numbers. The rules start counting again here.
            self.front += [f"{p.label}. {p.text}" for p in self.paragraphs]
            self.paragraphs, self.by_label, self.path = [], {}, []
        self.headings.append(text)
        if chapter:
            self.chapter, self.section = text, ""
        else:
            self.section = text

    def add_text(self, text, notes=()):
        if self.stopped:
            self.after.append(text)
        elif not self.path:
            self.front.append(text)
        else:
            path = self.path
            if m := EXPLANATION_OF.match(text):
                if m[1].lower() == "paragraph":
                    path = path[:1]
                else:
                    romans = [n for n, p in enumerate(path) if p.kind == "i"]
                    path = path[:romans[0] + 1] if romans else path
            elif re.match(r"\[\s*Explanation", text):
                path = path[:2]     # RBI puts "[" before an Explanation added after a sub-paragraph
            p = self.by_label[self.name(path)]
            p.text = f"{p.text}\n{text}".strip()
            p.footnotes += notes


def content_area(soup):
    """The table cell that holds most of the page's paragraph text."""
    sizes = {}
    for p in soup.find_all("p"):
        cell = p.find_parent("td")
        if cell is not None:
            size = sizes.setdefault(id(cell), [0, cell])
            size[0] += len(p.get_text())
    return max(sizes.values(), key=lambda s: s[0])[1]


def parse_html(html, stop_at=None):
    area = content_area(BeautifulSoup(html, "lxml", from_encoding="utf-8"))
    reader = Reader(stop_at)
    reader.walk(area)
    found, front = reader.paragraphs, reader.front
    # Some short circulars leave paragraph 1 unnumbered and start counting at 2.
    if found and found[0].label == "2" and front:
        found.insert(0, Paragraph("1", text=front.pop()))
    return Document(found, "\n".join(front), reader.headings, "\n".join(reader.after), take_text(area)[0])
