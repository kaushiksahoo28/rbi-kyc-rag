"""Plain Python checks on what the LLM returns."""
import re

SMALL = {w: n for n, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen".split())}
TENS = {w: n * 10 for n, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), start=2)}
SCALES = {"thousand": 10**3, "lakh": 10**5, "lakhs": 10**5, "lac": 10**5, "lacs": 10**5,
          "million": 10**6, "crore": 10**7, "crores": 10**7, "billion": 10**9}
# "one" is often an ordinary word ("one of the documents"), so it counts only before these.
AFTER_ONE = {"hundred", "day", "week", "month", "year", "hour", "percent", "per", "time", "rupee", "working",
             "calendar", "financial", *SCALES}
MIN_QUOTE_WORDS = 3     # for a whole quote, and for each piece of a shortened one
DOTS = r"\[?(?:\.{3,}|…)\]?"
GAP = " ... "


def numbers(text):
    """The numbers in a text, whether written as words or digits: "One Lakh" and "1,00,000" are both 100000."""
    found, total, current, last = set(), 0, 0, None
    tokens = re.findall(r"(?<![a-z\d])\d+(?:,\d+)*(?:\.\d+)?|[a-z]+", text.lower())

    def finish():
        nonlocal total, current, last
        if last:
            found.add(total + current)
        total, current, last = 0, 0, None

    for token, following in zip(tokens, tokens[1:] + [""]):
        if token[0].isdigit():
            finish()
            current, last = float(token.replace(",", "")), "digits"
        elif token in SMALL:
            joins = last in ("hundred", "scale") or (last == "tens" and 0 < SMALL[token] < 10)
            if not joins:
                finish()
                if token == "one" and following not in AFTER_ONE:
                    continue
            current, last = current + SMALL[token], "small"
        elif token in TENS:
            if last not in ("hundred", "scale"):
                finish()
            current, last = current + TENS[token], "tens"
        elif token == "hundred":
            current, last = (current or 1) * 100, "hundred"
        elif token in SCALES:
            total, current, last = total + (current or 1) * SCALES[token], 0, "scale"
        elif token != "and" or last not in ("hundred", "scale"):
            finish()
    finish()
    return found


def unsupported_numbers(answer, quotes, question):
    """Numbers in the answer that are in neither a quote nor the question.

    The pieces of a shortened quote are read one by one, so that joining them cannot make a new number.
    Known limit: if a quote holds two numbers and the answer uses the wrong one, this passes."""
    pieces = [piece for quote in quotes for piece in quote.split(GAP)]
    return numbers(answer) - numbers(question).union(*map(numbers, pieces))


def simplify(text):
    """The text with one style of space, quote mark and dash, and where each character came from."""
    characters, places = [], []
    for place, c in enumerate(text):
        if c.isspace():
            if characters and characters[-1] == " ":
                continue
            c = " "
        elif c in "‘’“”\"`":
            c = "'"
        elif c in "‐‑‒–—−":
            c = "-"
        characters.append(c)
        places.append(place)
    return "".join(characters), places


def find_piece(wanted, plain, start):
    """Where the words are in the text from this place on, as (start, end), or None. Words and numbers stay whole."""
    start = plain.find(wanted, start)
    while start >= 0:
        end = start + len(wanted)
        cut_before = re.search(r"\w$|\d[.,]$", plain[:start]) and wanted[0].isalnum()
        cut_after = re.match(r"\w", plain[end:]) and wanted[-1].isalnum()
        cut_number = re.match(r"[.,]\d", plain[end:]) and wanted[-1].isdigit()
        if not (cut_before or cut_after or cut_number):
            return start, end
        start = plain.find(wanted, start + 1)
    return None


def find_pieces(pieces, text):
    """Our own wording of the pieces, joined by GAP, if each one is in the text word for word and in this order."""
    plain, places = simplify(text)
    found, end = [], 0
    for piece in pieces:
        wanted = simplify(piece)[0].strip()
        place = len(wanted.split()) >= MIN_QUOTE_WORDS and find_piece(wanted, plain, end)
        if not place:
            return None
        start, end = place
        found.append(text[places[start]:places[end - 1] + 1])
    return GAP.join(found) or None


def find_quote(quote, text):
    """Our own wording of the quote if it is in the text word for word, otherwise None.

    A quote may be shortened with "..." if every piece passes. Known limit: the words left out could hold a condition."""
    return find_pieces([quote], text) or find_pieces([p for p in re.split(DOTS, quote) if p.strip()], text)
