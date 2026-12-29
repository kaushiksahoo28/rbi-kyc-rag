# RBI KYC rules: search that knows which rule applies

Built by [Kaushik Sahoo](https://github.com/kaushiksahoo28)

A question-answering project on the Reserve Bank of India's Know Your Customer
(KYC) rules for commercial banks and non-banking financial companies (NBFCs).

> **This is a portfolio demo. It is not legal or compliance advice.** Always
> check the rule on [RBI's website](https://www.rbi.org.in) before relying on it.

**Status:** step 1 of 5 is done (collect, parse and tag the documents). Search,
answers, evaluation and the demo are not built yet.

## Why it is needed

A search tool can find a real RBI paragraph and still give the wrong answer.
Both of these are on RBI's website as of 29 December 2026:

1. **A repealed rule that looks current.** The
   [2016 KYC Direction](https://www.rbi.org.in/Scripts/BS_ViewMasDirections.aspx?id=11566)
   was repealed on 28 November 2025, but its page carries no repeal notice. The
   repeal is stated in [a separate circular](https://www.rbi.org.in/Scripts/NotificationUser.aspx?Id=13171&Mode=0).
2. **A future rule that looks current.** The
   [bank KYC page](https://www.rbi.org.in/Scripts/BS_ViewMasDirections.aspx?id=13141)
   shows a new procedure for money mule accounts, with a footnote saying it was
   inserted with effect from 27 November 2026. The
   [amendment itself](https://www.rbi.org.in/Scripts/NotificationUser.aspx?Id=13763&Mode=0)
   says it takes effect on 1 July 2027, or earlier if a bank chooses.

## How step 1 works

| File | What it holds |
|---|---|
| `data/raw/` | 15 RBI pages, saved through a browser on 29 December 2026 and never edited |
| `data/documents.csv` | One row per page: title, link, who it applies to, dates, proof of status, date saved, SHA-256 hash |
| `data/paragraph_dates.csv` | Paragraphs whose dates differ from the rest of their document, with the source |
| `data/paragraphs.jsonl` | The result: one numbered paragraph per line |

A rule's status is never stored. `rag/status.py` works it out from the start and
end dates for any "as of" day, which is today by default.

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m rag.build
.venv\Scripts\python -m pytest
```

## Known gaps

- Annexes published only as PDFs are not included, nor are the annexes of the 2016 direction.
- The collection starts at 14 August 2025. Between 28 November 2025 and 1 October
  2026, the earlier wording of bank paragraphs 5(1)(v), 11 and 65(10) and NBFC
  paragraph 63(9) is missing, so those paragraphs show as not yet in force for
  days before their current wording began.
- The start date for the 2016 direction is the date of the saved wording (14 August 2025), not 2016.
- In the 2016 direction, some sub-paragraph references may have an extra or missing
  level because its numbering is irregular. Main paragraph numbers are checked.
- A bank may adopt the July 2027 rules early. The data records this, but cannot know which banks have.

## Source and credit

All rule text is from the [Reserve Bank of India](https://www.rbi.org.in), which
allows accurate reproduction with acknowledgement
([terms](https://www.rbi.org.in/Scripts/Disclaimer.aspx)). The pages in
`data/raw/` are unmodified. This project is not affiliated with or endorsed by RBI.
