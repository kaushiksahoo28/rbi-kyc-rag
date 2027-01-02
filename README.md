# RBI KYC rules: search that knows which rule applies

Built by [Kaushik Sahoo](https://github.com/kaushiksahoo28)

**[Try the live demo](https://rbi-kyc-rag.vercel.app)**. The first visit can be slow while it wakes up.

Ask a question about India's Know Your Customer (KYC) rules, for a commercial bank or a finance company (NBFC), on any date from
14 August 2025. The answer uses only the rules that applied to that type of company on that date. It comes with
word-for-word quotes and links to the Reserve Bank of India (RBI).

> **This is a portfolio demo, made for testing and learning. It is not legal or compliance advice.**
>
> - It is often wrong. In its latest test, 24 of 40 answers were fully right, as marked by AI. Always check the rule on
>   [RBI's website](https://www.rbi.org.in) before relying on it.
> - Do not enter customer names or account details. Questions go to an outside AI service, which is Groq by default.

**Status:** all 5 steps are done, and the demo is online.

![The demo page answering three questions: one about an old date, one about a future rule, and one that is not found](docs/demo.gif)

*3 real answers from the first test, recorded with the search used then, played from saved replies and chosen to show features: an old date, a future rule and
"not found". They are not a typical score: 14 of its 40 answers were wrong.*

## Main finding: without the filters, more than half the first results did not apply

RBI's website also holds repealed, future and draft rules, and it is not always clear which is which. In three tests of 40
questions each, this is how often the first search result did not apply to the question's company type and date:

| Filters | First test | Second test | Third test |
|---|---|---|---|
| **Both on (this project)** | **0 of 40** | **0 of 40** | **0 of 40** |
| Company type off | 7 of 40 | 10 of 40 | 9 of 40 |
| Date off | 16 of 40 | 24 of 40 | 21 of 40 |
| **Both off** | **20 of 40** | **26 of 40** | **26 of 40** |

**The 0 of 40 is by design**, because rules that do not apply are never searched. **The finding is the 72 of 120** without the
filters. The third test used a different search method from the first two.

## How good are the answers?

Three tests, each with 40 new questions, run once. After the second, the search was changed to fix its most common failure,
"not found" when a rule exists:

| | First test | Second test | Third test, new search |
|---|---|---|---|
| **Right** | **25 of 40** | **25 of 40** | **24 of 40** |
| Incomplete | 1 | 1 | 5 |
| Wrong | 14 | 14 | 11 |
| Right, when the rules have an answer | 14 of 29 | 15 of 30 | 14 of 30 |
| Right, when they have none ("not found") | 11 of 11 | 10 of 10 | 10 of 10 |

What the user saw in the wrong ones:

| | First test | Second test | Third test, new search |
|---|---|---|---|
| "Not found", although a rule answers it | 6 | 11 | 5 |
| No answer, because a check blocked it | 5 | 0 | 1 |
| A wrong answer | 3 | 3 | 5 |

**The new search did not raise the number of right answers.** It found the right rule more often (18 of 25, against 15 for the
old search on the same questions), but more answers were incomplete, and more wrong answers were shown. It is good at saying "not
found" when it should, but it gives a full, right answer to **only about half of the questions that do have one**.

The tests are not strictly comparable. The questions differ, and the third was marked by stricter rules, written down before it
ran. With 40 questions, the third test's true score could be anywhere from about 45% to 74%.

AI wrote the questions and the expected answers, and AI marked the results. **No person has checked them**, so some marks may
be wrong.

## How it works

1. **Filter:** keep only the rules for that company type that are in force on that date.
2. **Search:** find the 8 closest paragraphs, by words and by meaning, then reorder them with a small model on your own computer.
3. **Answer:** an LLM (`gpt-oss-120b` on Groq's free tier) answers from those paragraphs and quotes them.
4. **Check:** plain Python hides the answer if a quote is not in RBI's text, or if a number is in neither a quote nor
   the question.

Python, FastAPI, NumPy, ONNX Runtime and Docker, with automatic tests on every push.

## Run it

Copy `.env.example` to `.env` and add your own free [Groq key](https://console.groq.com/keys). Without a key, the page still
shows the closest paragraphs. Then, with Docker:

```
docker compose up
```

Or with Python 3.12 on Windows:

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m rag.models      # download the two models once, about 200 MB
.venv\Scripts\python -m rag.web
```

Open http://localhost:8000. The page works only on your own computer unless you put it online, and the key is never sent to it.

To put it online with [Vercel](https://vercel.com/docs/functions/runtimes/container) (its container feature is in beta), import the
repository there and add 3 settings: `LLM_API_KEY` with your key, `PORT` with `8000`, and `PAGE_HOSTS` with `*.vercel.app`.

## Future work

- Have a person check the questions, the expected answers and the marks.
- Improve how complete the answers are. This needs new instructions for the LLM, and new questions to test them.
- Measure the fix for shortened quotes, which has not been measured on its own.
- Check that a quote supports the answer, not only that it is real.
- Add the annexes that RBI publishes only as PDFs.

---

# Details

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

## How step 2 works

1. **Filter.** Keep only rules for the chosen entity that are in force on the chosen day.
2. **BM25** ranks by shared words (`rag/bm25.py`, written for this project, without a search library).
3. **Vector search** ranks by meaning, with a small local model and NumPy.
4. **Rank fusion** joins the two lists by position (`rag/fusion.py`, written for this project, without a search library).
5. **Reranker** reads the question with each of the top 20 paragraphs and reorders them.

The default uses all five, since round 3. Before that it used the filter and vector search only. The reranker also decides the
"Coming up" notice.

A rule that has been issued but starts later never mixes with the results. It
appears under "Coming up" if it replaces one of the top 3 results, or if the
reranker scores it above every rule in force.

```
.venv\Scripts\python -m rag.models      # download the two models once, about 200 MB
.venv\Scripts\python -m rag.search "What must a bank do about money mules?" --entity bank
```

Add `--method bm25`, `vector`, `hybrid` or `hybrid-rerank` (the default), or
`--compare` for all four. `--as-of 2027-07-01` changes the day. `--no-entity-filter`,
`--no-date-filter` and `--include-amendments` each switch off one filter.

| Model | Job | Licence |
|---|---|---|
| [bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) | Vectors | MIT |
| [ettin-reranker-17m-v1](https://huggingface.co/cross-encoder/ettin-reranker-17m-v1) | Reranking | Apache 2.0 |

### Trial results

`python -m tests.trial_questions` runs 15 questions. One can only be answered by
the "Coming up" notice, so 14 are ranked. Times are typical, on a 4-core i5-8265U laptop.

| Method | Right answer first | In the top 5 | Time |
|---|---|---|---|
| BM25 | 6 of 14 | 8 of 14 | 5 ms |
| Vector | 11 of 14 | 13 of 14 | 20 ms |
| Hybrid | 8 of 14 | 11 of 14 | 20 ms |
| Hybrid with reranker | 10 of 14 | 12 of 14 | 0.7 s, up to 2.4 s |

**Vector search beat hybrid search on these 14 scored questions, with or without
the reranker.** 14 questions are too few to pick a winner; step 4 used 60
different ones, and rounds 2 and 3 another 40 each.

## How step 3 works

1. The LLM gets the question and the top 8 paragraphs (5 before round 3), each with its parent text.
   It gets no paragraph numbers, links or dates, and is told to treat everything as data.
2. It says whether the paragraphs answer the question, and gives a short answer with quotes.
3. Plain Python checks the reply (`rag/checks.py`): every cited paragraph was sent, every
   quote appears in it word for word, and every number in the answer is in a quote or the question.
   A quote may be shortened with "..." if every piece has at least 3 words and all of them appear word for word,
   in order, in the same paragraph.
4. If a check fails, the answer is not shown. The user sees a warning and the closest paragraphs.
5. Paragraph numbers, links and dates come from this project's data, never from the LLM.

If no rule in force answers the question, a second, separate request looks at issued
rules that start later. They are shown as future rules, never as today's answer.

```
copy .env.example .env                 # then add your own key to .env
.venv\Scripts\python -m rag.llm        # checks the settings without showing the key
.venv\Scripts\python -m rag.answer "How often must risk categories be reviewed?" --entity bank
```

The default is `gpt-oss-120b` on Groq's free tier, so questions leave your computer:
do not include customer details. `LLM_PROVIDER=ollama` uses a local model instead.
Replies are saved in `cache/`, so repeating a question costs nothing.
Requests are paced to stay within Groq's free limits (10 requests and 8,000 tokens a minute,
100 requests and 200,000 tokens a day).

The step 3 results below used hybrid search with the reranker and 5 paragraphs, which was the default then.

### 14 fresh questions: 13 right, 1 incomplete, 0 wrong

The expected answers were written before the run, the prompts were already frozen, and each question
was run once with the second check off. The answers were marked with AI help. The
incomplete one said a bank must keep allowing transactions when a low-risk individual's KYC update is
overdue, but left out the deadline in paragraph 42(2): within one year of falling due or by 30 June 2026,
whichever is later. 14 questions are too few to give an accuracy figure. Step 4 used 60 new ones.

### Earlier trials: the same 11 questions

One run each with `gpt-oss-120b` (`tests/answer_trials.py`). The answers were marked with AI help.

| Version | Met the automatic conditions | Marked right | Partly right | Wrong or wrongly supported |
|---|---|---|---|---|
| First instructions | 8 of 11 (7 with the corrected conditions) | 7 | 2 | 2 |
| Clearer instructions (current) | 9 of 11 | 8 | 1 | 2 |

The new instructions were written after seeing the first results, and 11 questions are too few to
measure accuracy.

**Still wrong:**

- **Question 3**, must a bank update KYC every year for a low-risk customer? No: paragraph 42(1)
  says every 10 years. The first version said yes, using 42(2), which only gives extra time once an
  update is due. The current version mentions the 10 years, but still leads with the extra time and never says no.
- **Question 6** says a bank "may" continue a debit hold where RBI says it "shall".
- **Question 7** joins related rules together, because search misses the right one, paragraph 52.

All three passed the Python checks, which prove that a quote is real, not that it supports the answer.

**Second check (optional, off by default).** `--second-check` asks the LLM, in a separate request,
whether the paragraphs support its answer. Its first version caught 0 of 3 flawed answers. A stricter
version, kept here, also caught 0 of 3. Neither blocked a right answer.

**Corrected pass conditions.** Two were wrong and were changed after the first run:

| Question | Before | Now |
|---|---|---|
| 4 | Say three days and cite 27(2)(ix) | Also accepts 27(2)(viii), the closer rule. 27(2)(ix) alone must say it applies when the process cannot be finished in one go |
| 7 | "Not found", or any answer not citing 20(4) | "Not found", or an answer citing 52 and neither 19 nor 20(4) |

**Frozen instructions.** `tests/test_frozen.py` holds the SHA-256 of each set of instructions with its
reply format, and fails if one changes:

- Answer: `959e78d462cc1e896b979eb7502ab18677876a966e780e1b6836c6e316d9ccfb`
- Second check: `97e9001210c5453c2ee5db8c3b5b0474c4efd578df719a440fb3a508b6c61e3d`

## How step 4 works: the plan, fixed before any search was run

`data/questions.csv` holds the first 60 questions with the acceptable paragraphs listed. AI drafted
all 60 and checked them against RBI's text. **No person has checked them yet, so some expected answers may be
wrong**, and any score based on them carries that doubt. The `checked` column says who checked each question.

| Type | Total | For choosing settings | For the final score |
|---|---|---|---|
| Everyday wording | 25 | 8 | 17 |
| Wrong-entity traps | 9 | 3 | 6 |
| Old dates | 7 | 2 | 5 |
| Future rules | 5 | 2 | 3 |
| Drafts | 5 | 2 | 3 |
| No answer | 9 | 3 | 6 |
| **All** | **60** | **20** | **40** |

- **Split:** random within each type, made before any search was run: `random.Random(2026).sample`
  on the sorted question numbers, one type at a time in the order of the table.
- **Choosing a method:** the one with an acceptable paragraph in the top 5 for the most questions wins.
  If two are within one question, the faster one wins.
- **One new idea** (rerank the top 10 from each search) is used only if it finds at least two questions
  that the winner above misses, and loses none that the winner finds.
- **The final 40 are run once.** The 18 of 60 questions with no acceptable paragraph are left out of the
  search score; they test whether the tool correctly says "not found".

**60 questions give a less precise score than a bigger set would.** A score of 80% on 40 questions means the true
figure is roughly 65% to 90%. The search score rests on fewer still: 11 of the 20 and 25 of the 40. The
others have no acceptable paragraph, or test rules that start later. The reranker finds those whichever method
is chosen, so they are counted separately. On the 11, a gap of one or two questions can be luck.

### Choosing results: vector search won

| Method | Right paragraph first | In the top 5 | Typical time | Slowest |
|---|---|---|---|---|
| Word search (BM25) | 3 of 11 | 3 of 11 | 8 ms | 11 ms |
| **Vector** | **6 of 11** | **8 of 11** | **24 ms** | **31 ms** |
| Hybrid | 4 of 11 | 6 of 11 | 32 ms | 38 ms |
| Hybrid with reranker | 5 of 11 | 7 of 11 | 1,058 ms | 2,608 ms |
| New idea: rerank the top 10 from each | 4 of 11 | 8 of 11 | 840 ms | 2,606 ms |

- **Vector** found the most of the first four. Hybrid with the reranker was within one question, but slower.
- **The new idea** gained one question over vector and lost one, so it was not used.
- **This is weak evidence.** A lead of one question out of 11 can be luck.
- Rules that start later were found for 1 of 2 questions.

Vector became the default for search and answers, until round 3. The "Coming up" notice still uses the reranker.

### Filters off: what was wrong with the first result

| Filters | Wrong entity | Repealed or replaced | Not yet in force | Draft | Any of these |
|---|---|---|---|---|---|
| **Both on (this project)** | 0 | 0 | 0 | 0 | **0 of 40** |
| Entity filter off | 7 | 0 | 0 | 0 | 7 of 40 |
| Date filter off | 0 | 6 | 4 | 6 | 16 of 40 |
| **Both off** | 9 | 2 | 5 | 6 | **20 of 40** |

With both filters on it is zero by design, because rules that do not apply are never searched. The finding is how often
search goes wrong without them. One result can have two faults. For example, for "How long must a bank keep its records
about a debit hold?", the first result without filters came from a draft, not a rule.

### Final results: the 40 questions, run once

| Method | Right paragraph first | In the top 5 | Typical time | Slowest |
|---|---|---|---|---|
| Word search (BM25) | 5 of 25 | 17 of 25 | 11 ms | 22 ms |
| **Vector (used)** | **12 of 25** | **18 of 25** | **30 ms** | **56 ms** |
| Hybrid | 12 of 25 | 19 of 25 | 36 ms | 60 ms |
| Hybrid with reranker | 15 of 25 | 20 of 25 | 1,248 ms | 4,236 ms |

**Hybrid with the reranker did slightly better than vector here.** The 11 choosing questions were too few to
choose reliably. The choice was not changed afterwards, because that would mean fitting it to the final questions.
Rules that start later were found for 4 of 4 questions.

The answers, with `gpt-oss-120b`, took 1.5 seconds typically and 5.0 at most, and cost nothing on the free tier.
At [Groq's paid price](https://console.groq.com/docs/model/openai/gpt-oss-120b) on 30 December 2026 ($0.33 per million tokens
in, $0.71 out), all 40 would have cost $0.024, or about $0.0006 a question. The search method hardly changes this: every method
runs on your own computer for free and sends 5 paragraphs to the LLM. The real difference is time.
Every answer is in `data/results.csv`, with a mark, a reason and who marked it ("by AI").

- **6 said "not found" when a rule existed** (2, 6, 21, 25, 26, 30). Search missed the paragraph each time.
- **5 were blocked by the checks** (11, 31, 33, 44, 53). Search had found the right paragraph each time. In four, the LLM
  shortened a quote with "...", so it was not word for word. In the fifth, it gave ₹50,000 without quoting it.
  **Shortened quotes are now accepted, but that fix came after this test.** The 40 were not run again, the score
  above is unchanged, and the effect of the fix has not been measured.
- **3 showed a wrong answer:**
  - 13: used today's general rule on keeping records, not the debit hold rule that starts in July 2027.
  - 39: said a second phone number is allowed for OTPs, using a rule for customers with no number of their own.
  - 46: said yes to video KYC for someone who cannot blink, which is correct, but relied on a rule that does not show it.
- **1 was incomplete** (24): the right limit, without saying it covers only the 30 days while an address is being checked.

### Round 2: 40 more questions, run once

The first test left two open questions: would sending the LLM more than 5 paragraphs help, and did the fix for shortened quotes
work? Round 2 has 40 new questions, which brings the total to 100. AI wrote them from RBI's text and wrote down the
[rules for choosing](data/round2/plan.md) before any search was run on them. Round 1's results were not touched.

**Choosing**, on 35 questions: the 20 from round 1 and the 15 trial questions from step 2. 25 of them can be scored.

| Method | Top 5 | Top 8 | Top 10 | Typical time |
|---|---|---|---|---|
| Word search (BM25) | 11 of 25 | 13 of 25 | 14 of 25 | 9 ms |
| **Vector** | **21 of 25** | 22 of 25 | 22 of 25 | **24 ms** |
| Hybrid | 17 of 25 | 20 of 25 | 20 of 25 | 30 ms |
| Hybrid with reranker | 19 of 25 | 21 of 25 | 21 of 25 | 1,032 ms |

A change had to find at least 2 more than vector with 5 paragraphs. None did, so nothing changed.

**The final 40:**

| Method | Right paragraph first | In the top 5 | Typical time | Slowest |
|---|---|---|---|---|
| Word search (BM25) | 6 of 25 | 12 of 25 | 11 ms | 16 ms |
| **Vector (used)** | **10 of 25** | **15 of 25** | **29 ms** | **92 ms** |
| Hybrid | 10 of 25 | 16 of 25 | 34 ms | 55 ms |
| Hybrid with reranker | 16 of 25 | 20 of 25 | 1,185 ms | 4,065 ms |

**The method the rules picked did worse than the reranker, twice.** Over both final tests, the reranker found the right paragraph for 40 of 50
questions and vector for 33. The choosing questions favoured vector both times, probably because there were too few and
some were used while building the search. The method was not changed afterwards, because these results could no longer
give it a fair test.

Every answer, mark and reason is in `data/round2/results.csv`:

- **11 said "not found" when a rule existed** (61, 65, 66, 67, 71, 73, 75, 77, 87, 88, 90). Search missed the paragraph each time.
- **3 showed a wrong answer:**
  - 74: gave only the extra time for an overdue KYC update, and never said 10 years. The same mistake was seen in step 3.
  - 89: asked how long a complaint may take, it said when the debit hold ends.
  - 93: used today's general rule on keeping records, not the debit hold rule that starts in July 2027, as in question 13.
- **1 was incomplete** (86): the right duty, with a detail added that is not in the rule.
- **2 of the questions are open to argument** (71, 75), because the rule does not fully settle them. Both were marked wrong, and
  the marks were not changed.
- **None was blocked by a check**, but no quote was shortened either, so the fix has still not been measured.

The answers took 1.6 seconds typically and 4.6 at most. At the same paid price, all 40 would have cost $0.025.

### Round 3: a new search, and 40 more questions

Search missed the rule for most of the wrong answers, so round 3 chose again, this time on all 115 questions used before. The
[rules](data/round3/plan.md), the questions and, for the first time, the meaning of each mark were written down before any search
on the new questions. For 22 of the 40, the paragraphs were drawn at random, so that the questions would not favour the new search.

**Choosing**, on the 75 questions that can be scored:

| Method | Top 5 | Top 8 | Top 10 | Typical time |
|---|---|---|---|---|
| Word search (BM25) | 40 of 75 | 43 of 75 | 47 of 75 | 8 ms |
| Vector (used before) | 54 of 75 | 58 of 75 | 58 of 75 | 24 ms |
| Hybrid | 52 of 75 | 59 of 75 | 59 of 75 | 31 ms |
| **Hybrid with reranker** | 59 of 75 | **64 of 75** | 64 of 75 | **1,075 ms** |

The same rules as round 2 picked hybrid search with the reranker, sending 8 paragraphs. It is about 1 second slower.

**The final 40:**

| Method | Right paragraph first | In the top 5 | In the top 8 | Typical time | Slowest |
|---|---|---|---|---|---|
| Word search (BM25) | 8 of 25 | 16 of 25 | 16 of 25 | 9 ms | 15 ms |
| Vector | 10 of 25 | 15 of 25 | 16 of 25 | 26 ms | 34 ms |
| Hybrid | 9 of 25 | 16 of 25 | 18 of 25 | 32 ms | 46 ms |
| **Hybrid with reranker (used)** | **14 of 25** | **18 of 25** | **18 of 25** | **876 ms** | **3,220 ms** |

The gain was smaller than on the old questions: 3 more than vector with 5 paragraphs, and sending 8 found nothing more than 5.

Every answer, mark and reason is in `data/round3/results.csv`:

- **5 said "not found" when a rule existed** (103, 105, 110, 112, 129). The LLM was never shown the right paragraph.
- **1 was blocked by a check** (121), because it gave a number without quoting it.
- **5 showed a wrong answer:**
  - 107: used the rules for a KYC update, not the one for video KYC.
  - 124: said correctly that not every member of staff can run a video KYC call, but missed that they must be specially trained.
  - 128: gave a rule about photographs for small accounts, when asked which papers a village panchayat needs.
  - 131 and 133: used today's rules, not the ones that start in July 2027, as in questions 13 and 93.
- **5 were incomplete** (102, 104, 106, 113, 123): correct as far as they went, but each left out part of the expected answer.
  Rounds 1 and 2 let some details like these pass.

The answers took 2.2 seconds typically and 4.5 at most. At the same paid price, all 40 would have cost $0.029.

### How it runs

```
.venv\Scripts\python -m rag.evaluate            # print the tables from saved results
.venv\Scripts\python -m rag.evaluate choose     # search the choosing questions and apply the rules
.venv\Scripts\python -m rag.evaluate final      # run the final 40, once
```

- These show round 1. Add `--round 2` or `--round 3` for a later round, which keeps its files in its own folder.
- `choose` and `final` refuse to search anything until every question is marked as checked, by me or by AI.
- `final` refuses a second run. If the free daily limit had stopped it, the same command would have carried on later.
- If acceptable paragraphs change after a run, the search scores are shown both ways.
- Each search is timed three times, with the methods taking turns. Waiting for the free limits is not counted.
- On each push, GitHub runs the tests, then checks that search has not got worse on the choosing questions of all three rounds
  (`.github/workflows/tests.yml`).

## How step 5 works

- `rag/web.py` serves one page, `rag/page.html`. It answers one question at a time, to stay within Groq's free limits.
- The question, answer and quotes are shown as plain text, never as HTML. A test checks this in a real browser.
- The key stays on the server. Tests check that it is not in the page, any reply or any error, and GitHub checks that it is
  not in the Docker image.
- The 4 example buttons use early trial questions, not the test questions. They show what the page can do, not how accurate
  it is. All 4 were run once with the new search and the real LLM on 2 January 2027, and AI marked all 4 right.
- The [live demo](https://rbi-kyc-rag.vercel.app) runs on Vercel's free plan. All visitors share Groq's 100 free requests a day. After
  that, it still shows the closest paragraphs.

## Known gaps

- Annexes published only as PDFs are not included, nor are the annexes of the 2016 direction.
- The collection starts at 14 August 2025. Between 28 November 2025 and 1 October
  2026, the earlier wording of bank paragraphs 5(1)(v), 11 and 65(10) and NBFC
  paragraph 63(9) is missing, so those paragraphs show as not yet in force for
  days before their current wording began.
- The start date for the 2016 direction is the date of the saved wording (14 August 2025), not 2016.
- In the 2016 direction, some sub-paragraph references may have an extra or missing
  level because its numbering is irregular. Main paragraph numbers are checked.
- A real quote does not prove the answer is right. The LLM may misread it. If a quote holds
  two numbers, such as "every eight years for medium risk and every 10 years for low risk",
  the number check cannot tell that the answer used the wrong one.
- The words left out of a shortened quote could hold a condition, such as "unless". The page therefore lets you open the
  whole paragraph under each quote.
- "Not found" can mean that search missed the right paragraph. This happened for 22 of the 120 test questions.
- Text in a question or paragraph could still influence the LLM. It cannot create a false
  quote, link or paragraph number, because Python checks or supplies those.
- A bank may adopt the July 2027 rules early. The data records this, but cannot know which banks have.

## Source and credit

All rule text is from the [Reserve Bank of India](https://www.rbi.org.in), which
allows accurate reproduction with acknowledgement
([terms](https://www.rbi.org.in/Scripts/Disclaimer.aspx)). The pages in
`data/raw/` are unmodified. This project is not affiliated with or endorsed by RBI.
