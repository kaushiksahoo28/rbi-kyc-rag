# Round 3: rules fixed before any search on the new questions

Written on 2 January 2027, with the 40 new questions (q101 to q140) and before any search on them.

**Why:** over the first two final tests, search missed the rule for most of the failed answers, and hybrid search with the
reranker found more of them than vector search (40 of 50 against 33 of 50). Those 80 questions are now used up as a test,
because their failures have been studied.

**What may change:** the search method, and how many paragraphs the LLM sees (5, 8 or 10). Nothing else changes. The prompts
stay frozen, and the questions, results and scores of rounds 1 and 2 stay as they are.

**What it is chosen on:** all 115 questions used so far. 75 of them have an answer in force, so those 75 are scored.

**How it is chosen:** the same five rules as round 2 (`data/round2/plan.md`), compared with vector search and 5 paragraphs.

## The 40 new questions

- The same mix as round 2: 17 everyday, 6 trap, 5 old, 3 future, 3 draft and 6 with no answer.
- For the 17 everyday and 5 old questions, paragraphs no earlier question had used were drawn at random (seed 2027) and taken in
  the order drawn. Skipped: plain definitions, headings, list items that mean nothing alone, internal set-up duties, and matters
  an earlier question had asked about.
- The trap, future and draft questions come from the few rules that differ between banks and NBFCs, or start later.
- AI wrote the questions and the expected answers. No person has checked them.

## What each mark means

Rounds 1 and 2 had no written definitions. These are for round 3.

- **Right:** it agrees with the expected answer and includes what the condition column asks for. Its quotes support it. If
  there is no answer in the rules, it says "not found".
- **Incomplete:** everything it says about the question is correct and its quotes support it, but it leaves out something in the
  condition column or part of the expected answer, or adds a detail that is not in the rule.
- **Wrong:** anything else. This includes "not found" when a rule answers the question, an answer blocked by a check, a rule
  for another company type, date or situation, and a correct yes or no that rests on a rule that does not settle it.
- If two marks seem possible, the lower one is given.

**Then:** the 40 are run once with the winner and marked by AI. The result is published, even if it is poor, and nothing
changes after it is seen.
