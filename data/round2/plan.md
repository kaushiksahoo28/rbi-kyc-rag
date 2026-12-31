# Round 2: rules fixed before any search was run

Written on 30 December 2026, after the 40 new questions (q061 to q100) and before any search on them.

**Why:** in round 1, the right paragraph was often missing from the 5 paragraphs the LLM saw.

**What may change:** the search method, and how many paragraphs the LLM sees (5, 8 or 10). Nothing else changes.
The prompts stay frozen, and round 1's questions, results and score stay as they are.

**What it is chosen on:** the 35 choosing questions. These are the 20 from round 1 and 15 older trial questions.
25 of them have an answer in force, so those 25 are scored.

**How it is chosen:**

1. Count how many of the 25 have a right paragraph in the top 5, 8 and 10, for each of the four methods.
2. Number of paragraphs: the smallest one whose best method finds within one of the best at 10.
3. Method: at that number, the same rule as round 1. Methods within one of the most count as equal, and the fastest wins.
4. If the winner does not find at least 2 more than round 1's setup (vector search, 5 paragraphs), nothing changes.
5. The largest prompt must fit Groq's free limit of 8,000 tokens a minute, with its reply. If not, use the next smaller number.

**Then:** the 40 new questions are run once with the winner and marked. Nothing changes after the results are seen.
