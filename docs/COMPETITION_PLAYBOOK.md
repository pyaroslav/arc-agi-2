# Competition playbook

Lessons from ARC Prize 2026 (Dec 2026), for any Kaggle or benchmark project.
Evidence and links: `ARC/ARC-AGI-2/docs/POSTMORTEM_2026.md`. A copy of this file sits beside it.

**The lesson:** we spent three months tuning last year's method (24.17 private) while teams
that switched to a newly released open model scored 84-91. Some spent under $500.
Check whether the problem has changed before optimizing your answer to it.

## Start of a project

1. Write down the 3-5 assumptions the plan depends on, each with a date and the cheapest test that could prove it wrong.
2. Get a valid baseline submitted within days.
3. Measure noise early: submit the same thing 2-3 times.
4. Try the strongest open model that might fit, before any custom training. Give it tools and a way to check its own work.
5. Read related competitions' writeups, and our own sibling projects' notes.

## Every week (about 30 minutes)

- [ ] New forum threads, sorted by **date**: `kaggle competitions topics list <comp> -s new`
- [ ] New public notebooks, sorted by **date**, not score: `kaggle kernels list --competition <comp> --sort-by dateCreated`
- [ ] Leaderboard: did many teams jump at once? That usually means a shareable recipe, not private magic.
- [ ] New open-weight model releases.
- [ ] Sibling projects: what did they learn this week?
- [ ] Re-date each assumption from the start list. Anything older than 30 days gets re-tested.

## When something triggers

| If | Then |
|---|---|
| A major open model is released | Within a week, test it on ~20 tasks with tools and **no time limit**. Judge ability first, speed second |
| It is able but too slow | Treat speed as an engineering task: quantize, prune, speculative decoding, offload, batch. Do not drop it |
| Several teams jump 15+ points | Stop tuning. Spend two days finding out why |
| Three experiments in a row land inside the noise | Change the approach, not the settings |
| The diagnosis says "the answer is never generated" | Change the generator. Better selection cannot help |
| Anyone, including Claude, says "infeasible" or "unreachable" | Ask for dated evidence and the cheapest test that would disprove it, then run it |

## Spending submissions

- Rerun identical code only to measure noise: 3 runs, then stop.
- Use the other slots for different approaches.
- Compare configurations by their average, never by their best run.
- A public score is not a forecast of the private score. Ours fell by 7-9 points.

## Final picks

- Use each slot for a **different** approach.
- Weigh paired local results alongside public scores. Do not let a few public runs overrule them.
- Aim to finish a week early. Kaggle's queue failed many teams in the last days.

## Building an LLM solver

- Let the model write code, run it on the known examples, and fix it. Trust checked answers far more than unchecked ones.
- Keep the harness simple: persistent Python session, clear task statement, a check function, a submit function.
- Run two or so independent attempts, then vote or add a refiner. This beat using a critic. Give each attempt a long budget before adding more attempts.
- Test how inputs are shown (text, image, both). It moved scores a lot, and the best choice differed between teams.
- Force an answer before the budget runs out, and always keep a valid fallback file.
- Track points gained per million tokens, and move budget to the best phase.
- Read the failed runs in full before changing prompts.

## If there is a paper prize

- Contribute a method or a reusable tool, not only measurements.
- If it is a measurement paper, study the **current** best system.
- Re-check claims about competitors on the day you submit.

## Instructions to paste into a project's CLAUDE.md

```
- Before saying a goal is unreachable or what leaders are using, check the forum and new notebooks (sorted by date) that day, and cite what you found. Otherwise say "I don't know".
- Date every claim about the competition. Re-verify any older than 30 days before relying on it.
- When I ask how to improve, give at least one option that replaces the current approach, with its cheapest test.
- Read KAGGLE/COMPETITION_PLAYBOOK.md (already in KAGGLE/CLAUDE.md, which every project here inherits) at the start of a project and during each weekly review.
```
