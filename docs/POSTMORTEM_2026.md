# ARC Prize 2026 (ARC-AGI-2): post-mortem

Written 2026-12-10, after the private scores and results were published. Parts of the
submitted paper are contradicted here (section 4). `docs/PAPER.md` has its own correction in
its December 2026 postscript. Reusable rules are in [`COMPETITION_PLAYBOOK.md`](COMPETITION_PLAYBOOK.md).

Labels: **[S]** stated by the linked source, **[M]** measured in our own data, **[I]** our inference.

## 1. Outcome

- Code track: 33.06 public, **24.17 private** (submission 57502566). Public rank 204 of ~3,540. Private rank not retrieved. [M]
- Paper track: no award among [708 submissions](https://arcprize.org/blog/arc-prize-2026-results-analysis). [S]
- Winner: [91.25 private](https://arcprize.org/blog/arc-prize-2026-results-analysis). [S]

**In one sentence:** in August the problem changed from "fine-tune a small grid model" to
"fit a strong open reasoning model on 4xL4 and let it write and test code", and we kept
optimizing the old problem until the deadline.

## 2. What won

| Team | Private | Public | Approach | Task training? | Reported resources |
|---|---|---|---|---|---|
| [Yi-Chia Chen](https://github.com/ycchen-tw/ARC-Forge-2026) | 91.25 | 87.22 | Flash-Next in the Codex CLI: 2 independent solvers, then a refiner | Distillation to repair compression; one final also used RL | B200 machines for development |
| [Tufa Labs](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/discussion/757513) | 90.00 | 88.06 | Flash-Next in a Python REPL, up to 10 passes, vote | First untrained Flash-Next run scored 71.1 vs 58.3 for their best RL-trained 27B | B200s for sweeps |
| [amn, "I have an overfitting problem"](https://github.com/itsuitsuki/arc-prize-2026-arc-agi-2/blob/main/WRITEUP.md) | 87.22 | 77.22 | Flash-Next agent with Python and submit tools | None of their own; used a public fine-tune | Solo; about $150 GPU rental + $300 Claude + free university GPUs |
| [nvbanana](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/discussion/756771) | 83.47 | 83.89 | Qwen3.8-27B trained on ~6M synthetic puzzles + test-time training, blended with Flash-Next | Full fine-tune | Not stated in full; data came from a Gemini + GPT-OSS-120B pipeline |

Entrants closer to our resources:

| Entrant | Result | What they did |
|---|---|---|
| [Domdolus Tolus](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/discussion/755564) | 83.47 public | Stuck below 35, then switched to Flash-Next. About $350 in total. No prior kernel-optimization experience; Claude Code wrote most of it |
| [Enes Kulak](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/discussion/757055) | 73.89 public, 24th | Solo, first Kaggle competition, **20 days**. Main model untrained (only its drafting head was tuned). Did have two H100 nodes |
| [Laureano Arcanio](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/discussion/755872) | 61.25 public | Solo, no training |
| [yu_kuo14](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/discussion/765114) | **30.00 private, #144, silver** | **Same public notebook family we ran**, cut to about half cost, plus ~4.7 h of Qwen3.8-27B writing programs checked on the training pairs |

The common recipe among the agent teams:

1. **Strong general model.** Chen's same-protocol comparison on public tasks: Qwen3.5-35B 12.9, Qwen3.8-27B ~59, Flash-Next 88.6; their best fine-tuned 35B reached 42.8. [S]
2. **Code plus verification.** The model writes `transform(grid)`, runs it on the training pairs, and fixes it. For yu_kuo14, verified programs were right 73% of the time and unverified forced answers 4%. [S]
3. **Simple harness.** Tufa found most harness details barely mattered. Summarizing at the context limit and returning two grids per pass did help. The top two disagree on grid input: Tufa's agent did best with images, while Chen's image-only variant scored 51.9 against 85.3 with readable grid values. [S]
4. **Inference engineering.** Prune 512 experts to 224-448, quantize to 2-4 bits, use speculative decoding, keep cache and embedding tables in host RAM, and run many agents at once (32-128 among the teams above) for roughly 450-1,100 tokens/s. [S]
5. **Independent attempts, then a vote or refiner.** In Chen's test a second independent solver added 6.1 points and a refiner 2.9; a verifier in place of the second solver lost 6.0. Longer budgets also helped (about 77 at 100k tokens, 85-86 at 1M, not an isolated test). Tufa saw no gain from allowing 10 passes instead of 2. [S]

Training was a second route, not the only one. nvbanana reached
[77 public with Qwen3-4B](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/discussion/755217),
the same base model as ours, through far better data. They also say leading for months made
them slow to consider other models.

## 3. The signals we missed

| Date (2026) | Public signal | What we were doing |
|---|---|---|
| Aug 3 | - | Our **ARC-AGI-3 project** recorded that "offline LLM infeasible" was wrong |
| Aug 5-15 | Qwen3.8-27B appeared ([repo](https://huggingface.co/Qwen/Qwen3.8-27B) created Aug 5); the ARC-AGI-3 leaderboard jumped Aug 14-15 | Depth tuning on the 4B model |
| Aug 16 | - | Our **ARC-AGI-3 project** logged "the Qwen 3.8 wave" and switched to it |
| Aug 26 | Flash-Next weights released ([model](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)); [4-bit version](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound) within days | Daily reruns of one notebook |
| Sep 2-26 | - | Three weeks on continued training of the 4B (result: -4.6 pp) |
| Sep 16 | - | A Flash-Next bundle was on disk in our ARC-AGI-3 lab |
| Sep 23 | ["LLM-agent is all you need"](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/discussion/742796) | Last forum review had been in August |
| Oct 9-10 | [Public 27B agent notebook](https://www.kaggle.com/code/madarshbb/arc-qwen-3-8-27b-agent); [benchmark thread](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/discussion/748082) | Timing probe, paper edits |
| Oct 13 | - | User asked how to jump the score; Claude said nothing available would |
| Oct 18 | ["Sudden flood of 55+ scores"](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/discussion/750546) | Daily reruns |
| Oct 27 | Same thread: top teams are on Flash-Next | User asked again; Claude again said the leaders used private trained models |

On Oct 13 there were 20 days left, the same length as Kulak's whole run.

## 4. What the private scores did to our paper

| Configuration | n | Public mean | Private mean |
|---|---|---|---|
| Main engine (all fallback-cell runs; `PAPER.md` splits these by kernel version) | 73 | 29.52 | 22.27 (sd 1.28) |
| Triple-pass pooling | 3 | 29.86 | 25.79 |
| Two-epoch test-time training | 4 | 28.16 | 25.11 |
| Own port, shallow | 2 | 24.59 | 19.72 |
| Own port, deep pool | 1 | 19.17 | 20.14 |

- **Not supported: "local gains invert on the hidden set."** The two changes that gained locally were about 3 points better on private. Small n, but the gaps are more than twice the rerun sd. The deep-pool drop did not repeat either (n=1).
- **Not supported: the small-model family is uniquely leaderboard-robust.** Our main engine lost 7.3 points from public to private.
- **False: "everything above ~40 is unpublished model training at industrial scale."** It was contradicted by public threads before we submitted.
- **Held up: the score is coverage-bound.** The right answer was usually never generated. That called for a different generator. We had the correct diagnosis and did not act on it.
- **Reruns bought nothing.** Public and private scores of identical code correlated at only 0.21.

## 5. What we did wrong, by estimated cost [I]

1. **We never re-checked the key assumption.** "The leaders have private models" was reasonable for some teams in early August and wrong by September. It was repeated as fact until November.
2. **Claude's advice was wrong and overconfident.** It called the gap unreachable twice without checking the forum or asking what the leaders ran. Kulak reports that Claude told them to rule out Flash-Next; they tested it anyway. amn regrets believing Claude's advice not to invest in untried options.
3. **Our projects did not share findings.** ARC-AGI-3 had the model family running locally. ARC-AGI-2 treated that lab only as competition for the GPU.
4. **We dismissed a whole category from weak evidence.** Our August note wrote off open models because two 35B models scored 0/64 in someone else's public test. Newer models appeared within weeks and we did not retest.
5. **We tuned effects smaller than we could measure.** Nine levers, no resolved gain. That pattern was itself the signal to change approach.
6. **We spent the scarcest resource on repeats.** 66 submissions after Aug 24 ran the same engine. Each was a chance to test something different.
7. **We searched public notebooks the wrong way.** The Oct 27 search sorted by score and returned old forks. Sorting by date would have shown the agent notebooks.
8. **Final picks had no diversity.** Both came from one configuration, chosen on public score. Giving one slot to the best-scoring triple-pass run would have scored 26.53.

## 6. Why the paper did not place

The judges' reasons and rubric scores are not published, so this is inference.

- The [rubric](https://arcprize.org/competitions/2026/paper) weighs accuracy, universality, progress, theory, completeness and novelty equally. A study of mostly null results on last year's method is weak on accuracy, progress and novelty.
- The top three papers each introduced a method: searchable programmatic memory, a looped 76M-parameter model trained from scratch (35.69 public), and programmatic world models.
- Measurement papers can be recognized. [The Idea Gap](https://github.com/maestrosatyam/arc-prize-2026/blob/v1.0/papers/the-idea-gap.pdf) received an honorable mention. It studied the strongest current open agent, used placebo controls, and released a reusable test. Ours measured a method the field had already moved past.

## 7. Caveats

- This is hindsight. Early Flash-Next and agent attempts on Kaggle scored only 8.6-15 because they were too slow, so one quick leaderboard test could have misled us. The informative test was the model's ability **without** the time limit, followed by a speed estimate.
- Winners' local scores use public tasks the models may have seen. Leaderboard scores are the safer comparison.
- A top-10 finish was not assured for us. The yu_kuo14 result shows a nearer gain was available from the notebook we already had.
