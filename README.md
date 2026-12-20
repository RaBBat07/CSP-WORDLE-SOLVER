# <!--

# PURPOSE: Setup, word lists, CLI usage, project layout, results structure.

-->

# Guess-Selection Heuristics for Wordle

AI-211 Artificial Intelligence and Machine Learning, Fall 2026, GIK Institute. Track: Artificial Intelligence.
Team: Rayyan Ahmad Butt (2025727), Nehan Zafar (2025590), Zubair Khan (2025915). Instructor: Dr. Asad Mahmood.

We treat Wordle as a **constraint satisfaction problem**. The hidden word is one variable whose domain is the
answer list, and every feedback pattern is a constraint that prunes the domain. We then compare how
different **guess-selection** rules perform: two random baselines, a letter-frequency heuristic, an
entropy (expected information) heuristic, and a depth-limited lookahead.

## 1. Setup

```bash
git clone <repo-url> && cd wordle-heuristics
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m unittest discover -s tests -v                # 32 tests, < 1 s
```

Python 3.10 or newer is required.

## 2. Word lists

Without any files, everything runs on a built-in 157-word sample. To use real lists, follow
[`data/README.md`](data/README.md), which covers sources, licences and the `prepare-words` command, then put
`answers.txt` (and optionally `allowed.txt`) in `data/`. The first run builds a feedback matrix
(|guesses| × |answers|, uint8) and caches it in `cache/`. For about 16k × 2.3k words this takes roughly 2 s and ~36 MB.

## 3. Command-line usage

```bash
# watch strategies solve one word
python main.py play night --sample --strategies letter_freq entropy lookahead

# quick benchmark: 100 evenly spaced targets, <= 2 seeds
python main.py eval --fast

# full benchmark: every answer, random baselines over 5 seeds
python main.py eval --seeds 5 --out results

# compare lookahead settings (runtime vs accuracy)
python main.py eval --strategies lookahead --k 5  --depth 1 --out results/la_k5_d1
python main.py eval --strategies lookahead --k 20 --depth 2 --out results/la_k20_d2

# entropy restricted to candidate words ("hard-mode-like")
python main.py eval --strategies entropy --pool candidates --out results/entropy_cand

# helper for a real game (type the feedback you see)
python main.py assist

# largest near-identical word families (_IGHT, _OUND, ...)
python main.py families --top 15
```

| Flag                                 | Meaning                                                                              |
| ------------------------------------ | ------------------------------------------------------------------------------------ |
| `--answers / --guesses`              | custom word-list files                                                               |
| `--sample`                           | force the built-in sample                                                            |
| `--strategies`                       | any of `random_full random_candidate letter_freq entropy lookahead`                  |
| `--limit N`, `--fast`                | evaluate N targets (fast = 100 targets, ≤ 2 seeds)                                   |
| `--seeds S`                          | seeds for the random baselines (deterministic strategies run once)                   |
| `--k`, `--depth`, `--max-candidates` | lookahead branching, depth, and the domain size above which it falls back to entropy |
| `--pool all/candidates`              | guess pool for entropy / lookahead                                                   |
| `--hard-cap`                         | stop an unsolved game after this many guesses (default 15)                           |

## 4. Project layout

```
src/word_lists.py     word-list loading, cleaning, built-in sample          (Rayyan)
src/wordle_env.py     exact feedback, pattern codes, game, pattern matrix   (Rayyan)
src/csp_solver.py     SolverContext + KnowledgeBase (domain pruning)        (Nehan)
src/heuristics.py     Baseline 1/2, Heuristic A, Heuristic B (entropy)      (Nehan)
src/lookahead.py      depth-limited lookahead over top-k entropy guesses    (Zubair)
src/evaluator.py      games, metrics, failure analysis, CSV/JSON export     (Zubair)
src/plots.py          Matplotlib charts                                     (Zubair)
main.py               command-line interface                               (Zubair)
tests/                unit tests (simulator, pruning, strategies)
docs/report_template.md  report skeleton
```

## 5. Outputs of `eval`

| File                          | Content                                                                                 |
| ----------------------------- | --------------------------------------------------------------------------------------- |
| `summary.md` / `summary.json` | one row per strategy: win rate, average guesses, worst case, ms per guess, distribution |
| `games.csv`                   | every game: target, guesses, domain size before each guess, time                        |
| `failure_analysis.md`         | hardest targets, and average guesses on the largest word families                       |
| `guess_distribution.png`      | histogram of guesses per strategy                                                       |
| `strategy_comparison.png`     | average guesses and win rate                                                            |
| `runtime_vs_performance.png`  | decision time vs quality                                                                |
| `domain_shrinkage.png`        | median candidates left after each guess                                                 |

**Metrics.** A game is a _win_ if it is solved in ≤ 6 guesses. The game continues up to `--hard-cap`
so that the worst case can still be measured. "Avg guesses (fail=7)" counts every loss as 7.
"ms / guess" is the average time spent choosing a guess. The entropy opening move is cached, so it
is computed only once per run.

## 6. Results

Run `python main.py eval --seeds 5 --out results`, then paste `results/summary.md` here.

| Strategy                   | Games | Win rate (≤6) | Avg guesses (won) | Avg guesses (fail=7) | Worst | Unsolved | ms / guess |
| -------------------------- | ----- | ------------- | ----------------- | -------------------- | ----- | -------- | ---------- |
| baseline1_random_full      |       |               |                   |                      |       |          |            |
| baseline2_random_candidate |       |               |                   |                      |       |          |            |
| heuristicA_letter_freq     |       |               |                   |                      |       |          |            |
| heuristicB_entropy         |       |               |                   |                      |       |          |            |
| lookahead_d2_k10           |       |               |                   |                      |       |          |            |

## 7. Design notes

- **Duplicate letters:** feedback marks greens first, then gives yellows left to right while unused copies
  remain. The NumPy matrix uses an equivalent rank/availability rule and is tested against the plain
  Python version on every pair of sample words.
- **Heuristic A:** a letter's frequency is the number of candidates that _contain_ it. A guess scores each
  distinct letter once, so EERIE is not rewarded for repeating E. Ties are broken by positional frequency,
  then alphabetically.
- **Heuristic B:** maximises H(g) = −Σ P(p|g) log₂ P(p|g) over all legal guesses. When entropies tie, it
  prefers a word that could still be the answer.
- **Lookahead:** minimises the expected number of remaining guesses, searching `depth` levels over the top-k
  entropy guesses (found with `heapq.nlargest`) and memoising states with `lru_cache`. Leaf values come from
  h(n) = 1.5 + log₂(n/2)/4.66.
- **Reproducibility:** each game uses its own seed (`random.Random(f"{seed}:{target}")`), so any single game
  can be replayed exactly.

## 8. Word-list credits

See `data/README.md`. dwyl/english-words is released under The Unlicense. If you use the original Wordle
lists, cite them as described there.
