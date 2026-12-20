# <!--

PURPOSE: Skeleton for the final report. Fill every [bracket] from the files
in results/ (summary.md, failure_analysis.md, the four PNG charts).
=============================================================================
-->

# Guess-Selection Heuristics for Wordle: Final Report

**AI-211 Artificial Intelligence and Machine Learning, Fall 2026, GIK Institute**
Rayyan Ahmad Butt (2025727) · Nehan Zafar (2025590) · Zubair Khan (2025915)
Instructor: Dr. Asad Mahmood

## 1. Problem formulation

- Variable X = hidden word; domain D(X) = answer list ([N] words, source: [cite]).
- Percept after guess g: pattern p = feedback(g, X) ∈ {0..242}.
- Constraint added: feedback(g, X) = p. Knowledge base = set of all constraints so far.
- Candidates = models of the KB = words consistent with every observation (domain pruning).

## 2. Strategies

| Name        | Rule                                              | Uses feedback? | Complexity per guess   |
| ----------- | ------------------------------------------------- | -------------- | ---------------------- | --- | ---- |
| Baseline 1  | random legal word                                 | no             | O(1)                   |
| Baseline 2  | random candidate                                  | yes            | O(1)                   |
| Heuristic A | max distinct-letter frequency over candidates     | yes            | O(n)                   |
| Heuristic B | max entropy H(g) over all legal guesses           | yes            | O(                     | G   | · n) |
| Lookahead   | depth-[d] expectimin over top-[k] entropy guesses | yes            | ≈ O(k² · n · patterns) |

Explain the duplicate-letter choice for Heuristic A (distinct letters, document frequency) and why.

## 3. Experimental setup

- Targets: [all N answers / limit]; random baselines over [S] seeds.
- Hard cap [15] guesses; win = solved in ≤ 6.
- Machine: [CPU, RAM, Python version]. Opening guess of Heuristic B is cached (computed once).

## 4. Results

Paste `results/summary.md` here.

![Guess distribution](../results/guess_distribution.png)
![Comparison](../results/strategy_comparison.png)
![Runtime vs performance](../results/runtime_vs_performance.png)
![Domain shrinkage](../results/domain_shrinkage.png)

## 5. Discussion: where heuristics fail

- **Near-identical families** (`python main.py families`): e.g. [_IGHT: ...]. When k words differ in one
  position, each guess that uses only candidate words removes about one of them, so the agent may need up to k guesses.
  Entropy can escape by playing a non-candidate "probe" word that tests several differing letters at once
  (show one example game from `games.csv`).
- **Heuristic A** ignores _where_ letters are and how the candidates split, so it over-values common letters
  that do not separate the candidates. [Give its losses from failure_analysis.md].
- **Cost of entropy:** opening move scores |G| × |answers| ≈ [N] patterns; later moves are cheap because n is small.
  Report [ms/guess] and the one-off pattern-matrix build time.
- **Lookahead:** gain of [x] guesses on average / worst case [a → b] for [y]× runtime. Does it pay off?

## 6. Conclusion and future work

[3–5 sentences.] Possible extensions: hard mode (guesses must be candidates), minimising worst case
instead of expected guesses, larger k / depth with pruning.

## 7. Reproducibility

`git clone ...`, `pip install -r requirements.txt`, word-list steps from `data/README.md`,
`python main.py eval --seeds 5 --out results`. Commit hash of the reported run: [hash].
