# =============================================================================
# FILE:     src/evaluator.py
# OWNER:    Zubair Khan (2025915)
# PROJECT:  Guess-Selection Heuristics for Wordle -- AI-211, GIK Institute, Fall 2026
# -----------------------------------------------------------------------------
# PURPOSE:
#   Benchmark every strategy on every answer (or a --limit subset) and report:
#     * average number of guesses (solved games, and with failures penalised)
#     * win rate within 6 guesses
#     * guess-count distribution and worst case
#     * average time per guess
#   Also: failure analysis hooks (hardest words, near-identical word families
#   such as _IGHT / _OUND), CSV/JSON export and a Markdown summary table.
#
# PROTOCOL:
#   A game keeps going after guess 6 (up to `hard_cap`, default 15) so we can
#   still measure the worst case; it only counts as a WIN if solved in <= 6.
#   Random baselines are run over several seeds (--seeds) and pooled.
#   Each game gets its own seeded RNG: random.Random(f"{seed}:{target}"),
#   so any single game can be replayed exactly.
#
# LIBRARIES USED:
#   * time.perf_counter      -> high-resolution timing of each decision
#   * random                 -> per-game seeded RNG (string seeds are deterministic)
#   * collections.Counter    -> guess-count histograms
#   * collections.defaultdict-> grouping words into wildcard families
#   * statistics             -> mean / median
#   * dataclasses, csv, json, pathlib -> result records and export
# =============================================================================

from __future__ import annotations

import csv
import json
import random
import statistics
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .csp_solver import KnowledgeBase, SolverContext
from .heuristics import Strategy
from .wordle_env import MAX_GUESSES, WordleGame, pattern_to_str

# --- SECTION: Result records --------------------------------------------------


@dataclass
class GameResult:
    strategy: str
    seed: int
    target: str
    guesses: list[str]
    num_guesses: int          # guesses used (hard_cap if never solved)
    solved: bool              # solved at all (within hard_cap)
    won: bool                 # solved within 6
    decision_time: float      # total seconds spent choosing guesses
    domain_sizes: list[int]   # candidate-set size before each guess


@dataclass
class StrategySummary:
    strategy: str
    games: int
    win_rate: float
    avg_guesses_won: float
    avg_guesses_penalised: float    # failures counted as 7
    median_guesses: float
    worst_case: int
    unsolved: int
    avg_time_per_guess_ms: float
    distribution: dict[str, int] = field(default_factory=dict)


# --- SECTION: Playing one game ----------------------------------------------

def play_game(strategy: Strategy, ctx: SolverContext, target: str, seed: int = 0,
              hard_cap: int = 15, verbose: bool = False) -> GameResult:
    """Agent loop: choose -> observe feedback -> prune KB, until solved or cap."""
    rng = random.Random(f"{seed}:{target}")
    game = WordleGame(target, max_guesses=hard_cap)
    kb = KnowledgeBase(ctx)
    t_total, sizes = 0.0, []

    while not game.is_over:
        sizes.append(kb.size)
        t0 = time.perf_counter()
        guess = strategy.choose(kb, rng)
        t_total += time.perf_counter() - t0
        code = game.guess(guess)
        kb.update(guess, code)
        if verbose:
            print(f"  {game.num_guesses}. {guess.upper()}  {pattern_to_str(code)}"
                  f"   candidates left: {kb.size}")

    return GameResult(strategy=strategy.name, seed=seed, target=target,
                      guesses=[g for g, _ in game.history],
                      num_guesses=game.num_guesses, solved=game.is_won,
                      won=game.is_won and game.num_guesses <= MAX_GUESSES,
                      decision_time=t_total, domain_sizes=sizes)


# --- SECTION: Running a strategy over many targets ---------------------------

def evaluate_strategy(strategy: Strategy, ctx: SolverContext, targets,
                      seeds=(0,), hard_cap: int = 15,
                      progress: bool = True) -> list[GameResult]:
    seeds = seeds if not strategy.deterministic else seeds[:1]
    results, total = [], len(targets) * len(seeds)
    t_start = time.perf_counter()
    for s in seeds:
        for i, target in enumerate(targets, 1):
            results.append(play_game(strategy, ctx, target, seed=s, hard_cap=hard_cap))
            done = len(results)
            if progress and (done % 100 == 0 or done == total):
                print(f"\r  {strategy.name:<28} {done}/{total} games "
                      f"({time.perf_counter() - t_start:.1f}s)", end="", flush=True)
    if progress:
        print()
    return results


# --- SECTION: Summary statistics ---------------------------------------------

def summarise(results: list[GameResult]) -> StrategySummary:
    n = len(results)
    won = [r.num_guesses for r in results if r.won]
    penalised = [r.num_guesses if r.won else MAX_GUESSES + 1 for r in results]
    all_counts = [r.num_guesses for r in results]
    total_guesses = sum(all_counts)
    dist = Counter(str(r.num_guesses) if r.won else
                   ("X" if not r.solved else f"{r.num_guesses}*") for r in results)
    # keep a fixed, readable order: 1..6 then late solves (7*, 8*, ...) then X
    ordered = {k: dist[k] for k in sorted(dist, key=_dist_key)}
    return StrategySummary(
        strategy=results[0].strategy, games=n,
        win_rate=len(won) / n,
        avg_guesses_won=statistics.mean(won) if won else float("nan"),
        avg_guesses_penalised=statistics.mean(penalised),
        median_guesses=statistics.median(all_counts),
        worst_case=max(all_counts),
        unsolved=sum(not r.solved for r in results),
        avg_time_per_guess_ms=1000 * sum(r.decision_time for r in results) / total_guesses,
        distribution=ordered,
    )


def _dist_key(k: str):
    if k == "X":
        return (2, 0)
    if k.endswith("*"):
        return (1, int(k[:-1]))
    return (0, int(k))


def summary_table(summaries: list[StrategySummary]) -> str:
    """Markdown table, ready to paste into README / report."""
    head = ("| Strategy | Games | Win rate (<=6) | Avg guesses (won) | "
            "Avg guesses (fail=7) | Worst | Unsolved | ms / guess |\n"
            "|---|---|---|---|---|---|---|---|\n")
    def fmt(x: float) -> str:          # baseline 1 may never win -> mean is NaN
        return "n/a" if x != x else f"{x:.3f}"
    rows = "".join(
        f"| {s.strategy} | {s.games} | {100 * s.win_rate:.2f}% | {fmt(s.avg_guesses_won)} | "
        f"{s.avg_guesses_penalised:.3f} | {s.worst_case} | {s.unsolved} | "
        f"{s.avg_time_per_guess_ms:.3f} |\n" for s in summaries)
    return head + rows


# --- SECTION: Failure analysis hooks ------------------------------------------

def word_families(words, min_size: int = 4) -> dict[str, list[str]]:
    """Group words sharing 4 of 5 letters in place, e.g. '_ight' -> light, might...
    These clusters are where every heuristic struggles: each guess can rule out
    only one or two members, so the agent is forced into a near-linear scan."""
    groups: dict[str, set[str]] = defaultdict(set)
    for w in words:
        for i in range(5):
            groups[w[:i] + "_" + w[i + 1:]].add(w)
    big = {k: sorted(v) for k, v in groups.items() if len(v) >= min_size}
    return dict(sorted(big.items(), key=lambda kv: -len(kv[1])))


def family_report(results: list[GameResult], families: dict[str, list[str]],
                  top: int = 10) -> list[dict]:
    """Average guesses of one strategy on each of the largest word families."""
    by_target: dict[str, list[int]] = defaultdict(list)
    for r in results:
        by_target[r.target].append(r.num_guesses if r.won else MAX_GUESSES + 1)
    rows = []
    for pattern, members in list(families.items())[:top]:
        scores = [statistics.mean(by_target[w]) for w in members if w in by_target]
        if scores:
            rows.append({"family": pattern.upper(), "size": len(members),
                         "avg_guesses": round(statistics.mean(scores), 3),
                         "losses": sum(s > MAX_GUESSES for s in scores)})
    return rows


def hardest_words(results: list[GameResult], top: int = 15) -> list[tuple[str, float]]:
    by_target: dict[str, list[int]] = defaultdict(list)
    for r in results:
        by_target[r.target].append(r.num_guesses)
    avg = {w: statistics.mean(v) for w, v in by_target.items()}
    return sorted(avg.items(), key=lambda kv: (-kv[1], kv[0]))[:top]


# --- SECTION: Export ----------------------------------------------------------

def save_results(results: list[GameResult], summaries: list[StrategySummary],
                 out_dir: str | Path) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "games.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["strategy", "seed", "target", "num_guesses", "won",
                         "solved", "decision_time_s", "guesses", "domain_sizes"])
        for r in results:
            writer.writerow([r.strategy, r.seed, r.target, r.num_guesses, r.won,
                             r.solved, f"{r.decision_time:.6f}", " ".join(r.guesses),
                             " ".join(map(str, r.domain_sizes))])
    (out / "summary.json").write_text(
        json.dumps([asdict(s) for s in summaries], indent=2), encoding="utf-8")
    (out / "summary.md").write_text(summary_table(summaries), encoding="utf-8")
