# =============================================================================
# FILE:     src/plots.py
# OWNER:    Zubair Khan (2025915)
# PROJECT:  Guess-Selection Heuristics for Wordle -- AI-211, GIK Institute, Fall 2026
# -----------------------------------------------------------------------------
# PURPOSE:
#   Matplotlib figures for the report (saved as PNG into the results folder):
#     1. guess_distribution.png   grouped histogram of guesses per strategy
#     2. strategy_comparison.png  avg guesses + win rate side by side
#     3. runtime_vs_performance.png  ms/guess (log x) vs avg guesses
#     4. domain_shrinkage.png      median candidate-set size after each guess
#
# LIBRARIES USED:
#   * matplotlib (Agg backend) -> renders to files, works on servers / no display
#   * numpy                    -> bar offsets and medians
#   * collections.defaultdict  -> collect domain sizes by guess number
#   * pathlib                  -> output folder
# =============================================================================

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")                    # no GUI needed
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402

from .evaluator import GameResult, StrategySummary, _dist_key   # noqa: E402

# --- SECTION: Shared style ---------------------------------------------------

COLORS = ["#9aa0a6", "#c9b458", "#6aaa64", "#3a78c2", "#8e4ec6", "#d1495b"]


def _short(name: str) -> str:
    return (name.replace("baseline1_", "B1 ").replace("baseline2_", "B2 ")
                .replace("heuristicA_", "A ").replace("heuristicB_", "B ")
                .replace("_", " "))


# --- SECTION: 1. Guess-count distribution ------------------------------------

def plot_guess_distribution(summaries: list[StrategySummary], out: Path) -> Path:
    keys = sorted({k for s in summaries for k in s.distribution}, key=_dist_key)
    x = np.arange(len(keys))
    width = 0.8 / max(len(summaries), 1)
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, s in enumerate(summaries):
        share = [100 * s.distribution.get(k, 0) / s.games for k in keys]
        ax.bar(x + i * width - 0.4 + width / 2, share, width,
               label=_short(s.strategy), color=COLORS[i % len(COLORS)])
    ax.set_xticks(x, keys)
    ax.set_xlabel("Guesses needed  (7* = solved after 6, X = not solved)")
    ax.set_ylabel("% of games")
    ax.set_title("Guess-count distribution per strategy")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    path = out / "guess_distribution.png"
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# --- SECTION: 2. Strategy comparison ----------------------------------------

def plot_strategy_comparison(summaries: list[StrategySummary], out: Path) -> Path:
    names = [_short(s.strategy) for s in summaries]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.5))
    a1.barh(names, [s.avg_guesses_penalised for s in summaries], color="#3a78c2")
    a1.set_xlabel("Average guesses (failures counted as 7)")
    a1.invert_yaxis()
    a2.barh(names, [100 * s.win_rate for s in summaries], color="#6aaa64")
    a2.set_xlabel("Win rate within 6 guesses (%)")
    a2.set_xlim(0, 100)
    a2.invert_yaxis()
    a2.set_yticklabels([])
    for ax in (a1, a2):
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Strategy comparison")
    path = out / "strategy_comparison.png"
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# --- SECTION: 3. Runtime vs performance -------------------------------------

def plot_runtime_vs_performance(summaries: list[StrategySummary], out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7, 5))
    for i, s in enumerate(summaries):
        ax.scatter(max(s.avg_time_per_guess_ms, 1e-3), s.avg_guesses_penalised,
                   s=80, color=COLORS[i % len(COLORS)])
        ax.annotate(_short(s.strategy),
                    (max(s.avg_time_per_guess_ms, 1e-3), s.avg_guesses_penalised),
                    textcoords="offset points", xytext=(6, 4), fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("Average decision time per guess (ms, log scale)")
    ax.set_ylabel("Average guesses (failures = 7)")
    ax.set_title("Cost of computation vs. quality of play")
    ax.spines[["top", "right"]].set_visible(False)
    path = out / "runtime_vs_performance.png"
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# --- SECTION: 4. Domain shrinkage (CSP pruning in action) --------------------

def plot_domain_shrinkage(results: list[GameResult], out: Path) -> Path:
    by_strategy: dict[str, dict[int, list[int]]] = defaultdict(lambda: defaultdict(list))
    for r in results:
        for step, size in enumerate(r.domain_sizes, 1):
            by_strategy[r.strategy][step].append(size)
    fig, ax = plt.subplots(figsize=(7, 5))
    for i, (name, steps) in enumerate(by_strategy.items()):
        xs = sorted(k for k in steps if k <= 6)
        ax.plot(xs, [np.median(steps[k]) for k in xs], marker="o",
                label=_short(name), color=COLORS[i % len(COLORS)])
    ax.set_yscale("log")
    ax.set_xlabel("Guess number")
    ax.set_ylabel("Median candidates remaining before guess (log)")
    ax.set_title("CSP domain pruning per guess")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    path = out / "domain_shrinkage.png"
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def make_all_plots(results, summaries, out_dir) -> list[Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    return [plot_guess_distribution(summaries, out),
            plot_strategy_comparison(summaries, out),
            plot_runtime_vs_performance(summaries, out),
            plot_domain_shrinkage(results, out)]
