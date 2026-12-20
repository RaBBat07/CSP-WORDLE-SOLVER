# =============================================================================
# PURPOSE:
#   Command-line entry point. Sub-commands:
#     play           watch one strategy solve one target word
#     eval           benchmark strategies -> tables, CSV/JSON, PNG charts
#     assist         interactive helper for a real Wordle game
#     prepare-words  turn a big public dictionary into a 5-letter list
#     families       list the largest near-identical word families
#
# LIBRARIES USED:
#   * argparse -> sub-commands and flags (--limit, --fast, --seeds, --k, --depth)
#   * random   -> seeded RNG for the assist helper
#   * time     -> wall-clock time of a whole evaluation
#   * pathlib  -> output folders
# =============================================================================

from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

from src.csp_solver import KnowledgeBase, SolverContext
from src.evaluator import (evaluate_strategy, family_report, hardest_words,
                           play_game, save_results, summarise, summary_table,
                           word_families)
from src.heuristics import STRATEGY_NAMES, make_strategy
from src.word_lists import load_words, prepare_five_letter_file
from src.wordle_env import parse_pattern, pattern_to_code

# --- SECTION: Shared setup ----------------------------------------------------


def build_context(args) -> SolverContext:
    words = load_words(args.answers, args.guesses, use_sample=args.sample)
    print(f"[words] {words.source}: {len(words.answers)} answers, "
          f"{len(words.guesses)} legal guesses")
    return SolverContext.from_word_lists(words, cache_dir=args.cache, verbose=True)


def strategy_kwargs(args) -> dict:
    return {"k": args.k, "depth": args.depth, "pool": args.pool,
            "max_candidates": args.max_candidates}


# --- SECTION: play -----------------------------------------------------------

def cmd_play(args):
    ctx = build_context(args)
    target = args.target.lower()
    if target not in ctx.answer_index:
        raise SystemExit(f"{target!r} is not in the answer list.")
    for name in args.strategies:
        strat = make_strategy(name, ctx, **strategy_kwargs(args))
        print(f"\n{strat.name}  (target {target.upper()})")
        r = play_game(strat, ctx, target, seed=args.seed, verbose=True)
        status = "WON" if r.won else ("solved late" if r.solved else "FAILED")
        print(f"  -> {status} in {r.num_guesses} guesses")


# --- SECTION: eval -------------------------------------------------------------

def cmd_eval(args):
    if args.fast:
        args.limit = args.limit or 100
        args.seeds = min(args.seeds, 2)
    ctx = build_context(args)
    targets = list(ctx.answers)
    if args.limit:
        # deterministic, evenly spread subset (not just the first N alphabetically)
        step = max(1, len(targets) // args.limit)
        targets = targets[::step][:args.limit]
    seeds = tuple(range(args.seeds))
    print(f"[eval] {len(targets)} targets, seeds={seeds}\n")

    all_results, summaries = [], []
    t0 = time.perf_counter()
    for name in args.strategies:
        strat = make_strategy(name, ctx, **strategy_kwargs(args))
        res = evaluate_strategy(strat, ctx, targets, seeds=seeds, hard_cap=args.hard_cap)
        all_results += res
        summaries.append(summarise(res))
    print(f"\n[eval] finished in {time.perf_counter() - t0:.1f}s\n")
    print(summary_table(summaries))

    out = Path(args.out)
    save_results(all_results, summaries, out)
    if not args.no_plots:
        from src.plots import make_all_plots
        for p in make_all_plots(all_results, summaries, out):
            print(f"[plot] {p}")

    # --- failure analysis hooks for the report ---
    fams = word_families(ctx.answers)
    report_lines = ["# Failure analysis\n"]
    for s in summaries:
        res = [r for r in all_results if r.strategy == s.strategy]
        report_lines.append(f"\n## {s.strategy}\n\nHardest targets (avg guesses):\n")
        report_lines += [f"- {w.upper()}: {g:.2f}\n" for w, g in hardest_words(res, 10)]
        rows = family_report(res, fams, top=8)
        if rows:
            report_lines.append("\n| Family | Size | Avg guesses | Losses |\n|---|---|---|---|\n")
            report_lines += [f"| {r['family']} | {r['size']} | {r['avg_guesses']} | "
                             f"{r['losses']} |\n" for r in rows]
    (out / "failure_analysis.md").write_text("".join(report_lines), encoding="utf-8")
    print(f"[out] results written to {out.resolve()}")


# --- SECTION: assist (play real Wordle with the agent's help) ----------------

def cmd_assist(args):
    ctx = build_context(args)
    # default --strategies lists all five; assist needs one -> entropy unless one was chosen
    name = args.strategies[0] if len(args.strategies) == 1 else "entropy"
    strat = make_strategy(name, ctx, **strategy_kwargs(args))
    kb = KnowledgeBase(ctx)
    rng = random.Random(args.seed)
    print("Enter feedback as 5 chars: G=green, Y=yellow, -=grey (or 2/1/0). 'q' quits.")
    for turn in range(1, 7):
        suggestion = strat.choose(kb, rng)
        print(f"\nTurn {turn}: {kb.size} candidates. Suggested guess: {suggestion.upper()}")
        while True:
            try:
                played = input("  word you played [enter = suggestion]: ").strip().lower()
                if played == "q":
                    return
                played = played or suggestion
                text = input("  feedback: ").strip()
                if text.lower() == "q":
                    return
                code = pattern_to_code(parse_pattern(text))
                remaining = kb.update(played, code)
                break
            except (ValueError, KeyError) as err:      # bad pattern / unknown word
                print(f"  {err} -- try again.")
            except EOFError:
                return
        if remaining == 0:
            print("  No word is consistent with that feedback -- check your input.")
            return
        if kb.solved:
            print("  Solved!")
            return
        print("  candidates:", ", ".join(kb.candidate_words(limit=15)),
              "..." if kb.size > 15 else "")


# --- SECTION: utilities ------------------------------------------------------

def cmd_prepare(args):
    n = prepare_five_letter_file(args.raw, args.output)
    print(f"wrote {n} five-letter words to {args.output}")


def cmd_families(args):
    ctx = build_context(args)
    for pattern, members in list(word_families(ctx.answers).items())[:args.top]:
        print(f"{pattern.upper():6} ({len(members):2}): {', '.join(members)}")


# --- SECTION: Argument parser -------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--answers", help="answer list file (default data/answers.txt)")
    common.add_argument("--guesses", help="extra allowed-guess file (default data/allowed.txt)")
    common.add_argument("--sample", action="store_true", help="force built-in 157-word sample")
    common.add_argument("--cache", default="cache", help="pattern-matrix cache folder")
    common.add_argument("--strategies", nargs="+", default=list(STRATEGY_NAMES),
                        choices=STRATEGY_NAMES)
    common.add_argument("--pool", default="all", choices=["all", "candidates"],
                        help="entropy guess pool: any legal word or candidates only")
    common.add_argument("--k", type=int, default=10, help="lookahead branching factor")
    common.add_argument("--depth", type=int, default=2, help="lookahead depth")
    common.add_argument("--max-candidates", type=int, default=300,
                        help="lookahead only when domain <= this size")
    common.add_argument("--seed", type=int, default=0)

    p = argparse.ArgumentParser(description="Wordle guess-selection heuristics (AI-211)")
    sub = p.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("play", parents=[common], help="watch a strategy solve one word")
    sp.add_argument("target")
    sp.set_defaults(func=cmd_play)

    se = sub.add_parser("eval", parents=[common], help="benchmark strategies")
    se.add_argument("--limit", type=int, default=0, help="evaluate only N targets")
    se.add_argument("--fast", action="store_true", help="shortcut: --limit 100, <=2 seeds")
    se.add_argument("--seeds", type=int, default=5, help="seeds for random baselines")
    se.add_argument("--hard-cap", type=int, default=15, help="max guesses before giving up")
    se.add_argument("--out", default="results")
    se.add_argument("--no-plots", action="store_true")
    se.set_defaults(func=cmd_eval)

    sa = sub.add_parser("assist", parents=[common], help="interactive helper")
    sa.set_defaults(func=cmd_assist)

    sw = sub.add_parser("prepare-words", help="filter a dictionary to 5-letter words")
    sw.add_argument("raw")
    sw.add_argument("output")
    sw.set_defaults(func=cmd_prepare)

    sf = sub.add_parser("families", parents=[common], help="largest word families")
    sf.add_argument("--top", type=int, default=15)
    sf.set_defaults(func=cmd_families)
    return p


if __name__ == "__main__":
    arguments = build_parser().parse_args()
    arguments.func(arguments)
