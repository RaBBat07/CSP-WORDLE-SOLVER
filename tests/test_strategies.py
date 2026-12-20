# =============================================================================
# FILE:     tests/test_strategies.py
# OWNER:    Nehan Zafar (2025590)
# PROJECT:  Guess-Selection Heuristics for Wordle -- AI-211, GIK Institute, Fall 2026
# -----------------------------------------------------------------------------
# PURPOSE:
#   Tests for the strategies: entropy maths, Heuristic A duplicate-letter rule,
#   determinism / seeding, and that every strategy actually finishes games.
#
# RUN:      python -m unittest discover -s tests -v
#
# LIBRARIES USED:
#   * unittest -> standard test runner
#   * math     -> expected entropy values (log2)
#   * numpy    -> tiny hand-made pattern matrices
# =============================================================================

import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.csp_solver import KnowledgeBase, SolverContext  # noqa: E402
from src.evaluator import play_game, summarise, word_families  # noqa: E402
from src.heuristics import (LetterFrequency, make_strategy,  # noqa: E402
                            pattern_entropies, STRATEGY_NAMES)
from src.lookahead import leaf_estimate  # noqa: E402
from src.word_lists import load_words  # noqa: E402


class TestEntropyMaths(unittest.TestCase):

    def test_uniform_split_is_log2_n(self):
        # one guess, 4 candidates, 4 different patterns -> 2 bits
        m = np.array([[0, 1, 2, 3]], dtype=np.uint8)
        h = pattern_entropies(m, np.array([0]), np.arange(4))
        self.assertAlmostEqual(h[0], 2.0)

    def test_no_split_is_zero(self):
        m = np.array([[5, 5, 5, 5]], dtype=np.uint8)
        self.assertAlmostEqual(pattern_entropies(m, np.array([0]), np.arange(4))[0], 0.0)

    def test_uneven_split(self):
        m = np.array([[0, 0, 0, 1]], dtype=np.uint8)
        expected = -(0.75 * math.log2(0.75) + 0.25 * math.log2(0.25))
        self.assertAlmostEqual(pattern_entropies(m, np.array([0]), np.arange(4))[0], expected)


class TestStrategies(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.ctx = SolverContext.from_word_lists(load_words(use_sample=True), cache_dir=None)

    def test_letter_freq_counts_duplicates_once(self):
        strat = LetterFrequency(self.ctx)
        kb = KnowledgeBase(self.ctx)
        coverage, _ = strat.scores(kb)
        freq = strat._contains.sum(axis=0)
        eerie = self.ctx.answer_index["eerie"]
        letters = set("eerie")
        self.assertEqual(coverage[eerie],
                         sum(freq[ord(c) - 97] for c in letters))

    def test_every_strategy_solves_every_sample_word(self):
        for name in STRATEGY_NAMES:
            if name == "random_full":
                continue          # baseline 1 is not expected to solve
            strat = make_strategy(name, self.ctx, k=5, depth=2)
            for target in self.ctx.answers[::10]:
                r = play_game(strat, self.ctx, target, seed=1, hard_cap=20)
                self.assertTrue(r.solved, msg=f"{name} failed on {target}")

    def test_deterministic_strategies_repeat_exactly(self):
        for name in ("letter_freq", "entropy", "lookahead"):
            a = play_game(make_strategy(name, self.ctx), self.ctx, "sound", seed=0)
            b = play_game(make_strategy(name, self.ctx), self.ctx, "sound", seed=99)
            self.assertEqual(a.guesses, b.guesses)

    def test_random_baselines_reproducible_with_seed(self):
        for name in ("random_full", "random_candidate"):
            s = make_strategy(name, self.ctx)
            a = play_game(s, self.ctx, "light", seed=7)
            b = play_game(s, self.ctx, "light", seed=7)
            self.assertEqual(a.guesses, b.guesses)

    def test_informed_beats_random_on_average(self):
        targets = self.ctx.answers
        ent = summarise([play_game(make_strategy("entropy", self.ctx), self.ctx, t)
                         for t in targets])
        rnd = summarise([play_game(make_strategy("random_candidate", self.ctx),
                                   self.ctx, t, seed=s)
                         for t in targets for s in range(3)])
        self.assertLessEqual(ent.avg_guesses_penalised, rnd.avg_guesses_penalised)


class TestHelpers(unittest.TestCase):

    def test_leaf_estimate_monotone(self):
        values = [leaf_estimate(n) for n in (1, 2, 3, 10, 100, 2315)]
        self.assertEqual(values, sorted(values))
        self.assertEqual(leaf_estimate(2), 1.5)

    def test_word_families_finds_ight(self):
        fams = word_families(["light", "might", "night", "right", "crane"], min_size=4)
        self.assertIn("_ight", fams)
        self.assertEqual(len(fams["_ight"]), 4)


if __name__ == "__main__":
    unittest.main()
