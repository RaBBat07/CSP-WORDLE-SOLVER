# =============================================================================
# FILE:     tests/test_wordle.py
# OWNER:    Rayyan Ahmad Butt (2025727)
# PROJECT:  Guess-Selection Heuristics for Wordle -- AI-211, GIK Institute, Fall 2026
# ----------------------------------------------------------------------------
# PURPOSE:
#   Unit tests for the simulator, the pattern matrix and CSP pruning.
#   Edge cases: duplicate letters in guess, duplicate letters in target,
#   green-before-yellow priority, all-grey, all-green, win / loss states.
#
# RUN:      python -m unittest discover -s tests -v      (or: pytest -q)
#
# LIBRARIES USED:
#   * unittest  -> standard-library test runner (no extra install needed)
#   * itertools -> exhaustive (guess, target) pairs for the matrix check
#   * random    -> seeded sample of pairs for the KB consistency check
# =============================================================================
import itertools
import random
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.csp_solver import KnowledgeBase, SolverContext, filter_candidates  # noqa: E402
from src.word_lists import FALLBACK_WORDS, clean_words, load_words  # noqa: E402
from src.wordle_env import (WIN_CODE, WordleGame, build_pattern_matrix,  # noqa: E402
                            code_to_pattern, feedback, feedback_code,
                            parse_pattern, pattern_to_code, pattern_to_str)
def fb(guess, target):
    """Shorthand: feedback as a 'GY--G' string."""
    return pattern_to_str(feedback(guess, target))
# --- SECTION: Feedback rules --------------------------------------------------
class TestFeedback(unittest.TestCase):
    def test_all_green(self):
        self.assertEqual(fb("crane", "crane"), "GGGGG")
        self.assertEqual(feedback_code("crane", "crane"), WIN_CODE)
    def test_all_grey(self):
        self.assertEqual(fb("fuzzy", "crane"), "-----")
    def test_mixed_green_yellow_grey(self):
        # c,r green; a yellow (target has 'a' elsewhere); t,e grey/green check
        self.assertEqual(fb("crate", "carte"), "GYYGG")
    def test_duplicate_in_guess_single_in_target(self):
        # target ABIDE has one E: first E yellow, second E grey
        self.assertEqual(fb("speed", "abide"), "--Y-Y")
    def test_green_takes_priority_over_earlier_duplicate(self):
        # THOSE has one E (last spot) -> GEESE's E's at 1,2 are grey, last E green
        self.assertEqual(fb("geese", "those"), "---GG")
    def test_duplicate_in_target_single_in_guess(self):
        # LLAMA has two L's; ALLOY: L(1) green, L(2) yellow, A yellow
        self.assertEqual(fb("alloy", "llama"), "YGY--")
    def test_duplicate_both_more_in_guess(self):
        # EERIE vs THREE: target has 2 E's (pos 3,4); R matches at pos 2
        # pos4 E green; pos0 E yellow (one copy left); pos1 E grey (used up)
        self.assertEqual(fb("eerie", "three"), "Y-G-G")
    def test_triple_letter_target_limits(self):
        # explicit: LABEL vs LLAMA -> L green, A yellow, B grey, E grey, L yellow
        self.assertEqual(fb("label", "llama"), "GY--Y")
    def test_case_insensitive(self):
        self.assertEqual(fb("CRANE", "crane"), "GGGGG")
    def test_bad_length_raises(self):
        with self.assertRaises(ValueError):
            feedback("cat", "crane")
# --- SECTION: Encoding / parsing ----------------------------------------------
class TestEncoding(unittest.TestCase):
    def test_roundtrip_all_codes(self):
        for code in range(243):
            self.assertEqual(pattern_to_code(code_to_pattern(code)), code)
    def test_parse_formats(self):
        self.assertEqual(parse_pattern("GY--G"), (2, 1, 0, 0, 2))
        self.assertEqual(parse_pattern("21002"), (2, 1, 0, 0, 2))
        self.assertEqual(parse_pattern("gybbg"), (2, 1, 0, 0, 2))
    def test_parse_rejects_garbage(self):
        with self.assertRaises(ValueError):
            parse_pattern("GGZZG")
    def test_win_code(self):
        self.assertEqual(WIN_CODE, 242)
# --- SECTION: Vectorised matrix == reference implementation ----------------
class TestPatternMatrix(unittest.TestCase):
    def test_matrix_matches_pure_python_exhaustively(self):
        words = list(FALLBACK_WORDS) + ["geese", "those", "speed", "abide",
                                        "alloy", "label", "three", "eerie"]
        words = clean_words(words)
        m = build_pattern_matrix(words, words, chunk=37)   # odd chunk tests slicing
        for (i, g), (j, t) in itertools.product(enumerate(words), enumerate(words)):
            self.assertEqual(int(m[i, j]), feedback_code(g, t), msg=f"{g} vs {t}")
# --- SECTION: Game state ------------------------------------------------------
class TestGame(unittest.TestCase):
    def test_win_state(self):
        g = WordleGame("light")
        g.guess("crane")
        self.assertFalse(g.is_over)
        g.guess("light")
        self.assertTrue(g.is_won and g.is_over and not g.is_lost)
        self.assertEqual(g.num_guesses, 2)
    def test_loss_after_six(self):
        g = WordleGame("light")
        for w in ["might", "night", "right", "sight", "tight", "fight"]:
            g.guess(w)
        self.assertTrue(g.is_lost and g.is_over and not g.is_won)
        with self.assertRaises(RuntimeError):
            g.guess("light")
    def test_win_on_last_guess(self):
        g = WordleGame("light")
        for w in ["might", "night", "right", "sight", "tight", "light"]:
            g.guess(w)
        self.assertTrue(g.is_won)
        self.assertFalse(g.is_lost)
# --- SECTION: CSP pruning / knowledge base ----------------------------------
class TestKnowledgeBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctx = SolverContext.from_word_lists(load_words(use_sample=True), cache_dir=None)
    def test_target_never_pruned(self):
        rng = random.Random(42)
        for _ in range(200):
            target = rng.choice(self.ctx.answers)
            kb = KnowledgeBase(self.ctx)
            for guess in rng.sample(self.ctx.guesses, 4):
                kb.update(guess, feedback_code(guess, target))
                self.assertIn(target, kb.candidate_words())
    def test_every_candidate_consistent_with_all_observations(self):
        kb = KnowledgeBase(self.ctx)
        target = "sound"
        for guess in ["crane", "light", "mouse"]:
            kb.update(guess, feedback_code(guess, target))
        for w in kb.candidate_words():
            for g, code in kb.observations:
                self.assertEqual(feedback_code(g, w), code)
    def test_vectorised_equals_reference_filter(self):
        kb = KnowledgeBase(self.ctx)
        pattern = feedback("round", "hound")
        kb.update("round", pattern_to_code(pattern))
        self.assertEqual(sorted(kb.candidate_words()),
                         sorted(filter_candidates(self.ctx.answers, "round", pattern)))
    def test_domain_shrinks_monotonically(self):
        kb = KnowledgeBase(self.ctx)
        sizes = [kb.size]
        for guess in ["slate", "round", "light"]:
            sizes.append(kb.update(guess, feedback_code(guess, "might")))
        self.assertEqual(sizes, sorted(sizes, reverse=True))
if __name__ == "__main__":
    unittest.main()