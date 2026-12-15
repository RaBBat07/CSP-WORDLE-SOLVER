# =============================================================================
# FILE:     src/heuristics.py
# OWNER:    Nehan Zafar (2025590)
# PROJECT:  Guess-Selection Heuristics for Wordle -- AI-211, GIK Institute, Fall 2026
# -----------------------------------------------------------------------------
# PURPOSE:
#   Guess-selection strategies (the agent's decision rule):
#     Baseline 1  RandomFullList   - random legal word, ignores feedback
#     Baseline 2  RandomCandidate  - random word still consistent with the KB
#     Heuristic A LetterFrequency  - candidate covering the most frequent letters
#     Heuristic B EntropyStrategy  - word maximising expected information
#                 H(g) = - sum_p P(p|g) log2 P(p|g)
#   (Heuristic B + depth-limited lookahead lives in src/lookahead.py.)
#
# KEY CONCEPTS:
#   heuristic evaluation function, entropy / information gain, tie-breaking
#
# DUPLICATE LETTERS IN HEURISTIC A (documented design choice):
#   freq[c] = number of remaining candidates that CONTAIN letter c at least once
#             (document frequency, so "LLAMA" adds 1 to 'l', not 2).
#   score(w) = sum of freq[c] over the DISTINCT letters of w
#             (so "EERIE" earns freq['e'] once, not three times).
#   Reason: a repeated letter in a guess gives almost no new information about
#   letter presence; counting it twice would reward words like "EERIE".
#   Tie-break: positional score = sum_i (# candidates with letter w[i] at spot i),
#   then alphabetical order, so the strategy is fully deterministic.
#
# LIBRARIES USED:
#   * functools.lru_cache -> EntropyStrategy memoises the best guess per
#                            candidate set; the opening guess is identical in
#                            every game, so it is computed only ONCE per run.
#   * random              -> seeded random.Random for reproducible baselines
#   * numpy               -> vectorised entropy for thousands of guesses at once
# =============================================================================

from __future__ import annotations

import random
from functools import lru_cache

import numpy as np

from .csp_solver import KnowledgeBase, SolverContext
from .wordle_env import NUM_PATTERNS

# --- SECTION: Entropy computation (shared with lookahead.py) -----------------


def pattern_entropies(matrix: np.ndarray, guess_rows: np.ndarray,
                      candidates: np.ndarray, chunk: int = 2048) -> np.ndarray:
    """Entropy (bits) of the feedback distribution for each guess row.

    For guess g:  P(p|g) = (# candidates giving pattern p) / (# candidates).
    Counting is vectorised: row r's patterns are shifted by r*243 so a single
    np.bincount counts every (row, pattern) pair at once.
    """
    n = len(candidates)
    out = np.empty(len(guess_rows), dtype=np.float64)
    if n == 0:
        out.fill(0.0)
        return out
    for s in range(0, len(guess_rows), chunk):
        rows = guess_rows[s:s + chunk]
        sub = matrix[rows][:, candidates].astype(np.int64)            # (c, n)
        c = len(rows)
        flat = (sub + (np.arange(c, dtype=np.int64) * NUM_PATTERNS)[:, None]).ravel()
        counts = np.bincount(flat, minlength=c * NUM_PATTERNS).reshape(c, NUM_PATTERNS)
        p = counts / n
        with np.errstate(divide="ignore", invalid="ignore"):
            out[s:s + chunk] = -np.where(p > 0, p * np.log2(p), 0.0).sum(axis=1)
    return out


def guess_pool_rows(ctx: SolverContext, kb: KnowledgeBase, pool: str) -> np.ndarray:
    """'all' -> every legal guess; 'candidates' -> only still-possible answers."""
    if pool == "candidates":
        return ctx.answer_rows[kb.candidates]
    return np.arange(len(ctx.guesses), dtype=np.int64)


# --- SECTION: Strategy interface ---------------------------------------------

class Strategy:
    """Base class. Subclasses implement choose(kb, rng) -> guess word."""
    name = "base"
    deterministic = True          # random baselines set this to False

    def __init__(self, ctx: SolverContext):
        self.ctx = ctx

    def choose(self, kb: KnowledgeBase, rng: random.Random) -> str:
        raise NotImplementedError

    def _only_candidate(self, kb: KnowledgeBase) -> str | None:
        """Shared rule: with <= 2 candidates, just guess the first one."""
        if kb.size <= 2:
            return self.ctx.answers[kb.candidates[0]]
        return None


# --- SECTION: Baseline 1 - random word from the full list -------------------

class RandomFullList(Strategy):
    """Ignores feedback completely (only avoids repeating its own guesses)."""
    name = "baseline1_random_full"
    deterministic = False

    def choose(self, kb, rng):
        used = kb.guessed()
        while True:
            word = self.ctx.guesses[rng.randrange(len(self.ctx.guesses))]
            if word not in used:
                return word


# --- SECTION: Baseline 2 - random consistent candidate ----------------------

class RandomCandidate(Strategy):
    """Uses the KB (domain pruning) but picks uniformly among candidates."""
    name = "baseline2_random_candidate"
    deterministic = False

    def choose(self, kb, rng):
        return self.ctx.answers[kb.candidates[rng.randrange(kb.size)]]


# --- SECTION: Heuristic A - letter frequency ---------------------------------

class LetterFrequency(Strategy):
    """Pick the candidate whose distinct letters are most common among candidates."""
    name = "heuristicA_letter_freq"

    def __init__(self, ctx):
        super().__init__(ctx)
        letters = (np.frombuffer("".join(ctx.answers).encode(), dtype=np.uint8)
                   .reshape(-1, 5) - ord("a"))
        self._letters = letters                                     # (nA, 5)
        onehot = np.zeros((len(ctx.answers), 26), dtype=np.int32)  # contains letter?
        for i in range(5):
            onehot[np.arange(len(ctx.answers)), letters[:, i]] = 1
        self._contains = onehot

    def scores(self, kb: KnowledgeBase) -> tuple[np.ndarray, np.ndarray]:
        cand = kb.candidates
        freq = self._contains[cand].sum(axis=0)                 # document frequency
        coverage = self._contains[cand] @ freq                  # distinct letters only
        L = self._letters[cand]
        pos_freq = np.stack([np.bincount(L[:, i], minlength=26) for i in range(5)])
        positional = sum(pos_freq[i][L[:, i]] for i in range(5))
        return coverage, positional

    def choose(self, kb, rng):
        quick = self._only_candidate(kb)
        if quick:
            return quick
        coverage, positional = self.scores(kb)
        # np.lexsort sorts by last key first -> primary key = coverage
        order = np.lexsort((-positional, -coverage))
        return self.ctx.answers[kb.candidates[order[0]]]


# --- SECTION: Heuristic B - maximum expected information (entropy) ----------

class EntropyStrategy(Strategy):
    """argmax_g H(g); ties broken in favour of words that could be the answer."""
    name = "heuristicB_entropy"

    def __init__(self, ctx, pool: str = "all"):
        super().__init__(ctx)
        self.pool = pool
        if pool != "all":
            self.name = f"heuristicB_entropy_{pool}"
        # lru_cache wraps a bound helper so each strategy instance has its own cache
        self._best_cached = lru_cache(maxsize=50_000)(self._best_for_state)

    def ranked(self, kb: KnowledgeBase) -> tuple[np.ndarray, np.ndarray]:
        """Return (guess_rows, entropy) for the current pool (unsorted)."""
        rows = guess_pool_rows(self.ctx, kb, self.pool)
        return rows, pattern_entropies(self.ctx.matrix, rows, kb.candidates)

    def _best_for_state(self, cand_bytes: bytes) -> str:
        cand = np.frombuffer(cand_bytes, dtype=np.int64)
        if self.pool == "candidates":
            rows = self.ctx.answer_rows[cand]
        else:
            rows = np.arange(len(self.ctx.guesses), dtype=np.int64)
        h = pattern_entropies(self.ctx.matrix, rows, cand)
        # tiny bonus: among equal-entropy guesses prefer a possible answer
        cand_rows = np.zeros(len(self.ctx.guesses), dtype=bool)
        cand_rows[self.ctx.answer_rows[cand]] = True
        bonus = cand_rows[rows] * 1e-9
        return self.ctx.guesses[rows[int(np.argmax(h + bonus))]]

    def choose(self, kb, rng):
        quick = self._only_candidate(kb)
        if quick:
            return quick
        return self._best_cached(kb.candidates.tobytes())


# --- SECTION: Registry used by main.py / evaluator.py ------------------------

def make_strategy(name: str, ctx: SolverContext, **kwargs) -> Strategy:
    """Factory: build a strategy from its short CLI name."""
    from .lookahead import LookaheadStrategy   # local import avoids a cycle
    table = {
        "random_full": lambda: RandomFullList(ctx),
        "random_candidate": lambda: RandomCandidate(ctx),
        "letter_freq": lambda: LetterFrequency(ctx),
        "entropy": lambda: EntropyStrategy(ctx, pool=kwargs.get("pool", "all")),
        "lookahead": lambda: LookaheadStrategy(
            ctx, k=kwargs.get("k", 10), depth=kwargs.get("depth", 2),
            max_candidates=kwargs.get("max_candidates", 300),
            pool=kwargs.get("pool", "all")),
    }
    if name not in table:
        raise KeyError(f"Unknown strategy {name!r}; choose from {sorted(table)}")
    return table[name]()


STRATEGY_NAMES = ("random_full", "random_candidate", "letter_freq", "entropy", "lookahead")
