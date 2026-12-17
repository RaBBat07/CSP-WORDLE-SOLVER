# =============================================================================
# FILE:     src/csp_solver.py
# OWNER:    Nehan Zafar (2025590)
# PROJECT:  Guess-Selection Heuristics for Wordle -- AI-211, GIK Institute, Fall 2026
# -----------------------------------------------------------------------------
# PURPOSE:
#   The agent's KNOWLEDGE BASE and CSP DOMAIN PRUNING.
#     * Variable : the hidden word X
#     * Domain   : D(X) = answer list
#     * Each observation (guess g, feedback p) is the constraint
#           feedback(g, X) == p
#     * After every observation we keep only the words that satisfy ALL
#       constraints so far  ->  D(X) shrinks monotonically (domain pruning).
#   This is also the "logical agent" view: the candidate set is exactly the set
#   of models of the knowledge base (all words consistent with every percept).
#
# KEY CONCEPTS:
#   CSP formulation, constraint propagation by filtering, logical entailment
#   (a word is ruled out once the KB entails it cannot be the answer).
#
# LIBRARIES USED:
#   * dataclasses -> SolverContext bundles the shared, read-only data
#   * numpy       -> candidate sets are int index arrays; pruning is one
#                    boolean-mask operation on a row of the pattern matrix
# =============================================================================

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .wordle_env import (WIN_CODE, feedback, load_or_build_pattern_matrix,
                         pattern_to_code)
from .word_lists import WordLists

# --- SECTION: Shared solver context ------------------------------------------


@dataclass
class SolverContext:
    """Everything strategies share: word lists, index maps, pattern matrix.

    matrix[g, a] = feedback code of guesses[g] against answers[a]
    """
    guesses: tuple[str, ...]
    answers: tuple[str, ...]
    matrix: np.ndarray
    guess_index: dict[str, int] = field(init=False)
    answer_index: dict[str, int] = field(init=False)
    answer_rows: np.ndarray = field(init=False)     # guess-row of each answer word

    def __post_init__(self):
        self.guess_index = {w: i for i, w in enumerate(self.guesses)}
        self.answer_index = {w: i for i, w in enumerate(self.answers)}
        self.answer_rows = np.array([self.guess_index[w] for w in self.answers],
                                    dtype=np.int64)

    @classmethod
    def from_word_lists(cls, words: WordLists, cache_dir="cache", verbose=False):
        matrix = load_or_build_pattern_matrix(words.guesses, words.answers,
                                              cache_dir=cache_dir, verbose=verbose)
        return cls(words.guesses, words.answers, matrix)


# --- SECTION: Knowledge base / domain pruning --------------------------------

class KnowledgeBase:
    """Holds the observations and the current (pruned) domain of the hidden word."""

    def __init__(self, ctx: SolverContext):
        self.ctx = ctx
        self.candidates = np.arange(len(ctx.answers), dtype=np.int64)   # full domain
        self.observations: list[tuple[str, int]] = []

    # -- update with one percept ------------------------------------------
    def update(self, guess: str, code: int) -> int:
        """Add constraint feedback(guess, X) == code; return the new domain size."""
        row = self.ctx.guess_index.get(guess.lower())
        if row is None:
            raise KeyError(f"{guess!r} is not in the guess list")
        keep = self.ctx.matrix[row, self.candidates] == code
        self.candidates = self.candidates[keep]
        self.observations.append((guess.lower(), int(code)))
        return len(self.candidates)

    # -- queries ----------------------------------------------------------
    @property
    def size(self) -> int:
        return len(self.candidates)

    @property
    def solved(self) -> bool:
        return bool(self.observations) and self.observations[-1][1] == WIN_CODE

    def candidate_words(self, limit: int | None = None) -> list[str]:
        idx = self.candidates if limit is None else self.candidates[:limit]
        return [self.ctx.answers[i] for i in idx]

    def guessed(self) -> set[str]:
        return {g for g, _ in self.observations}


# --- SECTION: Readable reference filter (used by tests / explanations) --------

def filter_candidates(words, guess: str, pattern) -> list[str]:
    """Plain-Python pruning: keep words w with feedback(guess, w) == pattern.
    Same result as KnowledgeBase.update, written for clarity, not speed."""
    target = pattern_to_code(pattern)
    return [w for w in words if pattern_to_code(feedback(guess, w)) == target]
