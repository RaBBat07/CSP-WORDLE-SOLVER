# =============================================================================
# FILE:     src/lookahead.py
# OWNER:    Zubair Khan (2025915)
# PROJECT:  Guess-Selection Heuristics for Wordle -- AI-211, GIK Institute, Fall 2026
# -----------------------------------------------------------------------------
# PURPOSE:
#   OPTIONAL EXTENSION: depth-limited lookahead search on top of Heuristic B.
#
#   Instead of trusting one-step entropy, we estimate the EXPECTED NUMBER OF
#   GUESSES still needed, looking `depth` moves ahead:
#
#     cost(g, S, d) = 1 + sum_{p != win} P(p|g) * V(S_p, d-1)
#     V(S, d)       = 1                       if |S| == 1
#                   = 1.5                     if |S| == 2   (guess one, 50% right)
#                   = h(|S|)                  if d == 0     (heuristic leaf value)
#                   = min_{g in topK(S)} cost(g, S, d)     otherwise
#
#   where S_p = candidates that would give pattern p, and topK = the k guesses
#   with highest entropy (Heuristic B is used to PRUNE the branching factor).
#
#   Leaf estimate h(n) = 1.5 + log2(n/2) / 4.66   (n >= 2)
#     - equals 1.5 at n = 2 (exact), grows with log of the domain size
#     - 4.66 bits ~= typical information gained per Wordle guess; calibrated so
#       h(2315) ~= 3.7, close to what entropy play needs from the full list.
#
# COST CONTROL (runtime vs accuracy knobs exposed on the CLI):
#   * k              -> branching factor per level      (--k)
#   * depth          -> how many moves to look ahead    (--depth)
#   * max_candidates -> above this domain size, fall back to plain Heuristic B
#                       (the opening move from 2000+ words is too expensive)
#   * Inner levels rank only the CANDIDATES of that subset (cheap, documented
#     approximation); the root level ranks the full pool.
#
# LIBRARIES USED:
#   * heapq.nlargest      -> top-k guesses by entropy in O(n log k), no full sort
#   * functools.lru_cache -> memoise V(S, d); the same subsets reappear across
#                            sibling branches and across games
#   * math                -> log2 for the leaf estimate
#   * numpy               -> grouping candidates by pattern (np.unique)
# =============================================================================

from __future__ import annotations

import heapq
import math
from functools import lru_cache

import numpy as np

from .heuristics import EntropyStrategy, Strategy, pattern_entropies
from .wordle_env import WIN_CODE

# --- SECTION: Leaf heuristic --------------------------------------------------

BITS_PER_GUESS = 4.66


def leaf_estimate(n: int) -> float:
    """Rough expected number of guesses left for a domain of size n."""
    if n <= 1:
        return 1.0
    return 1.5 + math.log2(n / 2) / BITS_PER_GUESS


# --- SECTION: Lookahead strategy ---------------------------------------------

class LookaheadStrategy(Strategy):
    """Depth-limited expectimin search over the top-k entropy guesses."""

    def __init__(self, ctx, k: int = 10, depth: int = 2,
                 max_candidates: int = 300, pool: str = "all"):
        super().__init__(ctx)
        self.k, self.depth, self.max_candidates = k, depth, max_candidates
        self.name = f"lookahead_d{depth}_k{k}"
        self.entropy = EntropyStrategy(ctx, pool=pool)
        self.nodes_expanded = 0
        # per-instance caches (lru_cache explained in the header)
        self._value = lru_cache(maxsize=200_000)(self._value_uncached)
        self._root = lru_cache(maxsize=50_000)(self._root_uncached)

    # -- top-k selection ------------------------------------------------------
    def _top_k(self, rows: np.ndarray, cand: np.ndarray) -> list[int]:
        h = pattern_entropies(self.ctx.matrix, rows, cand)
        # heapq.nlargest: O(n log k) instead of sorting all n guesses
        best = heapq.nlargest(self.k, range(len(rows)), key=h.__getitem__)
        return [int(rows[i]) for i in best]

    # -- expected cost of one guess ------------------------------------------
    def _cost(self, row: int, cand: np.ndarray, depth: int) -> float:
        self.nodes_expanded += 1
        codes = self.ctx.matrix[row, cand]
        patterns, counts = np.unique(codes, return_counts=True)
        n = len(cand)
        total = 1.0
        for p, c in zip(patterns, counts):
            if p == WIN_CODE:
                continue
            subset = cand[codes == p]
            total += (c / n) * self._value(tuple(subset.tolist()), depth - 1)
        return total

    # -- value of a candidate set --------------------------------------------
    def _value_uncached(self, subset: tuple[int, ...], depth: int) -> float:
        n = len(subset)
        if n == 1:
            return 1.0
        if n == 2:
            return 1.5
        if depth <= 0:
            return leaf_estimate(n)
        cand = np.array(subset, dtype=np.int64)
        rows = self.ctx.answer_rows[cand]            # inner levels: candidates only
        return min(self._cost(r, cand, depth) for r in self._top_k(rows, cand))

    # -- root decision ---------------------------------------------------------
    def _root_uncached(self, cand_bytes: bytes) -> str:
        cand = np.frombuffer(cand_bytes, dtype=np.int64)
        rows, _ = self.entropy.ranked(_FakeKB(cand))
        top = self._top_k(rows, cand)
        # extra root options: the best candidate words (they can win immediately)
        top += [r for r in self._top_k(self.ctx.answer_rows[cand], cand) if r not in top]
        best_row = min(top, key=lambda r: (self._cost(r, cand, self.depth), r))
        return self.ctx.guesses[best_row]

    def choose(self, kb, rng):
        quick = self._only_candidate(kb)
        if quick:
            return quick
        if kb.size > self.max_candidates:
            return self.entropy.choose(kb, rng)       # too big: plain Heuristic B
        return self._root(kb.candidates.tobytes())


class _FakeKB:
    """Minimal stand-in so EntropyStrategy.ranked() can be reused on a raw array."""
    def __init__(self, candidates):
        self.candidates = candidates
