# =============================================================================
# FILE:     src/wordle_env.py
# OWNER:    Rayyan Ahmad Butt (2025727)
# PROJECT:  Guess-Selection Heuristics for Wordle -- AI-211, GIK Institute, Fall 2026
# ----------------------------------------------------------------------------
# PURPOSE:
#The Wordle ENVIRONMENT (simulator):
#1. exact feedback rules, including duplicate letters
#2. compact pattern encoding (0..242) used everywhere else
#3. a WordleGame object that tracks guesses and win / loss state
#4. a vectorised "pattern matrix" P[g, a] = feedback(guess g, answer a)
#built once with NumPy and cached to disk, so heuristics never
#recompute feedback inside their inner loops.
# KEY CONCEPTS:
#   * Environment / percept: the agent only observes the feedback pattern  
#* Each pattern is a CONSTRAINT on the hidden word (used by csp_solver.py)
# FEEDBACK ENCODING:
#   per letter: 2 = green (right letter, right spot)   shown as 'G'
#               
#               
#   1 = yellow (letter elsewhere)            
# 0 = grey (letter absent / used up)       
# shown as 'Y'
# shown as '-'
# whole pattern code = sum(value_i * 3**i)  -> integer in [0, 242]
#   
#
# all-green ("win")  = 2*(1+3+9+27+81) = 242
# DUPLICATE-LETTER RULE (official Wordle behaviour):
#   Pass 1: mark greens; they consume their letter in the target.
#   
#           
#Pass 2: left-to-right, a non-green guess letter is yellow only while the target still has an unconsumed copy of that letter; else grey.
# LIBRARIES USED:
#   * collections.Counter -> counts unconsumed target letters in pass 2 
# * functools.lru_cache -> memoises feedback_code() for repeated (guess, target) pairs
# * dataclasses         
# * hashlib             
# * pathlib             
# * numpy               -> WordleGame state container-> fingerprint of the word lists for the on-disk cache name-> cache folder handling-> vectorised pattern-matrix construction (uint8 matrix)
# =============================================================================
from __future__ import annotations
import hashlib
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
import numpy as np
# --- SECTION: Constants ------------------------------------------------------
WORD_LENGTH = 5
MAX_GUESSES = 6
GREY, YELLOW, GREEN = 0, 1, 2
NUM_PATTERNS = 3 ** WORD_LENGTH                                   # 243
WIN_CODE = sum(GREEN * 3 ** i for i in range(WORD_LENGTH))        # 242
_SYMBOL = {GREY: "-", YELLOW: "Y", GREEN: "G"}
_PARSE = {"-": GREY, "0": GREY, "x": GREY, "b": GREY, ".": GREY,
          "y": YELLOW, "1": YELLOW,
          "g": GREEN, "2": GREEN}
# --- SECTION: Exact feedback (pure Python reference implementation) ----------
def feedback(guess: str, target: str) -> tuple[int, ...]:
    """Return a 5-tuple of 0/1/2 for `guess` against hidden `target`."""
    guess, target = guess.lower(), target.lower()
    if len(guess) != WORD_LENGTH or len(target) != WORD_LENGTH:
        raise ValueError("Both words must have exactly 5 letters.")
    result = [GREY] * WORD_LENGTH
    unused = Counter()                     # target letters not consumed by greens
    # Pass 1: greens
    for i, (g, t) in enumerate(zip(guess, target)):
        if g == t:
            result[i] = GREEN
        else:
            unused[t] += 1
    # Pass 2: yellows, left to right, limited by remaining copies
    for i, g in enumerate(guess):
        if result[i] != GREEN and unused[g] > 0:
            result[i] = YELLOW
            unused[g] -= 1
    return tuple(result)
# --- SECTION: Pattern encoding / decoding ------------------------------------
def pattern_to_code(pattern) -> int:
    """(2,1,0,0,2) -> integer in [0, 242]; position 0 is the least significant digit."""
    return sum(int(v) * 3 ** i for i, v in enumerate(pattern))
def code_to_pattern(code: int) -> tuple[int, ...]:
    """Inverse of pattern_to_code."""
    digits = []
    for _ in range(WORD_LENGTH):
        digits.append(code % 3)
        code //= 3
    return tuple(digits)
def pattern_to_str(pattern_or_code) -> str:
    """Human-readable 'GY--G' string from a tuple or an integer code."""
    pattern = (code_to_pattern(pattern_or_code)
               if isinstance(pattern_or_code, (int, np.integer)) else pattern_or_code)
    return "".join(_SYMBOL[v] for v in pattern)
def parse_pattern(text: str) -> tuple[int, ...]:
    """Accept 'GY--G', 'gy..g', '21002' or 'GYBBG' (B/x = grey)."""
    text = text.strip().lower()
    if len(text) != WORD_LENGTH or any(ch not in _PARSE for ch in text):
        raise ValueError(f"Bad pattern {text!r}: use 5 chars from G/Y/- or 2/1/0.")
    return tuple(_PARSE[ch] for ch in text)
@lru_cache(maxsize=200_000)  # why: games re-ask the same (guess, target) pairs often
def feedback_code(guess: str, target: str) -> int:
    """Integer code of feedback(guess, target)."""
    return pattern_to_code(feedback(guess, target))
# --- SECTION: Game state (win / loss tracking) --------------------------------
@dataclass
class WordleGame:
    """One game of Wordle against a known hidden target."""
    target: str
    max_guesses: int = MAX_GUESSES
    history: list[tuple[str, int]] = field(default_factory=list)   # (guess, code)
    def guess(self, word: str) -> int:
        """Play `word`; returns its feedback code. Raises if the game is already over."""
        if self.is_over:
            raise RuntimeError("Game is over; no more guesses allowed.")
        code = feedback_code(word.lower(), self.target.lower())
        self.history.append((word.lower(), code))
        return code
    @property
    def num_guesses(self) -> int:
        return len(self.history)
    @property
    def is_won(self) -> bool:
        return bool(self.history) and self.history[-1][1] == WIN_CODE
    @property
    def is_lost(self) -> bool:
        return not self.is_won and self.num_guesses >= self.max_guesses
    @property
    def is_over(self) -> bool:
        return self.is_won or self.is_lost
    def board(self) -> str:
        """Text board, one 'WORD  GY--G' line per guess."""
        return "\n".join(f"{w.upper()}  {pattern_to_str(c)}" for w, c in self.history)
# --- SECTION: Vectorised pattern matrix (NumPy) ------------------------------
def _encode(words) -> np.ndarray:
    """Words -> (n, 5) uint8 array of letter indices 0..25."""
    return (np.frombuffer("".join(words).encode("ascii"), dtype=np.uint8)
            .reshape(len(words), WORD_LENGTH) - ord("a"))
def build_pattern_matrix(guesses, answers, chunk: int = 400) -> np.ndarray:
    """Return uint8 matrix M with M[i, j] = feedback code of guesses[i] vs answers[j].
    Duplicate handling without a Python loop over pairs:
      green[i]  = guess[i] == answer[i]
      avail[i]  = # non-green answer positions holding letter guess[i]
      rank[i]   = # earlier non-green guess positions with the same letter
      yellow[i] = not green[i] and rank[i] < avail[i]
    This is exactly the left-to-right rule in feedback() above.
    """
    G, A = _encode(guesses), _encode(answers)
    out = np.empty((len(guesses), len(answers)), dtype=np.uint8)
    powers = (3 ** np.arange(WORD_LENGTH)).astype(np.uint8)
    Ab = A[None, :, :]                                            # (1, nA, 5)
    for start in range(0, len(guesses), chunk):
        Gb = G[start:start + chunk][:, None, :]                   # (c, 1, 5)
        green = Gb == Ab                                          # (c, nA, 5)
        codes = (green * 2).astype(np.uint8)
        for i in range(WORD_LENGTH):
            gi = Gb[:, :, i:i + 1]                                # (c, 1, 1)
            avail = ((Ab == gi) & ~green).sum(axis=2)             # (c, nA)
            if i > 0:
                rank = ((Gb[:, :, :i] == gi) & ~green[:, :, :i]).sum(axis=2)
            else:
                rank = 0
            yellow = ~green[:, :, i] & (rank < avail)
            codes[:, :, i] += yellow.astype(np.uint8)
        out[start:start + chunk] = (codes * powers).sum(axis=2, dtype=np.uint16)
    return out
def load_or_build_pattern_matrix(guesses, answers,
                                 cache_dir: str | Path | None = "cache",
                                 verbose: bool = False) -> np.ndarray:
    """Build the matrix once, then reuse the .npy file keyed by a hash of both lists."""
    if cache_dir is None:
        return build_pattern_matrix(guesses, answers)
    key = hashlib.sha1(("|".join(guesses) + "#" + "|".join(answers)).encode()).hexdigest()[:16]
    path = Path(cache_dir) / f"patterns_{len(guesses)}x{len(answers)}_{key}.npy"
    if path.exists():
        return np.load(path)
    if verbose:
        print(f"[cache] building pattern matrix {len(guesses)} x {len(answers)} ...")
    matrix = build_pattern_matrix(guesses, answers)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, matrix)
    return matrix