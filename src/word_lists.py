# =============================================================================
# FILE:     src/word_lists.py
# OWNER:    Rayyan Ahmad Butt (2025727)
# PROJECT:  Guess-Selection Heuristics for Wordle -- AI-211, GIK Institute, Fall 2026
# ----------------------------------------------------------------------------
# PURPOSE:
#   Load the two word lists the project needs:
#     * ANSWERS  -> the domain of the hidden-word variable (the CSP domain)
#     * GUESSES  -> every word the agent is allowed to type (always includes ANSWERS)
#   If no files are supplied, a small built-in sample list is used so that the
#   whole pipeline (tests, CLI, plots) runs instantly with zero downloads.
#
# KEY CONCEPTS:
#   * CSP variable domain = list of possible answers
#   * Reproducibility: lists are cleaned, de-duplicated and kept in a fixed order
#
# LIBRARIES USED:
#   * pathlib     -> OS-independent file paths (works on Windows / Linux / macOS)
#   * dataclasses -> a tiny read-only container (WordLists) instead of a loose tuple
#   * string      -> `ascii_lowercase` to validate that words contain only a-z
# =============================================================================
from __future__ import annotations
import string
from dataclasses import dataclass
from pathlib import Path
# --- SECTION: Constants ------------------------------------------------------
WORD_LENGTH = 5
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ANSWERS_PATH = PROJECT_ROOT / "data" / "answers.txt"
DEFAULT_GUESSES_PATH = PROJECT_ROOT / "data" / "allowed.txt"
# Small built-in sample (157 common five-letter English words, hand-picked).
# It deliberately contains "hard" families of near-identical words
# (_IGHT, _OUND, _ATCH, _ILL_, SHA__ ...) so the failure analysis also works on it.
FALLBACK_WORDS: tuple[str, ...] = (
    # _IGHT family
    "light", "might", "night", "right", "sight", "tight", "fight",
    # _OUND family
    "bound", "found", "hound", "mound", "pound", "round", "sound", "wound",
    # _ATCH family
    "batch", "catch", "hatch", "latch", "match", "patch", "watch",
    # _ILLS / _ILLY family
    "bills", "fills", "hills", "kills", "mills", "pills", "silly", "hilly",
    # SHA__ family
    "shade", "shake", "shale", "shame", "shape", "share", "shark", "sharp", "shave",
    # _ASTE family
    "baste", "caste", "haste", "paste", "taste", "waste",
    # general vocabulary
    "about", "above", "actor", "adult", "after", "again", "agent", "alarm",
    "album", "alert", "alive", "allow", "alone", "angle", "apple", "arena",
    "audio", "award", "basic", "beach", "begin", "black", "blade", "blank",
    "blind", "block", "board", "brain", "bread", "brick", "brief", "bring",
    "broad", "brown", "brush", "build", "cabin", "candy", "chain", "chair",
    "chart", "chess", "chief", "child", "claim", "class", "clean", "clear",
    "climb", "clock", "cloud", "coast", "crane", "crash", "cream", "crime",
    "crowd", "dance", "depth", "dream", "dress", "drink", "drive", "earth",
    "eerie", "enemy", "entry", "equal", "error", "event", "faith", "field",
    "flame", "floor", "fruit", "ghost", "giant", "glass", "grace", "grain",
    "grape", "green", "guess", "heart", "horse", "house", "image", "judge",
    "knife", "lemon", "level", "llama", "magic", "money", "mouse", "music",
    "ocean", "plant", "queen", "quiet", "radio", "river", "slate", "smile",
    "stone", "sweet", "table", "train", "truth", "vivid", "voice", "world",
)
ALLOWED_CHARS = frozenset(string.ascii_lowercase)
# --- SECTION: Data container --------------------------------------------------
@dataclass(frozen=True)
class WordLists:
    """Immutable bundle of the two lists plus a human-readable source label."""
    answers: tuple[str, ...]   # CSP domain (possible hidden words)
    guesses: tuple[str, ...]   # legal guesses (superset of answers)
    source: str                # e.g. "built-in sample" or file paths
# --- SECTION: Cleaning helpers ------------------------------------------------
def clean_words(raw_words) -> list[str]:
    """Lower-case, strip, keep only 5-letter a-z words, de-duplicate keeping order."""
    seen: set[str] = set()
    cleaned: list[str] = []
    for word in raw_words:
        w = word.strip().lower()
        if len(w) == WORD_LENGTH and set(w) <= ALLOWED_CHARS and w not in seen:
            seen.add(w)
            cleaned.append(w)
    return cleaned
def load_word_file(path: str | Path) -> list[str]:
    """Read one word per line (extra columns / blank lines are ignored)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Word list not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        first_tokens = (line.split()[0] for line in fh if line.strip())
        return clean_words(first_tokens)
def prepare_five_letter_file(raw_path: str | Path, out_path: str | Path) -> int:
    """Convert a big public dictionary (e.g. dwyl words_alpha.txt) into a clean
    five-letter list. Returns the number of words written."""
    words = load_word_file(raw_path)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(words) + "\n", encoding="utf-8")
    return len(words)
# --- SECTION: Public loader --------------------------------------------------
def load_words(answers_path: str | Path | None = None,
               guesses_path: str | Path | None = None,
               use_sample: bool = False) -> WordLists:
    """Return WordLists.
    Priority: explicit paths  >  data/answers.txt (+ data/allowed.txt)  >  built-in sample.
    The guess list is always answers + extra allowed words (answers come first).
    """
    if use_sample:
        answers_path = None
    elif answers_path is None and DEFAULT_ANSWERS_PATH.exists():
        answers_path = DEFAULT_ANSWERS_PATH
        if guesses_path is None and DEFAULT_GUESSES_PATH.exists():
            guesses_path = DEFAULT_GUESSES_PATH
    if answers_path is None:
        answers = list(FALLBACK_WORDS)
        source = "built-in sample (157 words)"
    else:
        answers = load_word_file(answers_path)
        source = f"answers={answers_path}"
    extra: list[str] = []
    if guesses_path is not None and not use_sample:
        extra = load_word_file(guesses_path)
        source += f", guesses={guesses_path}"
    answer_set = set(answers)
    guesses = answers + [w for w in extra if w not in answer_set]
    if not answers:
        raise ValueError("Answer list is empty after cleaning.")
    return WordLists(tuple(answers), tuple(guesses), source)