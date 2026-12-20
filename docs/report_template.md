# <!--

FILE: data/README.md
OWNER: Rayyan Ahmad Butt (2025727)
PURPOSE: Where the word lists come from, their licences, and how to build them.
=============================================================================
-->

# Word lists

The program looks for two plain-text files here (one word per line):

| File          | Role                                                 | Required?                                             |
| ------------- | ---------------------------------------------------- | ----------------------------------------------------- |
| `answers.txt` | CSP domain: words that can be the hidden target      | optional (falls back to the built-in 157-word sample) |
| `allowed.txt` | extra legal guesses (answers are always allowed too) | optional                                              |

## Option A (clear licence, recommended): dwyl/english-words

- Source: https://github.com/dwyl/english-words (file `words_alpha.txt`)
- Licence: The Unlicense (public domain dedication); check `LICENSE.md` in the repo when you download it.

```bash
mkdir -p data/raw
curl -L -o data/raw/words_alpha.txt https://raw.githubusercontent.com/dwyl/english-words/master/words_alpha.txt
python main.py prepare-words data/raw/words_alpha.txt data/allowed.txt     # ~15,900 five-letter words
```

That list has many obscure words, so it makes a good **guess** list. For the **answer** list either
pick a common-word subset (state how you chose it in the report) or use Option B.

## Option B: original Wordle answer list (2,315 words)

Most Wordle papers and blog posts use the original game's 2,315-word answer list and its ~10,600 extra
allowed guesses, which are mirrored in many public GitHub repositories. These lists come from the game's
source code (Josh Wardle / The New York Times) and have **no clear open licence**. If you use them:
cite the exact URL and commit you downloaded, say in the report that they are used only for academic
benchmarking, and consider leaving them out of a public repo (add `data/answers.txt` to `.gitignore`).

## Built-in sample

If no files are present, `src/word_lists.py` uses a hand-picked 157-word sample containing several
hard families (\_IGHT, \_OUND, \_ATCH, SHA_E, \_ASTE, \_ILLS). Force it with `--sample`.
