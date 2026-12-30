# genai_fundamentals

Small, tested building blocks for language and speech AI, designed and written from
scratch. One project at a time, each aimed at a real problem and a number that can be
checked.

## Current project: leakage audit for Malayalam test sets

**Problem.** If sentences in a test set also appear in the training set, with small
changes, the reported error of a model looks better than it really is. An exact match
search misses copies that differ only in spacing, punctuation or how a letter is encoded.

**Goal.** Report how many test sentences have a near-copy in the training set, compared
with what exact matching finds.

**How it works**

```text
sentence -> clean text -> 3-letter pieces -> compare the pieces -> leakage rate
```

| Block | What it does | Status |
| --- | --- | --- |
| Clean and cut | Turns a sentence into a set of 3-letter pieces | Done: `leakage/text_pieces.py` |
| Exact audit | Compares test sentences with training sentences | Next |
| Fast search | Finds likely copies with MinHash, without comparing every pair | Planned |

There is no leakage result yet. It will be added here once the exact audit has run on
real data.

## Example

```python
from leakage.text_pieces import text_to_pieces

text_to_pieces("അവൻ വന്നു.")
# {'അവൻ', 'വൻവ', 'ൻവന്', 'വന്നു'}
```

Spaces and punctuation are ignored, and different encodings of the same letter give the
same pieces.

## Run the tests

```bash
pip install pytest
python -m pytest -q
```

## Earlier work

Earlier exercises (speech front end, tokenizer lookup, causal mask, error counting and
prompt caching) are kept under the tag
[`archive-dec-2026`](https://github.com/cksajil/genai_fundamentals/tree/archive-dec-2026).

## Author

Sajil C K: [intuitivetutorial.com](https://intuitivetutorial.com) ·
[LinkedIn](https://linkedin.com/in/sajilck) · [GitHub](https://github.com/cksajil)
