"""Brick B1a: count ASR error types from an alignment.

Capstone C (honest Malayalam ASR error) > R1 Scorer from scratch > B1a.
Reused by: B1b (the edit-distance backtrace produces an alignment and calls
count_errors), B2 WER and CER, B4 corpus WER, R3 bootstrap intervals.

An alignment is a list of pairs (ref_word, hyp_word):
    ("naale", "naale")        match
    ("naale", "innu")         substitution: both sides, different words
    ("varum", None)           deletion: ref word, nothing written
    (None, "thanne")          insertion: extra hyp word
(None, None) is not a valid pair.
"""

from __future__ import annotations

from typing import Optional

Pair = tuple[Optional[str], Optional[str]]


def count_errors(alignment: list[Pair]) -> tuple[int, int, int]:
    """Return (S, D, I) for an alignment.

    Example:
        count_errors([("naale", "innu"), ("raavile", "raavile"),
                      ("varum", None), (None, "thanne")]) == (1, 1, 1)
    Raises ValueError on a (None, None) pair.
    """
    Sub, Del, Ins = 0, 0, 0
    for ref, hyp in alignment:
        if ref is None and hyp is None:
            raise ValueError("Both reference and hypothesis are None")
        if ref and hyp is None:
            Del = Del + 1
        if hyp and ref is None:
            Ins = Ins + 1
        if hyp and ref and hyp != ref:
            Sub = Sub + 1
    return (Sub, Del, Ins)
    # TODO: for each (ref, hyp) pair:
    #         both None              -> raise ValueError
    #         ref present, hyp None  -> one kind of error
    #         ref None, hyp present  -> another kind
    #         both present           -> an error only if the words differ
    # TODO: return the three counters in the order S, D, I


def count_matches(alignment: list[Pair]) -> int:
    """Return how many pairs are exact matches (both present, same word).

    Example: count_matches([("a", "a"), ("b", "x"), ("c", None)]) == 1
    """
    # TODO: count pairs where both words are present and equal
    M = 0
    for ref, hyp in alignment:
        if ref == hyp:
            M = M + 1
    return M
