"""Tests for brick B1a. Run: pytest -q test_errors.py"""

import random

import pytest

from scorer.errors import count_errors, count_matches


# Exact values from the atoms
def test_atom2_substitution():
    al = [("naale", "naale"), ("vaikunneram", "vaikittu"), ("varum", None)]
    assert count_errors(al) == (1, 1, 0)


def test_atom3_deletion_with_s_decoy():
    al = [("naale", "naale"), ("raavile", None), ("pathu", "pathu"),
          ("manikku", "mani"), ("varum", "varum")]
    assert count_errors(al) == (1, 1, 0)


def test_atom4_insertions():
    al = [("pathu", "pathu"), ("manikku", "manikku"), (None, "thanne"),
          ("varum", "varum"), (None, "ennu")]
    assert count_errors(al) == (0, 0, 2)


def test_mixed_check():
    al = [("naale", "innu"), ("raavile", "raavile"), ("varum", None),
          (None, "thanne")]
    assert count_errors(al) == (1, 1, 1)
    assert count_matches(al) == 1


# Guaranteed truth: every ref word is a match, an S or a D;
# every hyp word is a match, an S or an I.
def test_word_count_identity_random():
    rng = random.Random(0)
    words = ["naale", "varum", "pathu", "manikku", "raavile", "innu"]
    for _ in range(200):
        al = []
        for _ in range(rng.randint(0, 12)):
            kind = rng.choice(["ref", "hyp", "both"])
            r = rng.choice(words) if kind in ("ref", "both") else None
            h = rng.choice(words) if kind in ("hyp", "both") else None
            al.append((r, h))
        s, d, i = count_errors(al)
        m = count_matches(al)
        n_ref = sum(r is not None for r, _ in al)
        n_hyp = sum(h is not None for _, h in al)
        assert m + s + d == n_ref
        assert m + s + i == n_hyp


# Bug catchers
def test_perfect_hypothesis_has_no_errors():  # a match is not a substitution
    al = [(w, w) for w in "naale raavile pathu manikku varum".split()]
    assert count_errors(al) == (0, 0, 0)


def test_empty_alignment():
    assert count_errors([]) == (0, 0, 0)


def test_order_is_s_d_i():  # catches returning (D, S, I) or (S, I, D)
    al = [("a", None), ("b", None), (None, "x"), ("c", "y"),
          ("d", "z"), ("e", "w")]
    assert count_errors(al) == (3, 2, 1)


def test_none_none_raises():
    with pytest.raises(ValueError):
        count_errors([("a", "a"), (None, None)])
