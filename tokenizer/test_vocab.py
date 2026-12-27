import pytest

from tokenizer.vocab import UNK, build_vocab, decode, encode

TOY = [UNK, "a", "cute", "teddy bear", "is", "reading"]


def test_round_trip_is_identity():
    """Guaranteed truth: every piece in the vocabulary survives the round trip."""
    pieces = ["a", "cute", "teddy bear", "is", "reading"]
    assert decode(encode(pieces, TOY), TOY) == pieces


def test_ids_are_zero_based_positions():
    assert encode(["a", "cute", "is", "reading"], TOY) == [1, 2, 4, 5]
    assert decode([5, 4, 2], TOY) == ["reading", "is", "cute"]


def test_unknown_piece_becomes_unk_and_does_not_come_back():
    ids = encode(["a", "cute", "koala", "is", "reading"], TOY)
    assert ids == [1, 2, 0, 4, 5]
    assert decode(ids, TOY) == ["a", "cute", UNK, "is", "reading"]


def test_length_is_one_id_per_piece():
    pieces = ["a", "cute", "koala", "zebra"]
    assert len(encode(pieces, TOY)) == len(pieces)


def test_longer_entry_gives_a_shorter_sequence():
    merged = encode(["a", "cute", "teddy bear"], TOY)
    split_vocab = [UNK, "a", "cute", "teddy", "bear"]
    apart = encode(["a", "cute", "teddy", "bear"], split_vocab)
    assert len(apart) == len(merged) + 1


def test_unk_is_looked_up_by_name_not_hardcoded_to_zero():
    """Bug catcher: UNK is not at index 0 here."""
    shifted = ["a", "cute", UNK, "is"]
    assert encode(["a", "koala", "is"], shifted) == [0, 2, 3]


def test_empty_input_gives_empty_output():
    assert encode([], TOY) == []
    assert decode([], TOY) == []


def test_missing_unk_is_rejected():
    with pytest.raises(ValueError):
        encode(["a"], ["a", "cute"])


def test_build_vocab_is_unique_stable_and_contains_unk():
    v = build_vocab(["cute", "a", "cute", "is", "a"])
    assert len(v) == len(set(v))
    assert UNK in v
    assert v == build_vocab(["cute", "a", "cute", "is", "a"])
    assert set(v) == {UNK, "a", "cute", "is"}


def test_out_of_range_id_raises():
    with pytest.raises(IndexError):
        decode([99], TOY)
