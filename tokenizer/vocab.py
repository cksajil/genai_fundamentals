"""T1 Vocabulary and lookup: the two directions through a fixed token list."""

from typing import List

UNK = "[UNK]"


def build_vocab(pieces: List[str]) -> List[str]:
    """Build a vocabulary from training pieces.

    The returned list is the vocabulary: its index is the token id.
    UNK must be present exactly once. Duplicates in `pieces` collapse
    to a single entry. The order of the remaining entries is up to you,
    but it must be stable: the same input gives the same list.

    Args:
        pieces: pieces seen in the training corpus, possibly repeated.

    Returns:
        The vocabulary, a list of unique strings containing UNK.
    """
    pieces = list(set(pieces))
    pieces = [UNK] + pieces
    return pieces


def encode(pieces: List[str], vocab: List[str]) -> List[int]:
    """Turn pieces into token ids.

    A piece with no entry becomes the id of UNK. The output has exactly
    one id per input piece.

    Args:
        pieces: the pieces to encode.
        vocab: the vocabulary, as returned by build_vocab.

    Returns:
        One token id per piece.

    Raises:
        ValueError: if vocab does not contain UNK.
    """

    if UNK not in vocab:
        raise ValueError("UNK token not found in vocab")
    tokens = []
    for piece in pieces:
        if piece in vocab:
            tokens.append(vocab.index(piece))
        else:
            tokens.append(vocab.index(UNK))
    return tokens


def decode(ids: List[int], vocab: List[str]) -> List[str]:
    """Turn token ids back into pieces.

    Args:
        ids: token ids, each a valid index into vocab.
        vocab: the vocabulary used to encode.

    Returns:
        One piece per id.

    Raises:
        IndexError: if an id is not a valid index into vocab.
    """
    synth = []
    for id in ids:
        if vocab[id]:
            synth.append(vocab[id])
        else:
            raise ("IndexError")
    return synth
