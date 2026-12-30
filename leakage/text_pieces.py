"""Turn a Malayalam sentence into a set of 3-letter pieces."""

import unicodedata


def letter_groups(items: list[str], n: int = 3) -> set[str]:
    """Return the set of overlapping groups of n letters."""
    n_items = len(items)
    if n_items == 0:
        return set()
    elif n_items < n:
        return {"".join(items)}
    else:
        n_outs = n_items - n + 1
        groups = []
        for i in range(n_outs):
            groups.append("".join(items[i : i + n]))
        return set(groups)


def merge_chillu(text: str) -> str:
    """Replace each three-code chillu with its single code."""
    chill_forms = [
        ["\u0d23", "\u0d7a"],
        ["\u0d28", "\u0d7b"],
        ["\u0d33", "\u0d7e"],
        ["\u0d30", "\u0d7c"],
        ["\u0d32", "\u0d7d"],
        ["\u0d15", "\u0d7f"],
    ]
    for letter, chillu in chill_forms:
        text = text.replace(letter + "\u0d4d\u200d", chillu)
    return text


def clean_text(text: str) -> str:
    """Return the text with one standard spelling and only letters, signs and digits."""
    text = unicodedata.normalize("NFC", text)
    # Must run before the filter below, which removes the invisible joiner
    # that marks a three-code chillu.
    text = merge_chillu(text)
    keep_list = ["L", "M", "N"]
    kept = ""
    for c in text:
        cat = unicodedata.category(c)
        if cat[0] in keep_list:
            kept += c
    return kept


def split_letters(text: str) -> list[str]:
    """Split text into visible letters, each sign joined to the letter before it."""
    clusters = []
    for c in text:
        cat = unicodedata.category(c)
        if clusters and cat in ("Mn", "Mc"):
            clusters[-1] += c
        else:
            clusters.append(c)
    return clusters


def text_to_pieces(text: str) -> set[str]:
    """Return the set of overlapping 3-letter pieces of a sentence.

    The aim is to compare what is said, not how it is written, so spaces,
    punctuation and different codes for the same letter make no difference.
    Digits are kept as they are: "5" and "അഞ്ച്" still count as different.

    A letter is what the eye sees: a base letter with its signs.

    A text with 1 or 2 letters gives one piece, so that two identical short
    texts can still match. A text with no letters gives an empty set, so that
    empty rows do not look like copies of each other.
    """
    clean_chars = clean_text(text)
    split_chars = split_letters(clean_chars)
    return letter_groups(split_chars)
