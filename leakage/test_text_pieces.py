import pytest
from leakage.text_pieces import merge_chillu, text_to_pieces


def test_three_code_chillu_n():
    text = "\u0d05\u0d35\u0d28\u0d4d\u200d വന്നു."
    assert text_to_pieces(text) == {"ൻവന്", "വൻവ", "വന്നു", "അവൻ"}


def test_three_code_chillu_ll():
    text = "\u0d05\u0d35\u0d33\u0d4d\u200d"
    assert text_to_pieces(text) == {"അവൾ"}


def test_two_forms_of_vowel_sign_match():
    text1 = "\u0d15\u0d46\u0d3e" + "ടി മരം"
    text2 = "\u0d15\u0d4a" + "ടി മരം"
    assert text_to_pieces(text1) == text_to_pieces(text2)


def test_line_break_is_ignored():
    text = "അവൻ വന്നു\n"
    assert text_to_pieces(text) == {"ൻവന്", "വൻവ", "വന്നു", "അവൻ"}


def test_curly_quotes_are_ignored():
    text = "“അവൻ വന്നു”"
    assert text_to_pieces(text) == {"ൻവന്", "വൻവ", "വന്നു", "അവൻ"}


def test_two_letter_text_is_one_piece():
    text = "മഴ"
    assert text_to_pieces(text) == {"മഴ"}


def test_empty_text_has_no_pieces():
    text = ""
    assert text_to_pieces(text) == set()


def test_one_letter_text_is_one_piece():
    text = "ആ"
    assert text_to_pieces(text) == {"ആ"}


@pytest.mark.parametrize(
    "letter, chillu",
    [
        ("\u0d23", "\u0d7a"),
        ("\u0d28", "\u0d7b"),
        ("\u0d33", "\u0d7e"),
        ("\u0d30", "\u0d7c"),
        ("\u0d32", "\u0d7d"),
        ("\u0d15", "\u0d7f"),
    ],
)
def test_every_chillu_is_merged(letter, chillu):
    three_code = letter + "\u0d4d\u200d"
    assert merge_chillu(three_code) == chillu
