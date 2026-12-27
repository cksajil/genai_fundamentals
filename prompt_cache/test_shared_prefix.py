import random

from prompt_cache.shared_prefix import shared_prefix_len


def test_orient_example():
    assert shared_prefix_len([5, 9, 2, 7, 4, 1], [5, 9, 2, 8, 4, 1]) == 3


def test_later_matches_do_not_count():
    # Bug catcher: counting every matching slot gives 6, not 4.
    a = [3, 8, 8, 1, 6, 2, 9]
    b = [3, 8, 8, 1, 4, 2, 9]
    assert shared_prefix_len(a, b) == 4


def test_first_token_differs():
    assert shared_prefix_len([1, 2, 3], [9, 2, 3]) == 0


def test_different_lengths():
    # Bug catcher: one list ends before any difference is found.
    assert shared_prefix_len([5, 9], [5, 9, 2, 7]) == 2
    assert shared_prefix_len([5, 9, 2, 7], [5, 9]) == 2


def test_empty_list():
    assert shared_prefix_len([], [5, 9]) == 0
    assert shared_prefix_len([], []) == 0


def test_same_prompt_shares_everything():
    # Guaranteed truth: a list shares its full length with itself.
    a = [4, 4, 0, 7]
    assert shared_prefix_len(a, a) == len(a)


def test_random_truths():
    # Guaranteed truths: order does not matter, the first n slots are equal,
    # and slot n is either different or past the end of one list.
    rng = random.Random(0)
    for _ in range(300):
        a = [rng.randint(0, 2) for _ in range(rng.randint(0, 8))]
        b = [rng.randint(0, 2) for _ in range(rng.randint(0, 8))]
        n = shared_prefix_len(a, b)
        assert n == shared_prefix_len(b, a)
        assert a[:n] == b[:n]
        assert n == min(len(a), len(b)) or a[n] != b[n]
