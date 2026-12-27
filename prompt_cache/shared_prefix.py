"""P1a Shared prefix: how many tokens two prompts share from the start."""

from collections.abc import Sequence


def shared_prefix_len(a: Sequence[int], b: Sequence[int]) -> int:
    """Return the length of the longest prefix that both token lists have.

    Compare slot by slot from slot 0 and stop at the first difference.

    Example:
        a = [5, 9, 2, 7, 4, 1]
        b = [5, 9, 2, 8, 4, 1]
        result = 3
    """
    X = len(a)
    Y = len(b)
    N = min([X, Y])
    result = 0
    for i in range(N):
        if a[i] == b[i]:
            result += 1
        else:
            break

    # TODO 1: decide how many slots can be compared (the lists may differ in length)
    # TODO 2: walk from slot 0 and stop at the first difference
    # TODO 3: return the number of matching slots
    return result
