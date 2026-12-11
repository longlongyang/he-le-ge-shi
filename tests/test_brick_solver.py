"""Rule checks independent of screen capture, game assets and native libraries."""

from collections import Counter
from random import Random

import pytest

from ylgy_brick.solver import COLS, EMPTY, ROWS, SIZE, Move, legal_moves, solve


def grid(entries):
    out = bytearray(SIZE)
    for index, value in entries.items():
        out[index] = value
    return bytes(out)


def test_straight_pairs_and_boundaries():
    assert legal_moves(grid({0: 1, 9: 1})) == [Move(0, 0, 9)]
    assert legal_moves(grid({9: 1, 139: 1})) == [Move(9, 9, 139)]
    assert not legal_moves(grid({0: 1, 4: 2, 9: 1}))
    assert all(m.slide for m in legal_moves(grid({9: 1, 10: 1})))
    assert solve(EMPTY) == []
    with pytest.raises(ValueError):
        solve(b"short")


@pytest.mark.parametrize("step,side", [(1, 10), (-1, -10), (10, -1), (-10, 1)])
def test_push_overlapping_run_in_each_direction(step, side):
    i = 65 if step == -1 else 64
    target = i + 2 * step + 3 * side
    state = grid({i: 1, i + step: 2, i + 2 * step: 3, i + 3 * step: 4, target: 1})
    move = Move(i, i + 2 * step, target, 3)
    assert move in legal_moves(state)
    assert move.apply(state) == grid({i + 3 * step: 2, i + 4 * step: 3, i + 5 * step: 4})


def test_no_wrapping_jumping_or_pushing_across_a_gap():
    # A full row cannot move right, even if the next row starts with spaces.
    assert not any(m.source == 8 and m.landing == 9 for m in legal_moves(grid({8: 1, 9: 2, 29: 1})))
    # A separated group is stationary.
    assert not any(m.source == 0 and m.landing == 2 for m in legal_moves(grid({0: 1, 1: 3, 3: 4, 12: 1})))
    # Another icon blocks sight from the proposed landing cell.
    assert not any(m.source == 0 for m in legal_moves(grid({0: 1, 12: 3, 22: 1})) if m.landing == 2)


def test_multiple_matches_are_explicit():
    moves = legal_moves(grid({0: 1, 1: 1, 10: 1, 11: 1}))
    assert all(m.choose for m in moves if not m.slide)
    moves = legal_moves(grid({10: 1, 2: 1, 22: 1}))
    assert {m.target for m in moves if m.source == 10 and m.landing == 12 and m.choose} == {2, 22}


def validate(state, move):
    """Replay a drag by one cell at a time, independent of Move.apply and RAYS."""
    a = [list(state[r * COLS : (r + 1) * COLS]) for r in range(ROWS)]
    r, c = divmod(move.source, COLS)
    y, x = divmod(move.landing, COLS)
    ty, tx = divmod(move.target, COLS)
    assert a[r][c] and a[r][c] == a[ty][tx]
    if move.slide:
        assert (r == y) != (c == x)
        dr, dc = (y > r) - (y < r), (x > c) - (x < c)
        assert (ty == y) if dr else (tx == x)
        while (r, c) != (y, x):
            for k in range(move.pushed, -1, -1):
                row, col = r + k * dr, c + k * dc
                assert 0 <= row + dr < ROWS and 0 <= col + dc < COLS
                assert a[row][col] and not a[row + dr][col + dc]
                a[row + dr][col + dc], a[row][col] = a[row][col], 0
            r, c = r + dr, c + dc

    assert (r == ty) != (c == tx)
    assert all(a[j][c] == 0 for j in range(min(r, ty) + 1, max(r, ty)))
    assert all(a[r][j] == 0 for j in range(min(c, tx) + 1, max(c, tx)))
    a[r][c] = a[ty][tx] = 0
    return bytes(v for row in a for v in row)


def test_random_replay_and_budget():
    rng = Random(2026)
    for length in (140, 110, 80, 40, 20, 4):
        pieces = [i % 35 + 1 for i in range(length // 2)] * 2 + [0] * (SIZE - length)
        rng.shuffle(pieces)
        state = bytes(pieces)
        for m in legal_moves(state):
            assert m.apply(state) == validate(state, m)
        for m in solve(state, budget_ms=80):
            expected = validate(state, m)
            assert m.apply(state) == expected
            assert Counter(state)[0] + 2 == Counter(expected)[0]
            state = expected

    full = bytes(i // 2 + 1 for i in range(SIZE))
    assert len(solve(full, budget_ms=1500)) == 70
    assert len(solve(full, budget_ms=0)) == 1
    assert not solve(bytes(range(1, SIZE + 1)))
