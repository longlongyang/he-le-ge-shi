"""Slide-and-pair rules. A board is an immutable row-major byte string, 0 = empty."""

from __future__ import annotations

from dataclasses import dataclass
from random import Random
from time import perf_counter

ROWS, COLS = 14, 10
SIZE = ROWS * COLS
EMPTY = bytes(SIZE)


def _rays(i: int) -> tuple[range, ...]:
    col = i % COLS
    return (
        range(i - 1, i - col - 1, -1),
        range(i + 1, i - col + COLS),
        range(i - COLS, -1, -COLS),
        range(i + COLS, SIZE, COLS),
    )


RAYS = tuple(_rays(i) for i in range(SIZE))


@dataclass(frozen=True, slots=True)
class Move:
    source: int
    landing: int
    target: int
    pushed: int = 0
    choose: bool = False  # More than one matching tile in view after the gesture.

    @property
    def slide(self) -> bool:
        return self.source != self.landing

    def apply(self, board: bytes) -> bytes:
        """Apply a move generated for this board. Read from the original on overlapping pushes."""
        out = bytearray(board)
        if self.pushed:
            delta = self.landing - self.source
            step = 1 if abs(delta) < COLS else COLS
            if delta < 0:
                step = -step
            run = range(self.source + step, self.source + (self.pushed + 1) * step, step)
            for i in run:
                out[i] = 0
            for i in run:
                out[i + delta] = board[i]
        out[self.source] = out[self.target] = 0
        return bytes(out)

    def describe(self) -> str:
        def cell(i: int) -> str:
            return f"{i // COLS + 1}行{i % COLS + 1}列"

        if not self.slide:
            return f"直消  {cell(self.source)} ↔ {cell(self.target)}"
        delta = self.landing - self.source
        direction = ("右" if delta > 0 else "左") if abs(delta) < COLS else ("下" if delta > 0 else "上")
        steps = abs(delta) if abs(delta) < COLS else abs(delta) // COLS
        return f"{cell(self.source)} 向{direction}拖 {steps} 格，配对 {cell(self.target)}"


def legal_moves(board: bytes) -> list[Move]:
    """Enumerate direct pairs and slides, never skipping a blocker or wrapping a row."""
    if len(board) != SIZE:
        raise ValueError(f"棋盘需要 {ROWS} 行 × {COLS} 列")

    # For a horizontal slide only the vertical sight lines matter, and vice versa.
    # Those sight lines are unaffected by shifting the contiguous run.
    visible = []
    for rays in RAYS:
        neighbors = []
        for ray in rays:
            for j in ray:
                if board[j]:
                    neighbors.append(j)
                    break
            else:
                neighbors.append(-1)
        visible.append(neighbors)

    direct = {}
    slides = []
    for i, kind in enumerate(board):
        if not kind:
            continue
        matches = [j for j in visible[i] if j >= 0 and board[j] == kind]
        for j in matches:
            # Prefer the endpoint where one click identifies a unique partner.
            key = (min(i, j), max(i, j))
            if key not in direct or direct[key].choose:
                direct[key] = Move(i, i, j, choose=len(matches) > 1)

        for axis, ray in enumerate(RAYS[i]):
            pushed = 0
            while pushed < len(ray) and board[ray[pushed]]:
                pushed += 1
            for distance in range(len(ray) - pushed):
                if board[ray[pushed + distance]]:
                    break
                landing = ray[distance]
                a, b = visible[landing][2:] if axis < 2 else visible[landing][:2]
                hit_a = a >= 0 and board[a] == kind
                hit_b = b >= 0 and board[b] == kind
                if hit_a:
                    slides.append(Move(i, landing, a, pushed, hit_b))
                if hit_b:
                    slides.append(Move(i, landing, b, pushed, hit_a))

    def priority(m: Move):
        delta = abs(m.source - m.landing)
        return m.choose, m.slide, m.pushed, delta if delta < COLS else delta // COLS

    return sorted([*direct.values(), *slides], key=priority)


def solve(board: bytes, budget_ms: int = 180) -> list[Move]:
    """Depth-first search with dead-state caching and a playable prefix on timeout."""
    deadline = perf_counter() + budget_ms / 1000
    dead: set[bytes] = set()
    rng = Random(board)
    path: list[Move] = []
    best: list[Move] = []

    def visit(state: bytes) -> bool:
        nonlocal best
        if len(path) > len(best):
            best = path.copy()
        if state == EMPTY:
            return True
        if state in dead or (path and perf_counter() >= deadline):
            return False
        options = legal_moves(state)
        if attempt:
            # Try a different opening on each restart. Preserve unambiguous
            # gestures and alternate between click-first and mixed ordering.
            options.sort(key=lambda m: (m.choose, m.slide if attempt % 2 else False, rng.random()))
        for move in options:
            path.append(move)
            if visit(move.apply(state)):
                return True
            path.pop()
            if len(dead) >= cutoff or perf_counter() >= deadline:
                return False
        # Only fully explored failures are safe to reuse on another attempt.
        dead.add(state)
        return False

    # Avoid spending the full budget permuting a single blocked endgame.
    attempt = 0
    while True:
        cutoff = len(dead) + 48
        if visit(board) or board in dead or perf_counter() >= deadline:
            return best
        attempt += 1
