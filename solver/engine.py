"""
Python wrapper for the compiled C++17 optimal solver (solver.dll / libsolver.so),
with automatic move enrichment, strict solution verification, and pure-Python fallback.
"""
from __future__ import annotations

import ctypes
import os
import platform
import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

ROWS = 16
COLS = 10
MAX_MOVES = 80


@dataclass
class SolverMove:
    step_index: int                         # 1-based step number
    r1: int
    c1: int
    r2: int
    c2: int
    tiles: List[Tuple[int, int, int]]       # [(r, c, digit), ...] eliminated by this move
    score_gain: int                         # len(tiles)
    cumulative_score: int                   # total eliminated tiles so far (from initial board)

    @property
    def digits(self) -> List[int]:
        return [d for _, _, d in self.tiles]

    @property
    def formula_str(self) -> str:
        return "+".join(str(d) for d in self.digits) + "=10"


@dataclass
class SolveResult:
    moves: List[SolverMove]
    score_gain: int             # tiles eliminated from the given input board
    initial_cleared: int        # tiles already empty before solving (160 - remaining)
    projected_total: int        # initial_cleared + score_gain (final game score!)
    upper_bound: int            # theoretical ceiling (initial_cleared + max_clearable_remaining)
    elapsed_ms: float
    used_native: bool
    final_grid: np.ndarray      # remaining board after executing all moves

    @property
    def is_proven_optimal(self) -> bool:
        return self.projected_total >= self.upper_bound


def _load_native_lib() -> Optional[ctypes.CDLL]:
    here = os.path.dirname(os.path.abspath(__file__))
    if platform.system() == "Windows":
        candidates = [os.path.join(here, "solver.dll")]
    else:
        candidates = [os.path.join(here, "libsolver.so")]

    for path in candidates:
        if os.path.exists(path):
            try:
                lib = ctypes.CDLL(path)
                lib.solve_board.argtypes = [
                    ctypes.POINTER(ctypes.c_uint8),  # grid_in
                    ctypes.c_int,                    # time_limit_ms
                    ctypes.c_int,                    # num_threads
                    ctypes.POINTER(ctypes.c_uint8),  # out_moves
                    ctypes.POINTER(ctypes.c_int),    # out_num_moves
                    ctypes.POINTER(ctypes.c_int),    # out_upper_bound
                ]
                lib.solve_board.restype = ctypes.c_int
                return lib
            except OSError:
                continue
    return None


_NATIVE_LIB = _load_native_lib()


def compute_upper_bound_py(grid: np.ndarray) -> int:
    """Exact admissible upper bound matching C++ solver."""
    cnt = [0] * 10
    rem_tiles = 0
    rem_sum = 0
    for r in range(ROWS):
        for c in range(COLS):
            v = int(grid[r, c])
            if 1 <= v <= 9:
                cnt[v] += 1
                rem_tiles += 1
                rem_sum += v
    if rem_sum < 10 or rem_tiles < 2:
        return 0
    a1 = cnt[1]
    k9 = min(cnt[9], a1)
    a2 = (a1 - k9) + 2 * cnt[2]
    k8 = min(cnt[8], a2 // 2)
    a3 = (a2 - 2 * k8) + 3 * cnt[3]
    k7 = min(cnt[7], a3 // 3)
    a4 = (a3 - 3 * k7) + 4 * cnt[4]
    k6 = min(cnt[6], a4 // 4)
    unmatch_big = (cnt[9] - k9) + (cnt[8] - k8) + (cnt[7] - k7) + (cnt[6] - k6)
    if cnt[1] == 0:
        k8_e = min(cnt[8], cnt[2])
        k7_e = min(cnt[7], cnt[3])
        k6_e = min(cnt[6], cnt[4] + (cnt[2] - k8_e) // 2)
        unmatch_e = cnt[9] + (cnt[8] - k8_e) + (cnt[7] - k7_e) + (cnt[6] - k6_e)
        unmatch_big = max(unmatch_big, unmatch_e)
    min_rem = unmatch_big
    if min_rem == 0 and rem_sum % 10 != 0:
        rem = rem_sum % 10
        min_rem = 1 if cnt[rem] > 0 else 2
    return max(0, rem_tiles - min_rem)


def _solve_python_fallback(grid: np.ndarray, time_limit_ms: int) -> Tuple[List[Tuple[int, int, int, int]], int]:
    """Lightweight pure-Python beam fallback if native DLL is unavailable."""
    deadline = time.perf_counter() + time_limit_ms / 1000.0
    ub0 = compute_upper_bound_py(grid)

    def gen_moves(g):
        moves = []
        active_rows = [r for r in range(ROWS) if any(g[r])]
        for i, r1 in enumerate(active_rows):
            col_sum = [0] * COLS
            col_first = [-1] * COLS
            col_last = [-1] * COLS
            for j in range(i, len(active_rows)):
                r2 = active_rows[j]
                row = g[r2]
                for c in range(COLS):
                    v = row[c]
                    if v:
                        if col_first[c] == -1:
                            col_first[c] = r2
                        col_last[c] = r2
                        col_sum[c] += v
                l = 0
                cur = 0
                for r in range(COLS):
                    cs = col_sum[r]
                    if cs == 0:
                        continue
                    if cs > 10:
                        cur = 0
                        l = r + 1
                        continue
                    cur += cs
                    while cur > 10:
                        cur -= col_sum[l]
                        l += 1
                    while l <= r and col_sum[l] == 0:
                        l += 1
                    if cur == 10 and l <= r:
                        if any(col_first[c] == r1 for c in range(l, r + 1)) and any(
                            col_last[c] == r2 for c in range(l, r + 1)
                        ):
                            moves.append((r1, l, r2, r))
        return moves

    best_score = 0
    best_path: List[Tuple[int, int, int, int]] = []
    init_g = [list(map(int, row)) for row in grid]
    beam = [(0, init_g, [])]

    while beam and time.perf_counter() < deadline:
        next_cands = []
        seen = set()
        for cleared, g, path in beam:
            mvs = gen_moves(g)
            if not mvs:
                if cleared > best_score:
                    best_score = cleared
                    best_path = path
                continue
            for r1, c1, r2, c2 in mvs:
                ng = [row[:] for row in g]
                removed = 0
                for r in range(r1, r2 + 1):
                    for c in range(c1, c2 + 1):
                        if ng[r][c]:
                            ng[r][c] = 0
                            removed += 1
                key = tuple(tuple(row) for row in ng)
                if key in seen:
                    continue
                seen.add(key)
                nc = cleared + removed
                if nc > best_score:
                    best_score = nc
                    best_path = path + [(r1, c1, r2, c2)]
                ub = nc + compute_upper_bound_py(np.array(ng, dtype=np.int32))
                if ub <= best_score:
                    continue
                next_cands.append((ub * 100 + nc, nc, ng, path + [(r1, c1, r2, c2)]))
        next_cands.sort(key=lambda x: x[0], reverse=True)
        beam = [(nc, ng, p) for _, nc, ng, p in next_cands[:40]]

    return best_path, ub0


def verify_and_enrich_moves(
    initial_grid: np.ndarray,
    raw_moves: List[Tuple[int, int, int, int]],
) -> Tuple[List[SolverMove], int, np.ndarray]:
    """
    Strictly verify every move against the game rules (sum == 10, non-empty tiles)
    and return rich SolverMove objects plus final grid state.
    """
    board = np.array(initial_grid, dtype=np.int32, copy=True)
    initial_cleared = int((board == 0).sum())
    enriched: List[SolverMove] = []
    total_gain = 0

    for idx, (r1, c1, r2, c2) in enumerate(raw_moves, start=1):
        if not (0 <= r1 <= r2 < ROWS and 0 <= c1 <= c2 < COLS):
            raise ValueError(f"Move #{idx} out of bounds: {(r1, c1, r2, c2)}")
        tiles: List[Tuple[int, int, int]] = []
        s = 0
        for r in range(r1, r2 + 1):
            for c in range(c1, c2 + 1):
                v = int(board[r, c])
                if v > 0:
                    tiles.append((r, c, v))
                    s += v
        if s != 10 or len(tiles) < 2:
            raise ValueError(
                f"Invalid move #{idx} ({r1},{c1})->({r2},{c2}): sum={s}, tiles={tiles}"
            )
        # Tighten box just in case
        tr1 = min(r for r, _, _ in tiles)
        tc1 = min(c for _, c, _ in tiles)
        tr2 = max(r for r, _, _ in tiles)
        tc2 = max(c for _, c, _ in tiles)
        for r, c, _ in tiles:
            board[r, c] = 0
        total_gain += len(tiles)
        enriched.append(
            SolverMove(
                step_index=idx,
                r1=tr1,
                c1=tc1,
                r2=tr2,
                c2=tc2,
                tiles=tiles,
                score_gain=len(tiles),
                cumulative_score=initial_cleared + total_gain,
            )
        )
    return enriched, total_gain, board


def solve_board(
    grid: np.ndarray,
    time_limit_ms: int = 1500,
    num_threads: int = 0,
) -> SolveResult:
    """
    Solve the 16x10 '合了个十' board to maximize total eliminated tiles.

    Args:
        grid: shape (16, 10) array with values 0 (empty) or 1..9.
        time_limit_ms: search time budget in ms (500=fast, 1500=balanced, 4000=max).
        num_threads: worker threads (0 = auto up to 4).
    """
    arr = np.asarray(grid, dtype=np.uint8)
    if arr.shape != (ROWS, COLS):
        raise ValueError(f"Expected grid shape ({ROWS}, {COLS}), got {arr.shape}")

    initial_cleared = int((arr == 0).sum())
    t0 = time.perf_counter()

    if _NATIVE_LIB is not None:
        flat = np.ascontiguousarray(arr.reshape(-1), dtype=np.uint8)
        out_buf = (ctypes.c_uint8 * (4 * MAX_MOVES))()
        out_nm = ctypes.c_int(0)
        out_ub = ctypes.c_int(0)
        _NATIVE_LIB.solve_board(
            flat.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            int(time_limit_ms),
            int(num_threads),
            out_buf,
            ctypes.byref(out_nm),
            ctypes.byref(out_ub),
        )
        nm = out_nm.value
        raw_moves = [
            (int(out_buf[4 * i]), int(out_buf[4 * i + 1]), int(out_buf[4 * i + 2]), int(out_buf[4 * i + 3]))
            for i in range(nm)
        ]
        ub_rem = out_ub.value
        used_native = True
    else:
        raw_moves, ub_rem = _solve_python_fallback(arr, time_limit_ms)
        used_native = False

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    moves, gain, final_grid = verify_and_enrich_moves(arr, raw_moves)
    return SolveResult(
        moves=moves,
        score_gain=gain,
        initial_cleared=initial_cleared,
        projected_total=initial_cleared + gain,
        upper_bound=initial_cleared + ub_rem,
        elapsed_ms=elapsed_ms,
        used_native=used_native,
        final_grid=final_grid,
    )
