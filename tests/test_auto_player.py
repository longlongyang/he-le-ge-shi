"""
Comprehensive unit & closed-loop simulation tests for the human-paced AutoPlayerWorker.
Uses a virtual game board & mock MouseDriver so zero real mouse input is sent during tests.
"""
import math
import os
import random
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
from PyQt6.QtWidgets import QApplication

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from app.auto_player import (
    AutoPlayerWorker,
    compute_drag_endpoints,
    compute_move_timing,
    generate_human_path,
)
from solver import solve_board
from tests.test_solver import SCREENSHOT_BOARD
from vision.detector import BoardGrid, COLS, ROWS


class VirtualGameSim:
    """Simulates the 16x10 PC WeChat game canvas hit-testing drags in physical pixels."""

    def __init__(self, board: BoardGrid, grid: np.ndarray, miss_once_at_step: int = -1, hijack_at_move_tick: int = -1):
        self.board = board
        self.grid = grid.copy()
        self.cursor = (board.x0 - 40.0, board.y0 + 100.0)
        self.left_down_pos = None
        self.is_pressed = False
        self.focused = False
        self.drag_count = 0
        self.move_ticks = 0
        self.miss_once_at_step = miss_once_at_step
        self.missed_already = False
        self.hijack_at_move_tick = hijack_at_move_tick
        self.button_release_count = 0
        self.button_press_count = 0

    def get_cursor_pos(self):
        return (int(round(self.cursor[0])), int(round(self.cursor[1])))

    def focus_at(self, px: float, py: float) -> bool:
        self.focused = True
        return True

    def move_abs(self, px: float, py: float) -> bool:
        self.move_ticks += 1
        self.cursor = (px, py)
        # Optional test: simulate user grabbing the mouse mid-drag!
        if self.hijack_at_move_tick > 0 and self.move_ticks == self.hijack_at_move_tick:
            self.cursor = (px + 180.0, py - 90.0)
        return True

    def left_down(self) -> bool:
        self.is_pressed = True
        self.button_press_count += 1
        self.left_down_pos = self.cursor
        return True

    def left_up(self) -> bool:
        if not self.is_pressed:
            return True
        self.is_pressed = False
        self.button_release_count += 1
        if self.left_down_pos is not None:
            self._apply_drag(self.left_down_pos, self.cursor)
        self.left_down_pos = None
        return True

    def _apply_drag(self, p0, p1):
        self.drag_count += 1
        if self.miss_once_at_step == self.drag_count and not self.missed_already:
            # Simulate a transient missed drag on Attempt 1 (engine should auto-retry!)
            self.missed_already = True
            return

        x0, x1 = min(p0[0], p1[0]), max(p0[0], p1[0])
        y0, y1 = min(p0[1], p1[1]), max(p0[1], p1[1])
        # Realistic game rule: any baozi whose center falls inside [x0..x1] x [y0..y1] is selected
        selected = []
        s = 0
        for r in range(ROWS):
            for c in range(COLS):
                if self.grid[r, c] <= 0:
                    continue
                cx = self.board.x0 + (c + 0.5) * self.board.cell_w
                cy = self.board.y0 + (r + 0.5) * self.board.cell_h
                if x0 <= cx <= x1 and y0 <= cy <= y1:
                    selected.append((r, c))
                    s += int(self.grid[r, c])
        if s == 10 and len(selected) >= 2:
            for r, c in selected:
                self.grid[r, c] = 0

    def read_occ(self, _board: BoardGrid) -> np.ndarray:
        return self.grid > 0


def test_geometry_and_trajectories(board: BoardGrid, moves):
    rng = random.Random(42)
    cur = (board.x0 + 50.0, board.y0 + 50.0)

    for mv in moves:
        for attempt in (1, 2):
            (sx, sy), (ex, ey) = compute_drag_endpoints(board, mv, cur, rng, attempt=attempt)
            rx0, rx1 = min(sx, ex), max(sx, ex)
            ry0, ry1 = min(sy, ey), max(sy, ey)

            # Verify strictly inside [c1..c2+1] x [r1..r2+1] with >= 8% margin from adjacent cells
            box_l = board.x0 + mv.c1 * board.cell_w
            box_r = board.x0 + (mv.c2 + 1) * board.cell_w
            box_t = board.y0 + mv.r1 * board.cell_h
            box_b = board.y0 + (mv.r2 + 1) * board.cell_h
            assert rx0 >= box_l + 0.08 * board.cell_w, f"Left margin violated: {rx0} vs {box_l}"
            assert rx1 <= box_r - 0.08 * board.cell_w, f"Right margin violated: {rx1} vs {box_r}"
            assert ry0 >= box_t + 0.08 * board.cell_h, f"Top margin violated: {ry0} vs {box_t}"
            assert ry1 <= box_b - 0.08 * board.cell_h, f"Bot margin violated: {ry1} vs {box_b}"

            # Verify ALL target tile centers are enclosed, and ZERO outside cell centers are enclosed!
            for r in range(ROWS):
                for c in range(COLS):
                    cx = board.x0 + (c + 0.5) * board.cell_w
                    cy = board.y0 + (r + 0.5) * board.cell_h
                    inside = (rx0 <= cx <= rx1) and (ry0 <= cy <= ry1)
                    expected = (mv.r1 <= r <= mv.r2) and (mv.c1 <= c <= mv.c2)
                    assert inside == expected, (
                        f"Center hit mismatch at ({r},{c}) for move {(mv.r1,mv.c1,mv.r2,mv.c2)} attempt={attempt}"
                    )

            # Verify smooth Bezier path has >= 6 points and ends near endpoint
            pts = generate_human_path(sx, sy, ex, ey, 0.25, rng, is_drag=True)
            assert len(pts) >= 6
            assert math.hypot(pts[-1][0] - ex, pts[-1][1] - ey) < 1e-6
            cur = (ex, ey)
    print(f"[Geometry & Bezier] Verified {len(moves)} moves x 2 attempts = 100% safe & accurate!")


def test_time_budget_pacing(board: BoardGrid, moves):
    for target in (40.0, 65.0, 85.0, 100.0):
        rng = random.Random(int(target))
        elapsed = 0.0
        for i, mv in enumerate(moves):
            t = compute_move_timing(
                target_total_sec=target,
                elapsed_sec=elapsed,
                remaining_moves=len(moves) - i,
                move=mv,
                transit_px=140.0,
                drag_px=95.0,
                rng=rng,
            )
            elapsed += t.total_sec
        print(f"[Pacing] target={target:5.1f}s -> simulated total={elapsed:5.1f}s ({len(moves)} moves, avg={elapsed/len(moves):.2f}s/move)")
        # Must finish comfortably near target (within +/- 12% and well under 115s game limit)
        assert abs(elapsed - target) <= max(6.0, target * 0.12), f"Pacing off: {elapsed} vs {target}"


class VirtualClock:
    def __init__(self):
        self.t = 0.0

    def now(self) -> float:
        return self.t

    def sleep(self, dt: float) -> None:
        self.t += max(0.0, dt)


def test_closed_loop_full_run_and_retry(board: BoardGrid, moves, expected_score: int):
    # Inject a simulated missed drag on step 5 to verify closed-loop auto-retry!
    sim = VirtualGameSim(board, SCREENSHOT_BOARD, miss_once_at_step=5)
    vclock = VirtualClock()
    worker = AutoPlayerWorker(
        board=board,
        moves=moves,
        start_idx=0,
        target_total_sec=80.0,
        verify_enabled=True,
        driver=sim,
        occ_reader=sim.read_occ,
        sleep_fn=vclock.sleep,
        clock_fn=vclock.now,
        seed=2026,
    )
    done_info = []
    abort_info = []
    worker.finished_auto.connect(lambda cnt, dt: done_info.append((cnt, dt)))
    worker.aborted.connect(lambda msg, idx: abort_info.append((msg, idx)))

    worker.run()
    QApplication.processEvents()

    assert not abort_info, f"Unexpected abort: {abort_info}"
    assert len(done_info) == 1 and done_info[0][0] == len(moves)
    sim_sec = done_info[0][1]
    assert 70.0 <= sim_sec <= 92.0, f"Expected virtual elapsed ~80s, got {sim_sec:.2f}s"
    assert sim.missed_already, "Retry test did not trigger miss"
    assert sim.drag_count == len(moves) + 1, f"Expected {len(moves)+1} drags (with 1 retry), got {sim.drag_count}"
    assert sim.button_press_count == sim.button_release_count
    assert not sim.is_pressed
    actual_cleared = int((sim.grid == 0).sum())
    assert actual_cleared == expected_score, f"Virtual board cleared {actual_cleared} != {expected_score}"
    print(
        f"[Closed-Loop Full Run + Retry] All {len(moves)} moves executed in simulated {sim_sec:.1f}s "
        f"(target 80.0s), 1 miss auto-retried, score={actual_cleared}/160!"
    )


def test_mouse_takeover_failsafe(board: BoardGrid, moves):
    # Simulate user moving mouse away mid-drag on tick 25!
    sim = VirtualGameSim(board, SCREENSHOT_BOARD, hijack_at_move_tick=25)
    vclock = VirtualClock()
    worker = AutoPlayerWorker(
        board=board,
        moves=moves,
        start_idx=0,
        target_total_sec=80.0,
        verify_enabled=True,
        driver=sim,
        occ_reader=sim.read_occ,
        sleep_fn=vclock.sleep,
        clock_fn=vclock.now,
        seed=7,
    )
    abort_info = []
    worker.aborted.connect(lambda msg, idx: abort_info.append((msg, idx)))
    worker.run()
    QApplication.processEvents()

    assert len(abort_info) == 1, f"Expected mouse-takeover abort, got {abort_info}"
    assert "手动移动了鼠标" in abort_info[0][0]
    assert not sim.is_pressed, "Left mouse button MUST be released on abort!"
    assert sim.button_press_count == sim.button_release_count
    print(f"[Fail-Safe Takeover] Aborted immediately with clean mouse-up: {abort_info[0][0]}")


def main():
    _app = QApplication(sys.argv)
    board = BoardGrid(x0=520.0, y0=160.0, x1=900.0, y1=768.0, outer_box=(508, 148, 404, 632))
    res = solve_board(SCREENSHOT_BOARD, time_limit_ms=600)
    print(f"Solved board for auto-player test: {res.projected_total}/160 in {len(res.moves)} moves")

    test_geometry_and_trajectories(board, res.moves)
    test_time_budget_pacing(board, res.moves)
    test_closed_loop_full_run_and_retry(board, res.moves, res.projected_total)
    test_mouse_takeover_failsafe(board, res.moves)
    print("\nALL AUTO-PLAYER TESTS PASSED 100%!")


if __name__ == "__main__":
    main()
