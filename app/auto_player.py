"""
Human-paced closed-loop auto-elimination engine for '合了个十'.

Design principles:
  1. Natural human-like speed & kinematics:
     - Dynamic time-budget pacing so all moves finish smoothly inside the game's
       countdown timer (e.g., 65s-105s) instead of robotic instant clicking.
     - Minimum-jerk cubic Bezier mouse trajectories (zero velocity/accel at endpoints)
       with subtle organic curvature and Fitts's Law distance-dependent duration.
     - Complexity-aware thinking pauses (faster on obvious adjacent pairs, slightly
       longer on multi-tile or wide cross-board combinations).
  2. Closed-loop visual verification:
     - Checks live board occupancy after every drag to confirm elimination.
     - Automatically retries once with slightly wider cell margins if a drag misses.
     - Automatically halts if the game ends, a popup covers the board, or 2 moves fail.
  3. Ironclad user fail-safes:
     - Instant abort via F9 hotkey, manual mouse movement takeover (>48px drift),
       or top-left screen corner (0, 0).
     - Always releases left mouse button in a finally block.
"""
from __future__ import annotations

import math
import random
import threading
import time
from dataclasses import dataclass
from typing import Callable, List, Optional, Protocol, Tuple

import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal

from solver.engine import SolverMove
from vision import BoardGrid, get_occupancy_mask_fast

from .win32_utils import (
    capture_region_bgr,
    focus_window_at,
    get_cursor_pos,
    get_virtual_screen_rect,
    mouse_left_down,
    mouse_left_up,
    mouse_move_abs,
)


class MouseDriver(Protocol):
    def get_cursor_pos(self) -> Tuple[int, int]: ...
    def move_abs(self, px: float, py: float) -> bool: ...
    def left_down(self) -> bool: ...
    def left_up(self) -> bool: ...
    def focus_at(self, px: float, py: float) -> bool: ...


class Win32MouseDriver:
    """Real Windows SendInput hardware-level mouse driver."""

    def __init__(self):
        self._vrect = get_virtual_screen_rect()

    def get_cursor_pos(self) -> Tuple[int, int]:
        return get_cursor_pos()

    def move_abs(self, px: float, py: float) -> bool:
        return mouse_move_abs(px, py, self._vrect)

    def left_down(self) -> bool:
        return mouse_left_down()

    def left_up(self) -> bool:
        return mouse_left_up()

    def focus_at(self, px: float, py: float) -> bool:
        return focus_window_at(px, py)


@dataclass
class MoveTiming:
    think_sec: float
    transit_sec: float
    press_hold_sec: float
    drag_sec: float
    release_hold_sec: float
    verify_wait_sec: float

    @property
    def total_sec(self) -> float:
        return (
            self.think_sec
            + self.transit_sec
            + self.press_hold_sec
            + self.drag_sec
            + self.release_hold_sec
            + self.verify_wait_sec
        )


def minimum_jerk(u: float) -> float:
    """Smooth biological ease-in-out profile s(u) = 10u^3 - 15u^4 + 6u^5."""
    u = max(0.0, min(1.0, u))
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


def generate_human_path(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    duration_sec: float,
    rng: random.Random,
    is_drag: bool = False,
    hz: float = 75.0,
) -> List[Tuple[float, float, float]]:
    """
    Generate a smooth minimum-jerk cubic Bezier trajectory from (x0, y0) to (x1, y1).
    Returns list of (x, y, dt_sec) waypoints.
    """
    dist = math.hypot(x1 - x0, y1 - y0)
    n_steps = max(6, int(round(duration_sec * hz)))
    if dist < 2.0:
        return [(x1, y1, max(0.01, duration_sec))]

    dx, dy = x1 - x0, y1 - y0
    # Unit perpendicular vector for gentle human hand arc
    nx, ny = -dy / dist, dx / dist

    max_arc = (min(10.0, dist * 0.05) if is_drag else min(28.0, dist * 0.11))
    arc_sign = rng.choice((-1.0, 1.0))
    arc1 = arc_sign * rng.uniform(0.25, 1.0) * max_arc
    arc2 = arc_sign * rng.uniform(0.10, 0.85) * max_arc

    c1x = x0 + dx * rng.uniform(0.26, 0.38) + nx * arc1
    c1y = y0 + dy * rng.uniform(0.26, 0.38) + ny * arc1
    c2x = x0 + dx * rng.uniform(0.62, 0.76) + nx * arc2
    c2y = y0 + dy * rng.uniform(0.62, 0.76) + ny * arc2

    dt = duration_sec / n_steps
    waypoints: List[Tuple[float, float, float]] = []
    for i in range(1, n_steps + 1):
        u = i / float(n_steps)
        s = minimum_jerk(u)
        inv = 1.0 - s
        bx = (
            inv * inv * inv * x0
            + 3.0 * inv * inv * s * c1x
            + 3.0 * inv * s * s * c2x
            + s * s * s * x1
        )
        by = (
            inv * inv * inv * y0
            + 3.0 * inv * inv * s * c1y
            + 3.0 * inv * s * s * c2y
            + s * s * s * y1
        )
        # Subtle micro hand tremor mid-flight, exact on final endpoint
        if i < n_steps:
            jitter = 0.35 if is_drag else 0.55
            bx += rng.gauss(0.0, jitter)
            by += rng.gauss(0.0, jitter)
        waypoints.append((bx, by, dt))
    return waypoints


def compute_drag_endpoints(
    board: BoardGrid,
    move: SolverMove,
    cur_pos: Tuple[float, float],
    rng: random.Random,
    attempt: int = 1,
) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """
    Compute safe physical screen drag start/end points strictly inside the target
    rectangle [r1..r2] x [c1..c2] so adjacent tiles are NEVER accidentally selected.

    Attempt 1 uses 18%~25% cell-edge inset (safe buffer + covers centers cleanly).
    Attempt 2 (retry) widens slightly to 9%~13% inset (covers ~80% of corner cells).
    """
    cw = board.cell_w
    ch = board.cell_h

    if attempt <= 1:
        m_lo, m_hi = 0.18, 0.25
    else:
        m_lo, m_hi = 0.09, 0.13

    left = board.x0 + (move.c1 + rng.uniform(m_lo, m_hi)) * cw
    right = board.x0 + (move.c2 + 1.0 - rng.uniform(m_lo, m_hi)) * cw
    top = board.y0 + (move.r1 + rng.uniform(m_lo, m_hi)) * ch
    bottom = board.y0 + (move.r2 + 1.0 - rng.uniform(m_lo, m_hi)) * ch

    # Ensure strictly ordered even on tiny windows
    if right <= left + 2.0:
        cx = board.x0 + (move.c1 + move.c2 + 1.0) * 0.5 * cw
        left, right = cx - 0.25 * cw, cx + 0.25 * cw
    if bottom <= top + 2.0:
        cy = board.y0 + (move.r1 + move.r2 + 1.0) * 0.5 * ch
        top, bottom = cy - 0.25 * ch, cy + 0.25 * ch

    # 4 valid opposite-corner drag pairs
    pairs = [
        ((left, top), (right, bottom)),  # TL -> BR (most natural)
        ((right, top), (left, bottom)),  # TR -> BL
        ((left, bottom), (right, top)),  # BL -> TR
        ((right, bottom), (left, top)),  # BR -> TL
    ]

    if attempt > 1:
        # On retry, always use crisp canonical TL -> BR
        return pairs[0]

    # Pick natural corner: prefer TL->BR or whichever corner is closest to cursor
    roll = rng.random()
    if roll < 0.58:
        return pairs[0]
    if roll < 0.88:
        # Pick the starting corner closest to current cursor (natural & efficient!)
        return min(pairs, key=lambda p: math.hypot(p[0][0] - cur_pos[0], p[0][1] - cur_pos[1]))
    return rng.choice(pairs)


def compute_move_timing(
    target_total_sec: float,
    elapsed_sec: float,
    remaining_moves: int,
    move: SolverMove,
    transit_px: float,
    drag_px: float,
    rng: random.Random,
) -> MoveTiming:
    """
    Self-correcting human timing generator:
    Dynamically paces each move so the full sequence finishes naturally inside
    `target_total_sec`, with organic variance based on move complexity & Fitts's Law.
    """
    rem_moves = max(1, remaining_moves)
    rem_budget = target_total_sec - elapsed_sec
    avg_slot = rem_budget / float(rem_moves)

    # Clamp average slot to sensible human bounds:
    # never slower than 2.4s/move, never faster than 0.42s/move (unless behind schedule)
    if rem_budget <= rem_moves * 0.55:
        avg_slot = max(0.38, min(0.55, avg_slot))
    else:
        avg_slot = max(0.48, min(2.35, avg_slot))

    # Complexity factor: adjacent 2-tile pairs are spotted quicker than 4-tile or wide spans
    area = (move.r2 - move.r1 + 1) * (move.c2 - move.c1 + 1)
    if move.score_gain == 2 and area <= 2:
        cmul = 0.84
    elif move.score_gain >= 4 or area >= 9:
        cmul = 1.20
    elif area >= 5:
        cmul = 1.08
    else:
        cmul = 0.98

    # Natural human jitter (occasional slight hesitation when scanning)
    jitter = max(0.68, min(1.42, rng.gauss(1.0, 0.16)))
    slot = max(0.38, avg_slot * cmul * jitter)

    # Fixed small motor holds & animation settle time
    press_hold = rng.uniform(0.038, 0.082)
    release_hold = rng.uniform(0.032, 0.072)
    verify_wait = rng.uniform(0.145, 0.215) if avg_slot >= 0.70 else rng.uniform(0.115, 0.165)

    # Fitts's Law transit & drag times
    fitts_transit = 0.095 + 0.055 * math.log2(1.0 + max(1.0, transit_px) / 36.0)
    fitts_drag = 0.125 + 0.065 * math.log2(1.0 + max(1.0, drag_px) / 32.0)

    # Scale movement & thinking smoothly to fit the slot
    overhead = press_hold + release_hold + verify_wait
    avail = max(0.16, slot - overhead)

    raw_move = fitts_transit + fitts_drag
    if raw_move > avail * 0.78:
        scale = (avail * 0.78) / raw_move
        transit_sec = max(0.065, fitts_transit * scale)
        drag_sec = max(0.085, fitts_drag * scale)
    else:
        # Slightly relax motion speed when pace is leisurely
        relax = min(1.30, max(0.85, avg_slot / 1.15))
        transit_sec = min(0.46, fitts_transit * relax * rng.uniform(0.90, 1.12))
        drag_sec = min(0.52, fitts_drag * relax * rng.uniform(0.90, 1.12))

    think_sec = max(0.03, slot - overhead - transit_sec - drag_sec)

    return MoveTiming(
        think_sec=think_sec,
        transit_sec=transit_sec,
        press_hold_sec=press_hold,
        drag_sec=drag_sec,
        release_hold_sec=release_hold,
        verify_wait_sec=verify_wait,
    )


def default_board_occ_reader(board: BoardGrid) -> Optional[np.ndarray]:
    """Capture only the board region and return fast 16x10 occupancy mask."""
    bx = int(round(board.x0))
    by = int(round(board.y0))
    bw = int(round(board.width))
    bh = int(round(board.height))
    img = capture_region_bgr(bx, by, bw, bh)
    if img is None:
        return None
    local_grid = BoardGrid(
        x0=board.x0 - bx,
        y0=board.y0 - by,
        x1=board.x1 - bx,
        y1=board.y1 - by,
        outer_box=(0, 0, bw, bh),
    )
    return get_occupancy_mask_fast(img, local_grid)


class AutoPlayerWorker(QThread):
    """
    Background worker executing planned moves with human-like trajectories,
    dynamic time-budget pacing, closed-loop visual verification, and instant fail-safes.
    """

    step_started = pyqtSignal(int)          # 0-based index of move starting now
    step_completed = pyqtSignal(int)        # 0-based index of move confirmed eliminated
    status_changed = pyqtSignal(str)
    finished_auto = pyqtSignal(int, float)  # (completed_steps, elapsed_sec)
    aborted = pyqtSignal(str, int)          # (reason, next_step_index)

    TAKEOVER_THRESHOLD_PX = 48.0

    def __init__(
        self,
        board: BoardGrid,
        moves: List[SolverMove],
        start_idx: int = 0,
        target_total_sec: float = 80.0,
        verify_enabled: bool = True,
        driver: Optional[MouseDriver] = None,
        occ_reader: Optional[Callable[[BoardGrid], Optional[np.ndarray]]] = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.perf_counter,
        seed: Optional[int] = None,
        parent=None,
    ):
        super().__init__(parent)
        self._board = board
        self._moves = list(moves)
        self._start_idx = max(0, min(start_idx, len(self._moves)))
        self._target_total_sec = max(12.0, float(target_total_sec))
        self._verify_enabled = verify_enabled
        self._driver: MouseDriver = driver if driver is not None else Win32MouseDriver()
        self._occ_reader = occ_reader if occ_reader is not None else default_board_occ_reader
        self._sleep = sleep_fn
        self._clock = clock_fn
        self._rng = random.Random(seed)

        self._stop_event = threading.Event()
        self._last_cmd_pos: Optional[Tuple[float, float]] = None
        self._abort_reason: Optional[str] = None

    def request_stop(self, reason: str = "用户手动停止自动消除") -> None:
        if self._abort_reason is None:
            self._abort_reason = reason
        self._stop_event.set()

    def _check_failsafe(self, check_takeover: bool = True) -> bool:
        """Return False if automation must abort immediately."""
        if self._stop_event.is_set():
            return False
        cx, cy = self._driver.get_cursor_pos()
        # Corner fail-safe
        if cx <= 3 and cy <= 3:
            self._abort_reason = "触发左上角紧急停止"
            self._stop_event.set()
            return False
        # Manual mouse takeover detection
        if check_takeover and self._last_cmd_pos is not None:
            ex, ey = self._last_cmd_pos
            if math.hypot(cx - ex, cy - ey) > self.TAKEOVER_THRESHOLD_PX:
                self._abort_reason = "检测到你手动移动了鼠标，已立即交还控制权并停止"
                self._stop_event.set()
                return False
        return True

    def _interruptible_sleep(self, sec: float, check_takeover: bool = True) -> bool:
        """Sleep in short slices while checking abort & mouse-takeover fail-safes."""
        if sec <= 0.0:
            return self._check_failsafe(check_takeover=check_takeover)
        end_t = self._clock() + sec
        while True:
            if not self._check_failsafe(check_takeover=check_takeover):
                return False
            rem = end_t - self._clock()
            if rem <= 0.0:
                return True
            self._sleep(min(0.020, rem))

    def _move_smooth(
        self,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        duration_sec: float,
        is_drag: bool,
    ) -> bool:
        waypoints = generate_human_path(x0, y0, x1, y1, duration_sec, self._rng, is_drag=is_drag)
        for wx, wy, dt in waypoints:
            if not self._check_failsafe(check_takeover=True):
                return False
            self._driver.move_abs(wx, wy)
            self._last_cmd_pos = (wx, wy)
            if dt > 0.0:
                self._sleep(dt)
        return self._check_failsafe(check_takeover=True)

    def _tiles_cleared(self, move: SolverMove) -> Optional[bool]:
        """Return True if all tiles of `move` are now gone, False if still there, None if unreadable."""
        occ = self._occ_reader(self._board)
        if occ is None:
            return None
        return all(not bool(occ[tr, tc]) for tr, tc, _ in move.tiles)

    def _execute_drag(
        self,
        move: SolverMove,
        timing: MoveTiming,
        attempt: int,
    ) -> bool:
        cur_x, cur_y = self._driver.get_cursor_pos()
        (sx, sy), (ex, ey) = compute_drag_endpoints(
            self._board, move, (float(cur_x), float(cur_y)), self._rng, attempt=attempt
        )

        # 1. Smoothly transit to start corner
        if not self._move_smooth(float(cur_x), float(cur_y), sx, sy, timing.transit_sec, is_drag=False):
            return False

        # 2. Press down -> brief hold -> smooth drag -> brief settle -> release
        left_held = False
        try:
            self._driver.left_down()
            left_held = True
            if not self._interruptible_sleep(timing.press_hold_sec, check_takeover=True):
                return False

            if not self._move_smooth(sx, sy, ex, ey, timing.drag_sec, is_drag=True):
                return False

            if not self._interruptible_sleep(timing.release_hold_sec, check_takeover=True):
                return False
        finally:
            if left_held:
                self._driver.left_up()

        return True

    def run(self) -> None:
        total_moves = len(self._moves)
        if self._start_idx >= total_moves:
            self.finished_auto.emit(0, 0.0)
            return

        t_start = self._clock()
        completed = 0
        idx = self._start_idx

        # Scale time budget proportionally if resuming mid-way through a solved sequence
        initial_rem = max(1, total_moves - self._start_idx)
        effective_target_sec = max(
            initial_rem * 0.48,
            self._target_total_sec * (initial_rem / float(max(1, total_moves))),
        )

        # Gently focus the game window underneath the board center before Step 1
        center_x = (self._board.x0 + self._board.x1) * 0.5
        center_y = (self._board.y0 + self._board.y1) * 0.5
        self._driver.focus_at(center_x, center_y)
        self.status_changed.emit(
            f"自动消除启动（剩余 {initial_rem} 步，预计约 {int(round(effective_target_sec))} 秒吃完）· F9 或晃动鼠标急停"
        )
        if not self._interruptible_sleep(0.18, check_takeover=False):
            self.aborted.emit(self._abort_reason or "已取消", idx)
            return

        # Seed takeover reference from current cursor
        cx, cy = self._driver.get_cursor_pos()
        self._last_cmd_pos = (float(cx), float(cy))

        while idx < total_moves:
            if not self._check_failsafe(check_takeover=True):
                self.aborted.emit(self._abort_reason or "已停止", idx)
                return

            mv = self._moves[idx]
            self.step_started.emit(idx)

            # Pre-check: maybe this move was already cleared!
            if self._verify_enabled:
                already = self._tiles_cleared(mv)
                if already is True:
                    completed += 1
                    self.step_completed.emit(idx)
                    idx += 1
                    continue

            # Compute organic human timing dynamically from remaining time budget
            cur_x, cur_y = self._driver.get_cursor_pos()
            mx, my, mw, mh = self._board.move_rect(mv.r1, mv.c1, mv.r2, mv.c2)
            transit_px = math.hypot((mx + mw * 0.25) - cur_x, (my + mh * 0.25) - cur_y)
            drag_px = math.hypot(mw * 0.65, mh * 0.65)
            elapsed = self._clock() - t_start
            rem_moves = total_moves - idx

            timing = compute_move_timing(
                target_total_sec=effective_target_sec,
                elapsed_sec=elapsed,
                remaining_moves=rem_moves,
                move=mv,
                transit_px=transit_px,
                drag_px=drag_px,
                rng=self._rng,
            )

            # Human scanning pause before moving mouse
            if not self._interruptible_sleep(timing.think_sec, check_takeover=True):
                self.aborted.emit(self._abort_reason or "已停止", idx)
                return

            # Attempt 1 drag
            if not self._execute_drag(mv, timing, attempt=1):
                self.aborted.emit(self._abort_reason or "已停止", idx)
                return

            # Wait for game pop animation & verify elimination
            if not self._interruptible_sleep(timing.verify_wait_sec, check_takeover=True):
                self.aborted.emit(self._abort_reason or "已停止", idx)
                return

            cleared_ok = True
            if self._verify_enabled:
                chk = self._tiles_cleared(mv)
                if chk is False:
                    # Wait a tiny bit longer in case animation is still playing
                    if not self._interruptible_sleep(0.14, check_takeover=True):
                        self.aborted.emit(self._abort_reason or "已停止", idx)
                        return
                    chk = self._tiles_cleared(mv)

                if chk is False:
                    # Retry once with slightly wider cell margin & re-focused game window
                    self.status_changed.emit(f"第 #{mv.step_index} 步未消除，正在微调框选范围重试...")
                    self._driver.focus_at(center_x, center_y)
                    retry_timing = MoveTiming(
                        think_sec=0.08,
                        transit_sec=0.16,
                        press_hold_sec=0.075,
                        drag_sec=max(0.24, timing.drag_sec * 1.15),
                        release_hold_sec=0.075,
                        verify_wait_sec=0.22,
                    )
                    if not self._execute_drag(mv, retry_timing, attempt=2):
                        self.aborted.emit(self._abort_reason or "已停止", idx)
                        return
                    if not self._interruptible_sleep(retry_timing.verify_wait_sec, check_takeover=True):
                        self.aborted.emit(self._abort_reason or "已停止", idx)
                        return
                    chk2 = self._tiles_cleared(mv)
                    cleared_ok = (chk2 is not False)

            if cleared_ok:
                completed += 1
                self.step_completed.emit(idx)
                idx += 1
            else:
                self.aborted.emit(
                    f"第 #{mv.step_index} 步重试后仍未消除（请检查窗口焦点/遮挡，或尝试以管理员身份运行），已安全停止",
                    idx,
                )
                return

        total_elapsed = self._clock() - t_start
        self.finished_auto.emit(completed, total_elapsed)
