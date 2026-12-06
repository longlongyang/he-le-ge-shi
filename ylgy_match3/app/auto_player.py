"""
Closed-loop real-time Sense -> Think -> Human-Paced Click Auto-Player for '羊了个羊'.

After EVERY single click (or power-up trigger), re-captures the screen to perceive
newly uncovered cards underneath, re-plans with the C++17 lookahead solver, and
executes smooth minimum-jerk Bezier mouse movements until all sheep/cards are cleared!
"""
from __future__ import annotations

import math
import random
import threading
import time
from typing import Callable, Optional, Tuple

import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal

from app.auto_player import MouseDriver, Win32MouseDriver, generate_human_path
from app.win32_utils import capture_region_bgr

from ..solver import (
    CardNode,
    Match3Decision,
    PropAvailability,
    SolverActionKind,
    TRAY_CAP,
    decide_next_action,
)
from ..vision import DetectedBoardState, GameLayout, IconBank, detect_board_state


def select_turbo_burst_prefix(
    state: DetectedBoardState,
    decision: Match3Decision,
    max_burst: int = 6,
) -> list[CardNode]:
    """
    Choose a safe back-to-back burst prefix of currently-clickable bright cards from
    `decision.plan_card_ids` that can be clicked at 5-6 clicks/sec without re-scanning
    in between:
      - Every card in the burst MUST already be clickable (`card.clickable == True`)
        with a known screen rect on the current frame.
      - Simulates the exact 7-slot tray rule; never pushes simulated tray >= 7.
      - Includes all consecutive steps that complete 3-matches cleanly (up to `max_burst`),
        and stops before speculative non-completing clicks once a triple has already been
        queued so newly uncovered layers are scanned cleanly!
    """
    if decision.action_kind != SolverActionKind.CLICK_CARD or not decision.plan_card_ids:
        return []

    id_map = {c.card_id: c for c in state.cards}
    sim_tray = list(state.tray_types)
    burst: list[CardNode] = []
    used_ids = set()

    # Check step-by-step along the planned sequence
    triples_in_burst = 0
    last_triple_end = 0

    for cid in decision.plan_card_ids:
        if len(burst) >= max_burst:
            break
        if cid in used_ids:
            break
        card = id_map.get(cid)
        if card is None or not card.clickable or card.rect is None or card.type_id <= 0:
            break

        # Simulate adding card.type_id into tray
        tc = sim_tray.count(card.type_id)
        if tc >= 2:
            # Completes a 3-match!
            removed = 0
            new_tray = []
            for t in sim_tray:
                if t == card.type_id and removed < 2:
                    removed += 1
                else:
                    new_tray.append(t)
            sim_tray = new_tray
            burst.append(card)
            used_ids.add(cid)
            triples_in_burst += 1
            last_triple_end = len(burst)
        else:
            # Would NOT immediately complete a triple; ensure tray stays strictly safe (< 6 after adding,
            # or allow 6 ONLY if the very next planned bright card completes a triple!)
            if len(sim_tray) >= TRAY_CAP - 1:
                break
            sim_tray.append(card.type_id)
            burst.append(card)
            used_ids.add(cid)

    # Trim any trailing speculative clicks after our last completed triple so we re-scan newly revealed cards!
    if triples_in_burst > 0:
        return burst[:last_triple_end]
    # No triple completed in the clickable prefix -> just click the 1st planned card then re-scan newly uncovered card!
    return burst[:1]


class Match3AutoPlayerWorker(QThread):
    """
    Full-auto closed-loop player with human-like pacing (plus 5-6 clicks/s turbo burst tier),
    automatic power-up management (移出 -> 洗牌 -> 撤回), victory/loss detection,
    and instant F9/mouse-takeover fail-safes.
    """

    state_updated = pyqtSignal(object, object)  # (DetectedBoardState, Match3Decision)
    props_changed = pyqtSignal(object)          # PropAvailability
    status_changed = pyqtSignal(str)
    finished_win = pyqtSignal(int, int, float)  # (clicks, props_used, elapsed_sec)
    aborted = pyqtSignal(str)

    TAKEOVER_THRESHOLD_PX = 48.0

    def __init__(
        self,
        layout: GameLayout,
        icon_bank: IconBank,
        props: PropAvailability,
        auto_props_enabled: bool = True,
        pace_scale: float = 1.0,  # 0.22=极速5-6次/秒, 0.72=稍快, 1.0=稳健拟人, 1.35=悠闲慢速
        driver: Optional[MouseDriver] = None,
        frame_reader: Optional[Callable[[GameLayout], Optional[np.ndarray]]] = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.perf_counter,
        seed: Optional[int] = None,
        parent=None,
    ):
        super().__init__(parent)
        self._layout = layout
        self._icon_bank = icon_bank
        self._props = PropAvailability(props.move_out, props.undo, props.shuffle)
        self._auto_props_enabled = auto_props_enabled
        self._pace_scale = max(0.18, min(2.0, float(pace_scale)))
        self._turbo_mode = self._pace_scale <= 0.35
        self._driver: MouseDriver = driver if driver is not None else Win32MouseDriver()
        self._frame_reader = frame_reader if frame_reader is not None else self._default_frame_reader
        self._sleep = sleep_fn
        self._clock = clock_fn
        self._rng = random.Random(seed)

        self._stop_event = threading.Event()
        self._last_cmd_pos: Optional[Tuple[float, float]] = None
        self._abort_reason: Optional[str] = None

    @staticmethod
    def _default_frame_reader(layout: GameLayout) -> Optional[np.ndarray]:
        cx, cy, cw, ch = layout.canvas_rect
        return capture_region_bgr(cx, cy, cw, ch)

    def request_stop(self, reason: str = "用户手动停止全自动通关") -> None:
        if self._abort_reason is None:
            self._abort_reason = reason
        self._stop_event.set()

    def _check_failsafe(self, check_takeover: bool = True) -> bool:
        if self._stop_event.is_set():
            return False
        cx, cy = self._driver.get_cursor_pos()
        if cx <= 3 and cy <= 3:
            self._abort_reason = "触发左上角紧急停止"
            self._stop_event.set()
            return False
        if check_takeover and self._last_cmd_pos is not None:
            ex, ey = self._last_cmd_pos
            if math.hypot(cx - ex, cy - ey) > self.TAKEOVER_THRESHOLD_PX:
                self._abort_reason = "检测到你手动移动了鼠标，已立即交还控制权并停止"
                self._stop_event.set()
                return False
        return True

    def _interruptible_sleep(self, sec: float, check_takeover: bool = True) -> bool:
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

    def _smooth_click(self, target_x: float, target_y: float, fast_burst: bool = False) -> bool:
        cur_x, cur_y = self._driver.get_cursor_pos()
        dist = math.hypot(target_x - cur_x, target_y - cur_y)
        if fast_burst or self._turbo_mode:
            # High-speed tier: ~5-6 clicks/sec (165-195ms total per click including move + hold + gap)
            dur = 0.055 + 0.016 * math.log2(1.0 + max(1.0, dist) / 48.0)
            dur = max(0.050, min(0.105, dur * self._rng.uniform(0.90, 1.10)))
            hz = 95.0
            hold = self._rng.uniform(0.022, 0.036)
        else:
            dur = (0.11 + 0.065 * math.log2(1.0 + max(1.0, dist) / 36.0)) * self._pace_scale
            dur = max(0.09, min(0.45, dur * self._rng.uniform(0.88, 1.15)))
            hz = 75.0
            hold = self._rng.uniform(0.042, 0.085)

        waypoints = generate_human_path(
            float(cur_x), float(cur_y), target_x, target_y, dur, self._rng, is_drag=False, hz=hz
        )
        for wx, wy, dt in waypoints:
            if not self._check_failsafe(check_takeover=True):
                return False
            self._driver.move_abs(wx, wy)
            self._last_cmd_pos = (wx, wy)
            if dt > 0.0:
                self._sleep(dt)

        left_held = False
        try:
            self._driver.left_down()
            left_held = True
            if not self._interruptible_sleep(hold, check_takeover=True):
                return False
        finally:
            if left_held:
                self._driver.left_up()
        return True

    def _local_layout(self) -> GameLayout:
        """Convert absolute screen GameLayout to canvas-local coordinates for cropped capture."""
        cx, cy, cw, ch = self._layout.canvas_rect
        return GameLayout(
            canvas_rect=(0, 0, cw, ch),
            tray_rect=(
                self._layout.tray_rect[0] - cx,
                self._layout.tray_rect[1] - cy,
                self._layout.tray_rect[2],
                self._layout.tray_rect[3],
            ),
            slot_rects=[(x - cx, y - cy, w, h) for x, y, w, h in self._layout.slot_rects],
            playfield_rect=(
                self._layout.playfield_rect[0] - cx,
                self._layout.playfield_rect[1] - cy,
                self._layout.playfield_rect[2],
                self._layout.playfield_rect[3],
            ),
            card_w=self._layout.card_w,
            card_h=self._layout.card_h,
            prop_centers={k: (px - cx, py - cy) for k, (px, py) in self._layout.prop_centers.items()},
            prop_available=dict(self._layout.prop_available),
            confidence=self._layout.confidence,
        )

    def _to_abs_state(self, local_state: DetectedBoardState) -> DetectedBoardState:
        cx, cy, _cw, _ch = self._layout.canvas_rect
        abs_cards = []
        for c in local_state.cards:
            abs_rect = (c.rect[0] + cx, c.rect[1] + cy, c.rect[2], c.rect[3]) if c.rect is not None else None
            abs_cards.append(
                CardNode(
                    card_id=c.card_id,
                    type_id=c.type_id,
                    zone=c.zone,
                    depth_bonus=c.depth_bonus,
                    blockers=list(c.blockers),
                    rect=abs_rect,
                    clickable=c.clickable,
                    confidence=c.confidence,
                )
            )
        return DetectedBoardState(
            layout=self._layout,
            cards=abs_cards,
            tray_types=list(local_state.tray_types),
            tray_slot_occupied=list(local_state.tray_slot_occupied),
            bright_count=local_state.bright_count,
            dark_count=local_state.dark_count,
        )

    def _wait_for_stable_frame(
        self,
        local_layout: GameLayout,
        min_wait_sec: float = 0.0,
        max_wait_sec: float = 1.45,
    ) -> Optional[np.ndarray]:
        """
        Wait until card fly-in, 3-match explosion flash, and tray slide-left animations
        have completely settled (2 consecutive frames 110ms apart have mean diff < 1.6).
        Prevents both blurry mid-animation icon pollution and false 7/7 aborts!
        """
        if min_wait_sec > 0.0:
            if not self._interruptible_sleep(min_wait_sec, check_takeover=True):
                return None

        deadline = self._clock() + max(0.25, max_wait_sec)
        prev = self._frame_reader(self._layout)
        if prev is None:
            return None

        tx, ty, tw, th = local_layout.tray_rect
        px, py, pw, ph = local_layout.playfield_rect
        poll_dt = 0.065 if self._turbo_mode else 0.11

        while self._clock() < deadline:
            if not self._interruptible_sleep(poll_dt, check_takeover=True):
                return None
            cur = self._frame_reader(self._layout)
            if cur is None:
                return None
            if cur.shape == prev.shape:
                # Check both playfield and tray stability (tray is especially sensitive to 3-match clear!)
                t_diff = float(np.abs(cur[ty:ty + th, tx:tx + tw].astype(np.int16) - prev[ty:ty + th, tx:tx + tw].astype(np.int16)).mean())
                p_diff = float(np.abs(cur[py:py + ph, px:px + pw].astype(np.int16) - prev[py:py + ph, px:px + pw].astype(np.int16)).mean())
                if t_diff < 1.3 and p_diff < 1.8:
                    return cur
            prev = cur
        return prev

    def run(self) -> None:
        t_start = self._clock()
        cx, cy, cw, ch = self._layout.canvas_rect
        self._driver.focus_at(cx + cw * 0.5, cy + ch * 0.4)
        self.status_changed.emit("🐑 羊了个羊全自动拟人通关已启动 · 按 F9 或晃动鼠标随时急停")

        if not self._interruptible_sleep(0.20, check_takeover=False):
            self.aborted.emit(self._abort_reason or "已取消")
            return

        cur_x, cur_y = self._driver.get_cursor_pos()
        self._last_cmd_pos = (float(cur_x), float(cur_y))

        local_layout = self._local_layout()
        clicks = 0
        props_used = 0
        seen_any_cards = False
        prev_total_visible = 999
        empty_streak = 0
        full_tray_streak = 0
        stall_streak = 0
        prev_sig = None

        while True:
            if not self._check_failsafe(check_takeover=True):
                self.aborted.emit(self._abort_reason or "已停止")
                return

            img = self._wait_for_stable_frame(local_layout, min_wait_sec=0.0, max_wait_sec=1.35)
            if img is None:
                if self._stop_event.is_set():
                    self.aborted.emit(self._abort_reason or "已停止")
                else:
                    self.aborted.emit("截屏失败，已停止自动通关")
                return

            local_state = detect_board_state(img, local_layout, self._icon_bank, detect_dark_peek=True)
            abs_state = self._to_abs_state(local_state)

            cur_total_visible = abs_state.bright_count + len(abs_state.tray_types)
            if cur_total_visible > 0:
                seen_any_cards = True
                prev_total_visible = cur_total_visible

            # Victory check: ONLY declare victory if we actually saw cards AND were down to the final <= 4 cards!
            if abs_state.bright_count == 0 and len(abs_state.tray_types) == 0:
                if not seen_any_cards:
                    self.state_updated.emit(abs_state, None)
                    self.aborted.emit(
                        "未在当前画面检测到任何亮牌！请先按 F6 手动框选【羊了个羊】游戏区域，确认识别后再按 F9"
                    )
                    return
                if prev_total_visible > 4:
                    self.state_updated.emit(abs_state, None)
                    self.aborted.emit(
                        "检测到游戏画面突然消失（可能弹出广告/结算窗或窗口被遮挡），已安全停止"
                    )
                    return
                empty_streak += 1
                if empty_streak >= 2:
                    self.state_updated.emit(abs_state, None)
                    self.finished_win.emit(clicks, props_used, self._clock() - t_start)
                    return
                if not self._interruptible_sleep(0.35, check_takeover=True):
                    self.aborted.emit(self._abort_reason or "已停止")
                    return
                continue
            empty_streak = 0

            # Loss check: debounce 7/7 across 2 settled checks (~0.75s apart) because
            # completing a 3-match with the 7th card briefly occupies slot 7 during clear animation!
            if len(abs_state.tray_types) >= TRAY_CAP:
                full_tray_streak += 1
                if full_tray_streak < 2:
                    self.status_changed.emit("检测到卡槽 7/7，等待三消动画结算复核...")
                    if not self._interruptible_sleep(0.70, check_takeover=True):
                        self.aborted.emit(self._abort_reason or "已停止")
                        return
                    continue
                self.state_updated.emit(abs_state, None)
                self.aborted.emit("卡槽已满 (7/7)，本局结束，已自动停止")
                return
            full_tray_streak = 0

            # Decide next best action with C++17 strategic lookahead solver
            eff_props = self._props if self._auto_props_enabled else PropAvailability(False, False, False)
            dec = decide_next_action(
                abs_state.cards,
                abs_state.tray_types,
                props=eff_props,
                max_depth=10,
                beam_width=340,
                time_limit_ms=35,
            )
            self.state_updated.emit(abs_state, dec)

            # Stall detection (if clicking had zero effect 3 times in a row, stop safely!)
            sig = (abs_state.bright_count, tuple(abs_state.tray_types))
            if prev_sig is not None and sig == prev_sig:
                stall_streak += 1
                if stall_streak >= 3:
                    self.aborted.emit(
                        "连续 3 次点击画面无变化（可能出现弹窗/广告或需要以管理员身份运行），已安全停止"
                    )
                    return
            else:
                stall_streak = 0
            prev_sig = sig

            # Natural human think pause (near-zero in 5-6 clicks/s turbo tier)
            if self._turbo_mode:
                think_sec = self._rng.uniform(0.015, 0.035)
            else:
                think_sec = self._rng.uniform(0.16, 0.42) * self._pace_scale
            if not self._interruptible_sleep(think_sec, check_takeover=True):
                self.aborted.emit(self._abort_reason or "已停止")
                return

            # Execute action
            if dec.action_kind == SolverActionKind.CLICK_CARD and dec.target_card_id is not None:
                if self._turbo_mode:
                    burst_cards = select_turbo_burst_prefix(abs_state, dec, max_burst=6)
                else:
                    c0 = next((c for c in abs_state.cards if c.card_id == dec.target_card_id), None)
                    burst_cards = [c0] if (c0 is not None and c0.rect is not None) else []

                if not burst_cards:
                    continue

                if len(burst_cards) > 1:
                    self.status_changed.emit(
                        f"🚀 极速连点 {len(burst_cards)} 连击 (第 {clicks + 1}..{clicks + len(burst_cards)} 步) | "
                        f"卡槽 {len(abs_state.tray_types)}/7 | {dec.reason}"
                    )
                else:
                    self.status_changed.emit(
                        f"第 {clicks + 1} 步 | 卡槽 {len(abs_state.tray_types)}/7 | "
                        f"亮牌 {abs_state.bright_count} | {dec.reason}"
                    )

                for b_idx, card in enumerate(burst_cards):
                    rx, ry, rw, rh = card.rect
                    tx = rx + rw * self._rng.uniform(0.35, 0.65)
                    ty = ry + rh * self._rng.uniform(0.28, 0.56)
                    if not self._smooth_click(tx, ty, fast_burst=self._turbo_mode):
                        self.aborted.emit(self._abort_reason or "已停止")
                        return
                    clicks += 1
                    # Inter-click micro-gap inside a burst -> ~165-195ms per click = 5-6 clicks/sec!
                    if b_idx + 1 < len(burst_cards):
                        gap = self._rng.uniform(0.055, 0.085)
                        if not self._interruptible_sleep(gap, check_takeover=True):
                            self.aborted.emit(self._abort_reason or "已停止")
                            return

                # Wait for fly-in & any 3-match explosion/slide to settle before next scan!
                if self._turbo_mode:
                    settle = self._rng.uniform(0.24, 0.34) if len(burst_cards) == 1 else self._rng.uniform(0.38, 0.52)
                else:
                    settle = self._rng.uniform(0.36, 0.50) * max(0.90, min(1.25, self._pace_scale))
                if not self._interruptible_sleep(settle, check_takeover=True):
                    self.aborted.emit(self._abort_reason or "已停止")
                    return

            elif dec.action_kind in (
                SolverActionKind.PROP_MOVE_OUT,
                SolverActionKind.PROP_SHUFFLE,
                SolverActionKind.PROP_UNDO,
            ):
                if not self._auto_props_enabled:
                    self.aborted.emit(f"卡槽告急，建议手动点击道具：{dec.reason}")
                    return

                prop_key_map = {
                    SolverActionKind.PROP_MOVE_OUT: ("move_out", "移出 3 张"),
                    SolverActionKind.PROP_SHUFFLE: ("shuffle", "洗牌"),
                    SolverActionKind.PROP_UNDO: ("undo", "撤回"),
                }
                pkey, pname = prop_key_map[dec.action_kind]
                ppos = self._layout.prop_centers.get(pkey)
                if ppos is None:
                    self.aborted.emit(f"未定位到道具按钮【{pname}】，请手动点击后继续")
                    return

                self.status_changed.emit(f"🛠 {dec.reason} — 正在自动点击【{pname}】...")
                px = ppos[0] + self._rng.uniform(-6.0, 6.0)
                py = ppos[1] + self._rng.uniform(-5.0, 5.0)
                if not self._smooth_click(px, py):
                    self.aborted.emit(self._abort_reason or "已停止")
                    return

                # Mark prop consumed & notify HUD
                if pkey == "move_out":
                    self._props.move_out = False
                elif pkey == "shuffle":
                    self._props.shuffle = False
                elif pkey == "undo":
                    self._props.undo = False
                props_used += 1
                self.props_changed.emit(
                    PropAvailability(self._props.move_out, self._props.undo, self._props.shuffle)
                )
                prev_sig = None  # reset stall detector after prop animation

                # Prop animation (moving 3 cards or shuffling) takes ~0.85-1.15s
                if not self._interruptible_sleep(self._rng.uniform(0.90, 1.15), check_takeover=True):
                    self.aborted.emit(self._abort_reason or "已停止")
                    return
            else:
                self.aborted.emit("当前可见局面无可行解（且无可用道具），已自动停止")
                return
