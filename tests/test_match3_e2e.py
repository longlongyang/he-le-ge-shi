"""
Full pixel-to-victory end-to-end test for '羊了个羊' Match-3 Assistant:
  1. Renders live BGR game frames from YangLeGeYangGame (zero ground-truth hints given to AI!).
  2. Match3AutoPlayerWorker reads ONLY pixels via detect_board_state + IconBank, calls C++17
     match3_solver.dll, clicks via Bezier mouse trajectories on the virtual canvas (including
     prop buttons if needed), re-renders newly uncovered layers, and plays to 100% VICTORY!
  3. Verifies instant mouse-takeover fail-safe & clean mouse-up release.
  4. Verifies Windows PyQt6 Match3ControlPanel, Match3OverlayWindow, and Match3SimulatorDialog rendering.
"""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from PyQt6.QtWidgets import QApplication

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from ylgy_match3.app import (
    Match3AutoPlayerWorker,
    Match3ControlPanel,
    Match3OverlayWindow,
    Match3SimulatorDialog,
)
from ylgy_match3.simulator import YangLeGeYangGame
from ylgy_match3.solver import PropAvailability
from ylgy_match3.vision import GameLayout, IconBank, detect_game_layout


class VirtualClock:
    def __init__(self):
        self.t = 0.0

    def now(self) -> float:
        return self.t

    def sleep(self, dt: float) -> None:
        self.t += max(0.0, dt)


class PixelCanvasDriver:
    """Routes simulated mouse clicks directly onto a rendered YangLeGeYangGame frame."""

    def __init__(
        self,
        game: YangLeGeYangGame,
        width: int = 450,
        height: int = 860,
        hijack_tick: int = -1,
        inject_transient_7_at_click: int = -1,
    ):
        self.game = game
        self.width = width
        self.height = height
        self.cursor = (40.0, 40.0)
        self.is_pressed = False
        self.press_cnt = 0
        self.release_cnt = 0
        self.ticks = 0
        self.hijack_tick = hijack_tick
        self.inject_transient_7_at_click = inject_transient_7_at_click
        self._transient_reads_left = 0
        self.transient_injected = False
        self.click_timestamps = []
        self._clock_ref = None
        self.last_meta = None
        self.last_frame = None
        self._refresh_frame()

    def _refresh_frame(self):
        self.last_frame, self.last_meta = self.game.render_frame(self.width, self.height)

    def read_frame(self, _layout: GameLayout):
        self._refresh_frame()
        # Simulate a transient 7-card tray animation frame right after a click,
        # which then clears back down once the 3-match animation settles!
        if self._transient_reads_left > 0:
            self._transient_reads_left -= 1
            fake = self.last_frame.copy()
            tx, ty, tw, th = self.last_meta["tray_rect"]
            cw, ch = self.last_meta["card_size"]
            slot_step = tw / 7.0
            for s_idx in range(7):
                sx = int(round(tx + s_idx * slot_step + (slot_step - cw) * 0.5))
                sy = int(round(ty + (th - ch) * 0.5))
                YangLeGeYangGame._draw_card(fake, sx, sy, cw, ch, (s_idx % 3) + 1, bright=True)
            return fake
        return self.last_frame

    def get_cursor_pos(self):
        return (int(round(self.cursor[0])), int(round(self.cursor[1])))

    def focus_at(self, px: float, py: float) -> bool:
        return True

    def move_abs(self, px: float, py: float) -> bool:
        self.ticks += 1
        self.cursor = (px, py)
        if self.hijack_tick > 0 and self.ticks == self.hijack_tick:
            self.cursor = (px + 160.0, py + 95.0)
        return True

    def left_down(self) -> bool:
        self.is_pressed = True
        self.press_cnt += 1
        if self._clock_ref is not None:
            self.click_timestamps.append(self._clock_ref.now())
        return True

    def left_up(self) -> bool:
        if not self.is_pressed:
            return True
        self.is_pressed = False
        self.release_cnt += 1
        self._hit_test_click(self.cursor[0], self.cursor[1])
        return True

    def _hit_test_click(self, x: float, y: float):
        if self.last_meta is None:
            return
        # Check prop buttons first
        for pname, (px, py) in self.last_meta["prop_centers"].items():
            if abs(x - px) <= 52 and abs(y - py) <= 32:
                if pname == "move_out":
                    self.game.use_move_out()
                elif pname == "undo":
                    self.game.use_undo()
                elif pname == "shuffle":
                    self.game.use_shuffle()
                return
        # Check clickable bright cards (top-most first)
        for c in reversed(self.last_meta["cards"]):
            if not c["clickable"]:
                continue
            rx, ry, rw, rh = c["rect"]
            if rx <= x <= rx + rw and ry <= y <= ry + rh:
                self.game.click_card(c["card_id"])
                if (
                    self.inject_transient_7_at_click > 0
                    and self.game.clicks == self.inject_transient_7_at_click
                    and not self.transient_injected
                ):
                    self.transient_injected = True
                    # Stay transiently 7/7 for the first 2 reads (triggers 7/7 debounce), then settle cleanly!
                    self._transient_reads_left = 2
                return


def test_pixel_to_victory(
    difficulty: str,
    seed: int,
    inject_transient_7: bool = False,
    pace_scale: float = 1.0,
):
    game = YangLeGeYangGame.generate(difficulty, seed=seed)
    driver = PixelCanvasDriver(
        game,
        width=450,
        height=860,
        inject_transient_7_at_click=4 if inject_transient_7 else -1,
    )
    layout = detect_game_layout(driver.last_frame)
    assert layout is not None, "Failed to detect layout on initial rendered frame"

    bank = IconBank()
    vclock = VirtualClock()
    driver._clock_ref = vclock
    worker = Match3AutoPlayerWorker(
        layout=layout,
        icon_bank=bank,
        props=PropAvailability(True, True, True),
        auto_props_enabled=True,
        pace_scale=pace_scale,
        driver=driver,
        frame_reader=driver.read_frame,
        sleep_fn=vclock.sleep,
        clock_fn=vclock.now,
        seed=seed,
    )

    wins = []
    aborts = []
    worker.finished_win.connect(lambda c, p, dt: wins.append((c, p, dt)))
    worker.aborted.connect(lambda msg: aborts.append(msg))
    worker.run()
    QApplication.processEvents()

    assert not aborts, f"[{difficulty}] Unexpected abort: {aborts}"
    assert len(wins) == 1, f"[{difficulty}] Expected victory!"
    assert game.is_won(), f"[{difficulty}] Game not actually won!"
    if inject_transient_7:
        assert driver.transient_injected, "Expected transient 7/7 frame to be injected!"
    assert driver.press_cnt == driver.release_cnt and not driver.is_pressed
    clicks, props_u, sim_sec = wins[0]

    # Measure intra-burst click frequency for turbo mode
    burst_info = ""
    if pace_scale <= 0.35 and len(driver.click_timestamps) >= 3:
        dts = [
            driver.click_timestamps[i + 1] - driver.click_timestamps[i]
            for i in range(len(driver.click_timestamps) - 1)
        ]
        burst_dts = [d for d in dts if d < 0.25]
        assert len(burst_dts) >= 10, f"Expected many turbo bursts, got only {len(burst_dts)}"
        avg_burst_hz = 1.0 / (sum(burst_dts) / len(burst_dts))
        burst_info = f", burst_rate={avg_burst_hz:.2f} clicks/s ({len(burst_dts)} burst intervals)"
        assert 4.8 <= avg_burst_hz <= 6.8, f"Turbo burst rate out of 5-6/s target: {avg_burst_hz:.2f}"

    tag = f"{difficulty}+turbo" if pace_scale <= 0.35 else (f"{difficulty}+7/7flash" if inject_transient_7 else difficulty)
    print(
        f"[Pixel-to-Victory {tag:16s}] WON! total_cards={len(game.cards)}, "
        f"clicks={clicks}, props={props_u}, icon_clusters={bank.num_types}, sim_time={sim_sec:.1f}s{burst_info}"
    )


def test_takeover_failsafe():
    game = YangLeGeYangGame.generate("level1", seed=99)
    driver = PixelCanvasDriver(game, hijack_tick=18)
    layout = detect_game_layout(driver.last_frame)
    assert layout is not None
    vclock = VirtualClock()
    worker = Match3AutoPlayerWorker(
        layout=layout,
        icon_bank=IconBank(),
        props=PropAvailability(True, True, True),
        driver=driver,
        frame_reader=driver.read_frame,
        sleep_fn=vclock.sleep,
        clock_fn=vclock.now,
        seed=99,
    )
    aborts = []
    worker.aborted.connect(lambda msg: aborts.append(msg))
    worker.run()
    QApplication.processEvents()
    assert len(aborts) == 1 and "手动移动了鼠标" in aborts[0]
    assert driver.press_cnt == driver.release_cnt and not driver.is_pressed
    print(f"[Fail-Safe Takeover] Aborted cleanly: {aborts[0]}")


def test_gui_smoke():
    game = YangLeGeYangGame.generate("medium", seed=555)
    frame, _ = game.render_frame(450, 860)

    panel = Match3ControlPanel()
    overlay = Match3OverlayWindow()
    sim_dlg = Match3SimulatorDialog()
    sim_dlg.inspect_image(frame)
    sim_dlg._sim_step()

    pm_panel = panel.grab()
    pm_sim = sim_dlg.grab()
    assert not pm_panel.isNull() and pm_panel.width() > 0
    assert not pm_sim.isNull() and pm_sim.width() > 0

    panel.close()
    overlay.close()
    sim_dlg.close()
    print(f"[GUI Smoke] Panel={pm_panel.width()}x{pm_panel.height()}, Simulator={pm_sim.width()}x{pm_sim.height()} OK!")


def main():
    _app = QApplication(sys.argv)
    test_pixel_to_victory("level1", seed=1001, inject_transient_7=True, pace_scale=1.0)
    test_pixel_to_victory("medium", seed=2002, inject_transient_7=False, pace_scale=1.0)
    test_pixel_to_victory("medium", seed=2002, inject_transient_7=False, pace_scale=0.22)
    test_takeover_failsafe()
    test_gui_smoke()
    print("\nALL MATCH-3 END-TO-END TESTS PASSED 100%!")


if __name__ == "__main__":
    main()
