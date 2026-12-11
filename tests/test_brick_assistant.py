"""Synthetic icons only. No game client, real clicks or network are needed."""

from unittest.mock import Mock

import cv2
import numpy as np
import pytest
from PyQt6.QtGui import QImage

from app import win32_utils as win
from app.region_selector import RegionSelectorOverlay
from ylgy_brick import auto
from ylgy_brick.auto import AutoWorker, center
from ylgy_brick.main import Panel
from ylgy_brick.solver import COLS, ROWS, SIZE, Move, solve
from ylgy_brick.vision import locate, read_board

REGION = (-480, 76, 400, 560)
TILES = {0: 1, 1: 1, 23: 2, 27: 2, 40: 3, 64: 3}
COLORS = [(36, 42, 195), (204, 67, 27), (25, 147, 44), (147, 26, 154)]


def raster(tiles, scale=1, framed=False):
    size = round(40 * scale)
    h, w = size * ROWS, size * COLS
    image = np.full((h, w, 3), (48, 28, 35), np.uint8)
    for i, value in tiles.items():
        r, c = divmod(i, COLS)
        x, y = c * size, r * size
        cv2.rectangle(image, (x + 1, y + 1), (x + size - 2, y + size - 2), (205, 251, 248), -1)
        cv2.circle(image, (x + size // 2, y + size // 2), size // 4, COLORS[value - 1], -1)
    if framed:
        pad = round(0.02 * w)
        image = cv2.copyMakeBorder(image, pad, 2 * pad, pad, pad, cv2.BORDER_CONSTANT, value=(48, 132, 196))
        image = cv2.copyMakeBorder(image, 57, 69, 82, 180, cv2.BORDER_CONSTANT, value=(110, 172, 66))
    return image


@pytest.mark.parametrize("scale", [0.6, 1, 1.25, 1.5, 2])
def test_frame_and_jpeg(scale):
    screenshot = raster(TILES, scale, framed=True)
    encoded = cv2.imencode(".jpg", screenshot, [cv2.IMWRITE_JPEG_QUALITY, 88])[1]
    (x, y, w, h), reading = locate(cv2.imdecode(encoded, cv2.IMREAD_COLOR))
    assert abs(w - 400 * scale) <= 3 and abs(h - 560 * scale) <= 3
    assert abs(x - 82 - 0.02 * w) < 3 and abs(y - 57 - 0.02 * w) < 3
    assert reading.board.count(0) == SIZE - 6
    assert reading.board[0] == reading.board[1] != reading.board[23] == reading.board[27]
    assert reading.board[40] == reading.board[64] != reading.board[0]
    assert len(solve(reading.board)) == 3


def test_reject_blank_odd_and_obscured():
    for crop in (
        raster({}),
        np.full((560, 400, 3), 255, np.uint8),
        raster({0: 1, 1: 2}),
        raster({**TILES, 19: 4}),
        raster(TILES)[:200],
    ):
        with pytest.raises(ValueError):
            read_board(crop)


def test_push_verification_uses_actual_icons_even_if_numeric_ids_change():
    before = read_board(raster({0: 1, 1: 2, 3: 2, 11: 1}))
    predicted = Move(0, 1, 11, pushed=1).apply(before.board)
    after = read_board(raster({2: 2, 3: 2}))
    assert after.board != predicted and after.matches(predicted, before)
    wrong = read_board(raster({2: 3, 3: 3}))
    assert wrong.board == after.board and not wrong.matches(predicted, before)


def test_screenshot_steps_paste_and_live_tracking(qapp, monkeypatch, tmp_path):
    panel = Panel()
    panel.show()
    try:
        assert (panel.selector._rows, panel.selector._cols) == (14, 10)
        assert RegionSelectorOverlay()._rows == 16
        path = tmp_path / "截图.png"
        cv2.imencode(".png", raster(TILES, framed=True))[1].tofile(path)
        panel.open_image(str(path))
        qapp.processEvents()
        assert panel.preview.isVisible() and not panel.overlay.isVisible()
        assert panel.preview.geometry().bottom() < panel.hint.geometry().top()
        panel.auto()
        assert panel.worker is None and not panel.auto_btn.isEnabled()
        for _ in range(3):
            assert not panel.preview.grab().isNull()
            panel.advance()
        assert panel.index == 3 and not any(panel.preview.board)
        panel.back()
        assert panel.index == 2 and panel.preview.move.slide

        qapp.clipboard().setImage(QImage(str(path)))
        panel.paste()
        assert panel.index == 0 and panel.region is None
        panel.reset()
        panel.load(read_board(raster(TILES)), REGION)
        assert panel.overlay.isVisible() and not panel.overlay.grab().isNull()
        panel.toggle()
        assert not panel.overlay.isVisible()

        snap = raster({i: v for i, v in TILES.items() if i > 1})
        monkeypatch.setattr(win, "capture_region_bgr", lambda *rect: snap)
        panel.poll()
        assert panel.index == 0
        panel.poll()
        assert panel.index == 1
        snap = raster({0: 1, 1: 1})
        panel.poll()
        panel.poll()
        assert panel.index == 0 and len(panel.moves) == 1
        snap = raster({})
        for _ in range(8):
            panel.poll()
        assert panel.region is None and not panel.auto_btn.isEnabled()
    finally:
        panel.close()


class FakeMouse:
    def __init__(self):
        self.pos = (40, 70)
        self.presses = []
        self.releases = []
        self.focus = True

    def check_window(self, point):
        return self.focus

    def get_cursor_pos(self):
        return self.pos

    def move_abs(self, x, y):
        self.pos = (x, y)
        return True

    def left_down(self):
        self.presses.append(self.pos)
        return True

    def left_up(self):
        self.releases.append(self.pos)
        return True


def worker_for(tiles):
    ref = read_board(raster(tiles))
    worker = AutoWorker(REGION, ref, ref.board, solve(ref.board))
    worker.stop.wait = Mock()
    return worker


def test_every_mouse_action_requires_fresh_frames(qapp, monkeypatch):
    worker, mouse = worker_for(TILES), FakeMouse()
    frames = [raster(TILES), raster({23: 2, 27: 2, 40: 3, 64: 3}), raster({40: 3, 64: 3})]
    capture = Mock(side_effect=lambda *rect: frames[len(mouse.releases)])
    monkeypatch.setattr(win, "capture_region_bgr", capture)
    worker.play(mouse)
    assert capture.call_count == 6
    assert mouse.presses == [center(REGION, m.source) for m in worker.moves]
    assert mouse.releases == [center(REGION, m.landing) for m in worker.moves]
    assert "查看游戏结果" in worker.message


@pytest.mark.parametrize("mode", ["occluded", "no_focus", "no_change", "wrong_icons", "ambiguous"])
def test_no_blind_followup(qapp, monkeypatch, mode):
    tiles = {0: 1, 1: 1, 10: 1, 11: 1} if mode == "ambiguous" else TILES
    worker, mouse = worker_for(tiles), FakeMouse()
    image = raster(tiles)
    if mode == "occluded":
        image[:] = 0
    if mode == "wrong_icons":
        image = raster({**TILES, 0: 4, 1: 4})
    if mode == "no_focus":
        mouse.focus = False
    if mode == "ambiguous":
        worker.moves = [Move(0, 0, 1, choose=True)]
    monkeypatch.setattr(win, "capture_region_bgr", lambda *rect: image)
    monkeypatch.setattr(auto, "monotonic", iter(i * 0.3 for i in range(30)).__next__)
    with pytest.raises(RuntimeError):
        worker.play(mouse)
    assert len(mouse.presses) == len(mouse.releases) == int(mode == "no_change")


@pytest.mark.parametrize("stop", ["hotkey", "drift", "focus"])
def test_mid_drag_stop_releases_button(qapp, monkeypatch, stop):
    tiles = {40: 1, 64: 1}
    worker, mouse = worker_for(tiles), FakeMouse()
    assert worker.moves[0].slide
    monkeypatch.setattr(win, "capture_region_bgr", lambda *rect: raster(tiles))

    def interrupt(_delay):
        if mouse.presses:
            if stop == "hotkey":
                worker.stop.set()
            elif stop == "drift":
                mouse.pos = (800, 800)
            else:
                mouse.focus = False

    worker.stop.wait.side_effect = interrupt
    with pytest.raises(RuntimeError):
        worker.play(mouse)
    assert len(mouse.presses) == len(mouse.releases) == 1
