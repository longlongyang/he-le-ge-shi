"""Optional F9 execution. Every gesture requires a fresh, stable, predicted board."""

from __future__ import annotations

import ctypes
import math
from ctypes import wintypes
from threading import Event
from time import monotonic

from PyQt6.QtCore import QThread, pyqtSignal

from app import win32_utils as win
from app.auto_player import Win32MouseDriver, minimum_jerk

from .solver import COLS, EMPTY, ROWS, Move
from .vision import Reading, Rect, read_board


def center(rect: Rect, index: int) -> tuple[int, int]:
    x, y, w, h = rect
    row, col = divmod(index, COLS)
    return round(x + (col + 0.5) * w / COLS), round(y + (row + 0.5) * h / ROWS)


class GameMouse(Win32MouseDriver):
    """Bind input to the same visible game window for the entire run."""

    def __init__(self, rect: Rect):
        if not win.IS_WINDOWS:
            raise RuntimeError("自动操作需要 Windows")
        super().__init__()
        x, y, w, h = rect
        point = (x + w // 2, y + h // 2)
        self.window = self._window_at(point)
        title = ctypes.create_unicode_buffer(512)
        win.user32.GetForegroundWindow.restype = wintypes.HWND
        win.user32.GetWindowTextW(ctypes.c_void_p(self.window), title, len(title))
        if (
            not self.window
            or not any(
                word in title.value.lower() for word in ("羊了个羊", "搬了个砖", "微信小游戏", "scrcpy")
            )
            or "助手" in title.value
        ):
            raise RuntimeError("请将微信小游戏置于前台，确认窗口无遮挡")
        self.focus_at(*point)

    @staticmethod
    def _window_at(point):
        hwnd = win.user32.WindowFromPoint(win.POINT(*point))
        return win.user32.GetAncestor(hwnd, win.GA_ROOT) if hwnd else None

    def check_window(self, point) -> bool:
        return self.window == win.user32.GetForegroundWindow() == self._window_at(point)


class AutoWorker(QThread):
    progress = pyqtSignal(int)

    def __init__(self, rect: Rect, reference: Reading, board: bytes, moves: list[Move]):
        super().__init__()
        self.rect, self.reference = rect, reference
        self.board, self.moves = board, moves
        self.stop = Event()
        self.message = "自动操作已停止"

    def run(self) -> None:
        try:
            self.play(GameMouse(self.rect))
        except Exception as exc:  # noqa: BLE001 - keep worker errors inside the Qt thread
            self.message = str(exc)

    def _guard(self, mouse, point=None) -> None:
        if self.stop.is_set():
            raise RuntimeError("已急停")
        pos = mouse.get_cursor_pos()
        # The cursor must remain inside the intended tile even on a small board.
        tolerance = min(16, self.rect[2] / COLS / 3, self.rect[3] / ROWS / 3)
        if pos == (0, 0) or math.dist(pos, self.last_cursor) > tolerance:
            raise RuntimeError("检测到鼠标接管，已停止")
        if point is not None and not mouse.check_window(point):
            raise RuntimeError("目标窗口失焦或被遮挡，已停止")

    def _wait_for_board(self, mouse, expected: bytes) -> None:
        deadline = monotonic() + 1.8
        stable = 0
        while monotonic() < deadline:
            self._guard(mouse)
            image = win.capture_region_bgr(*self.rect)
            if image is None:
                raise RuntimeError("截屏失败，已停止")
            try:
                matches = read_board(image).matches(expected, self.reference)
            except ValueError:
                matches = False
            stable = stable + 1 if matches else 0
            if stable == 2:
                return
            self.stop.wait(0.085)
        raise RuntimeError("盘面与预期不符，已停止。请按 F5 重新识别")

    def _gesture(self, mouse, move: Move) -> None:
        start = center(self.rect, move.source)
        end = center(self.rect, move.landing)
        self._guard(mouse, start)
        if not mouse.move_abs(*start):
            raise RuntimeError("定位鼠标失败")
        self.last_cursor = start
        self.stop.wait(0.045)
        self._guard(mouse, start)
        if not mouse.left_down():
            raise RuntimeError("按下鼠标失败")
        try:
            self.stop.wait(0.055)
            if move.slide:
                steps = 10 + round(math.dist(start, end) / 18)
                for k in range(1, steps + 1):
                    f = minimum_jerk(k / steps)
                    point = tuple(round(a + (b - a) * f) for a, b in zip(start, end))
                    self._guard(mouse, point)
                    if not mouse.move_abs(*point):
                        raise RuntimeError("拖动失败，已停止")
                    self.last_cursor = point
                    self.stop.wait(0.012)
                self.stop.wait(0.045)
            self._guard(mouse, end)
        finally:
            if not mouse.left_up():
                raise RuntimeError("鼠标释放失败，请手动松开左键")

    def play(self, mouse) -> None:
        self.last_cursor = mouse.get_cursor_pos()
        expected = self.board
        self._wait_for_board(mouse, expected)
        for index, move in enumerate(self.moves):
            if move.choose:
                raise RuntimeError("有多个配对目标，已暂停。按 F5 查看手动提示")
            self._gesture(mouse, move)
            expected = move.apply(expected)
            if expected == EMPTY:
                # A result screen cannot be distinguished from an occluded board.
                self.message = "已操作最后一对，请查看游戏结果"
                return
            self.stop.wait(0.20)
            self._wait_for_board(mouse, expected)
            self.progress.emit(index + 1)
        self.message = "已执行本段路线，请重新识别"
