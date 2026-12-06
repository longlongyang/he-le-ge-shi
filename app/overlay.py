"""
Transparent click-through HUD overlay rendered directly over the PC WeChat game board.

Uses Win32 SetWindowPos (physical pixels) + linear scaling inside paintEvent so alignment
is sub-pixel exact across 100% / 125% / 150% / 175% / 200% Windows DPI scaling and
multi-monitor setups. Excluded from screen capture via WDA_EXCLUDEFROMCAPTURE.
"""
from __future__ import annotations

import ctypes
import math
import platform
from typing import List, Optional, Tuple

import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt, QTimer
from PyQt6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QFontMetricsF,
    QPainter,
    QPainterPath,
    QPen,
)
from PyQt6.QtWidgets import QWidget

from solver.engine import SolverMove
from vision.detector import BoardGrid, COLS, ROWS

from .win32_utils import IS_WINDOWS, configure_overlay_window

if IS_WINDOWS:
    _user32 = ctypes.windll.user32
    _HWND_TOPMOST = ctypes.c_void_p(-1)
    _SWP_NOACTIVATE = 0x0010
    _SWP_SHOWWINDOW = 0x0040
    _SWP_NOMOVE = 0x0002
    _SWP_NOSIZE = 0x0001


class BoardOverlayWindow(QWidget):
    """Click-through transparent visual guidance layer aligned to the 16x10 board."""

    PAD_PHYS = 56  # physical pixel padding around board for floating step badges

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowTransparentForInput
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)

        self._board: Optional[BoardGrid] = None
        self._phys_origin: Tuple[int, int] = (0, 0)
        self._phys_size: Tuple[int, int] = (400, 640)

        self._moves: List[SolverMove] = []
        self._step_idx: int = 0  # 0-based index into _moves
        self._recognized_grid: Optional[np.ndarray] = None
        self._live_occ: Optional[np.ndarray] = None

        self.show_next_preview: bool = True
        self.show_digit_labels: bool = False
        self.show_drag_arrow: bool = True
        self.overlay_visible: bool = True

        self._capture_excluded: bool = False
        self._pulse_phase: float = 0.0
        self._anim_timer = QTimer(self)
        self._anim_timer.setInterval(40)  # smooth 25fps subtle glow pulse
        self._anim_timer.timeout.connect(self._on_pulse)
        self._anim_timer.start()

    @property
    def is_capture_excluded(self) -> bool:
        return self._capture_excluded

    def _on_pulse(self) -> None:
        if self.isVisible() and self._moves and self._step_idx < len(self._moves):
            self._pulse_phase = (self._pulse_phase + 0.16) % (2.0 * math.pi)
            self.update()

    def sync_geometry_to_board(self, board: BoardGrid) -> None:
        """Position overlay over `board` in exact physical screen pixels."""
        self._board = board
        pad = self.PAD_PHYS
        ox = int(round(board.x0)) - pad
        oy = int(round(board.y0)) - pad
        ow = int(round(board.width)) + 2 * pad
        oh = int(round(board.height)) + 2 * pad
        self._phys_origin = (ox, oy)
        self._phys_size = (max(64, ow), max(64, oh))

        if not self.isVisible():
            self.show()

        hwnd = int(self.winId())
        self._capture_excluded = configure_overlay_window(hwnd, exclude_from_capture=True)

        if IS_WINDOWS:
            _user32.SetWindowPos.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_uint,
            ]
            _user32.SetWindowPos(
                ctypes.c_void_p(hwnd),
                _HWND_TOPMOST,
                ox,
                oy,
                self._phys_size[0],
                self._phys_size[1],
                _SWP_NOACTIVATE | (_SWP_SHOWWINDOW if self.overlay_visible else 0),
            )
        else:
            self.setGeometry(ox, oy, self._phys_size[0], self._phys_size[1])

        if self.overlay_visible:
            self.show()
        else:
            self.hide()
        self.update()

    def set_solution(
        self,
        board: BoardGrid,
        moves: List[SolverMove],
        recognized_grid: Optional[np.ndarray] = None,
        step_idx: int = 0,
    ) -> None:
        self._moves = moves
        self._step_idx = max(0, min(step_idx, len(moves)))
        self._recognized_grid = recognized_grid.copy() if recognized_grid is not None else None
        self._live_occ = (recognized_grid > 0) if recognized_grid is not None else None
        self.sync_geometry_to_board(board)

    def set_step_index(self, idx: int) -> None:
        self._step_idx = max(0, min(idx, len(self._moves)))
        self.update()

    def set_live_occupancy(self, occ: Optional[np.ndarray]) -> None:
        self._live_occ = occ
        if self.show_digit_labels:
            self.update()

    def set_overlay_visible(self, visible: bool) -> None:
        self.overlay_visible = visible
        if visible and self._board is not None:
            self.show()
            hwnd = int(self.winId())
            self._capture_excluded = configure_overlay_window(hwnd, exclude_from_capture=True)
            self.update()
        else:
            self.hide()

    def _phys_to_local(self, px: float, py: float) -> Tuple[float, float]:
        ox, oy = self._phys_origin
        pw, ph = self._phys_size
        sx = self.width() / float(max(1, pw))
        sy = self.height() / float(max(1, ph))
        return (px - ox) * sx, (py - oy) * sy

    def _move_local_rect(self, mv: SolverMove) -> QRectF:
        assert self._board is not None
        x, y, w, h = self._board.move_rect(mv.r1, mv.c1, mv.r2, mv.c2)
        lx0, ly0 = self._phys_to_local(x, y)
        lx1, ly1 = self._phys_to_local(x + w, y + h)
        return QRectF(lx0, ly0, lx1 - lx0, ly1 - ly0)

    def paintEvent(self, _event) -> None:
        if not self.overlay_visible or self._board is None:
            return

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        # 1. Subtle border around detected 16x10 board so user confirms exact alignment
        bx0, by0 = self._phys_to_local(self._board.x0, self._board.y0)
        bx1, by1 = self._phys_to_local(self._board.x1, self._board.y1)
        board_rect = QRectF(bx0, by0, bx1 - bx0, by1 - by0)
        frame_pen = QPen(QColor(0, 230, 180, 110), 1.5, Qt.PenStyle.DashLine)
        painter.setPen(frame_pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(board_rect.adjusted(-2, -2, 2, 2), 6, 6)

        # 2. Optional recognized digit verification overlay (small crisp corner badges)
        if self.show_digit_labels and self._recognized_grid is not None:
            cw = board_rect.width() / COLS
            ch = board_rect.height() / ROWS
            lbl_font = QFont("Segoe UI", max(7, int(min(cw, ch) * 0.28)), QFont.Weight.Bold)
            painter.setFont(lbl_font)
            for r in range(ROWS):
                for c in range(COLS):
                    val = int(self._recognized_grid[r, c])
                    if val <= 0:
                        continue
                    if self._live_occ is not None and not self._live_occ[r, c]:
                        continue
                    cx = board_rect.left() + c * cw
                    cy = board_rect.top() + r * ch
                    badge = QRectF(cx + 2, cy + 2, cw * 0.36, ch * 0.36)
                    painter.setPen(Qt.PenStyle.NoPen)
                    painter.setBrush(QColor(15, 23, 42, 185))
                    painter.drawRoundedRect(badge, 3, 3)
                    painter.setPen(QColor(56, 255, 190, 240))
                    painter.drawText(badge, Qt.AlignmentFlag.AlignCenter, str(val))

        if not self._moves or self._step_idx >= len(self._moves):
            # Completed banner
            if self._moves and self._step_idx >= len(self._moves):
                self._draw_badge(
                    painter,
                    QPointF(board_rect.center().x(), max(16.0, board_rect.top() - 18.0)),
                    "本局最优步骤已全部完成!",
                    QColor(16, 185, 129, 230),
                )
            return

        # 3. Draw NEXT step preview first (underneath current step)
        if self.show_next_preview and (self._step_idx + 1) < len(self._moves):
            nxt = self._moves[self._step_idx + 1]
            nrect = self._move_local_rect(nxt).adjusted(3, 3, -3, -3)
            nxt_pen = QPen(QColor(56, 189, 248, 210), 2.5, Qt.PenStyle.DashLine)
            painter.setPen(nxt_pen)
            painter.setBrush(QColor(56, 189, 248, 24))
            painter.drawRoundedRect(nrect, 8, 8)
            self._draw_small_tag(
                painter,
                QPointF(nrect.right() - 4, nrect.bottom() + 2),
                f"下一步: {nxt.formula_str}",
                QColor(14, 116, 144, 215),
            )

        # 4. Draw CURRENT step highlight (high-visibility pulsing neon gold/emerald frame)
        cur = self._moves[self._step_idx]
        rect = self._move_local_rect(cur).adjusted(1.5, 1.5, -1.5, -1.5)
        pulse = 0.5 + 0.5 * math.sin(self._pulse_phase)

        # Outer soft glow
        glow_alpha = int(65 + 55 * pulse)
        glow_pen = QPen(QColor(250, 204, 21, glow_alpha), 9.0)
        glow_pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setPen(glow_pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(rect, 10, 10)

        # Subtle translucent tint on box (keeps numbers underneath crystal clear!)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(16, 185, 129, int(24 + 14 * pulse)))
        painter.drawRoundedRect(rect, 9, 9)

        # Crisp main border
        main_pen = QPen(QColor(253, 224, 71, 250), 3.2)
        main_pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setPen(main_pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(rect, 9, 9)

        # Corner L-brackets in bright emerald for instant eye tracking
        self._draw_corner_brackets(painter, rect, QColor(52, 211, 153, 255), length=min(14.0, rect.width() * 0.25, rect.height() * 0.25))

        # Highlight the specific active tiles inside the box (helpful when spanning empty cells!)
        cw = board_rect.width() / COLS
        ch = board_rect.height() / ROWS
        tile_pen = QPen(QColor(255, 255, 255, 200), 1.6)
        painter.setPen(tile_pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for tr, tc, _ in cur.tiles:
            trect = QRectF(
                board_rect.left() + tc * cw + 3,
                board_rect.top() + tr * ch + 3,
                cw - 6,
                ch - 6,
            )
            painter.drawRoundedRect(trect, 6, 6)

        # Diagonal drag guide arrow (press at top-left cell -> release at bottom-right cell)
        if self.show_drag_arrow:
            p_start = QPointF(board_rect.left() + (cur.c1 + 0.5) * cw, board_rect.top() + (cur.r1 + 0.5) * ch)
            p_end = QPointF(board_rect.left() + (cur.c2 + 0.5) * cw, board_rect.top() + (cur.r2 + 0.5) * ch)
            self._draw_drag_guide(painter, p_start, p_end)

        # Floating step badge right above (or below if at top row) the highlight box
        badge_text = f"#{cur.step_index}  {cur.formula_str}  (+{cur.score_gain})"
        badge_y = rect.top() - 16.0
        if badge_y < 16.0:
            badge_y = rect.bottom() + 18.0
        badge_x = max(72.0, min(self.width() - 72.0, rect.center().x()))
        self._draw_badge(painter, QPointF(badge_x, badge_y), badge_text, QColor(15, 23, 42, 235))

    def _draw_corner_brackets(self, painter: QPainter, r: QRectF, color: QColor, length: float) -> None:
        pen = QPen(color, 4.0)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        x0, y0, x1, y1 = r.left(), r.top(), r.right(), r.bottom()
        # Top-left
        painter.drawLine(QPointF(x0, y0 + length), QPointF(x0, y0))
        painter.drawLine(QPointF(x0, y0), QPointF(x0 + length, y0))
        # Top-right
        painter.drawLine(QPointF(x1 - length, y0), QPointF(x1, y0))
        painter.drawLine(QPointF(x1, y0), QPointF(x1, y0 + length))
        # Bottom-left
        painter.drawLine(QPointF(x0, y1 - length), QPointF(x0, y1))
        painter.drawLine(QPointF(x0, y1), QPointF(x0 + length, y1))
        # Bottom-right
        painter.drawLine(QPointF(x1 - length, y1), QPointF(x1, y1))
        painter.drawLine(QPointF(x1, y1), QPointF(x1, y1 - length))

    def _draw_drag_guide(self, painter: QPainter, start: QPointF, end: QPointF) -> None:
        dx = end.x() - start.x()
        dy = end.y() - start.y()
        dist = math.hypot(dx, dy)
        if dist < 6.0:
            return
        # Shorten endpoints slightly so digits remain completely unobstructed
        ux, uy = dx / dist, dy / dist
        margin = min(12.0, dist * 0.22)
        p1 = QPointF(start.x() + ux * margin, start.y() + uy * margin)
        p2 = QPointF(end.x() - ux * margin, end.y() - uy * margin)

        pen = QPen(QColor(253, 224, 71, 185), 2.2, Qt.PenStyle.DotLine)
        painter.setPen(pen)
        painter.drawLine(p1, p2)

        # Start dot
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(52, 211, 153, 225))
        painter.drawEllipse(p1, 4.0, 4.0)

        # Arrowhead at p2
        angle = math.atan2(dy, dx)
        head_len = 8.5
        a1 = angle + math.pi * 0.80
        a2 = angle - math.pi * 0.80
        path = QPainterPath()
        path.moveTo(p2)
        path.lineTo(p2.x() + head_len * math.cos(a1), p2.y() + head_len * math.sin(a1))
        path.lineTo(p2.x() + head_len * math.cos(a2), p2.y() + head_len * math.sin(a2))
        path.closeSubpath()
        painter.setBrush(QColor(253, 224, 71, 235))
        painter.drawPath(path)

    def _draw_badge(self, painter: QPainter, center: QPointF, text: str, bg: QColor) -> None:
        font = QFont("Microsoft YaHei UI", 10, QFont.Weight.Bold)
        painter.setFont(font)
        fm = QFontMetricsF(font)
        tw = fm.horizontalAdvance(text)
        th = fm.height()
        bw = tw + 18.0
        bh = th + 8.0
        rect = QRectF(center.x() - bw / 2.0, center.y() - bh / 2.0, bw, bh)

        painter.setPen(QPen(QColor(253, 224, 71, 220), 1.5))
        painter.setBrush(QBrush(bg))
        painter.drawRoundedRect(rect, bh / 2.0, bh / 2.0)

        painter.setPen(QColor(255, 255, 255, 250))
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)

    def _draw_small_tag(self, painter: QPainter, anchor: QPointF, text: str, bg: QColor) -> None:
        font = QFont("Microsoft YaHei UI", 8, QFont.Weight.DemiBold)
        painter.setFont(font)
        fm = QFontMetricsF(font)
        tw = fm.horizontalAdvance(text)
        th = fm.height()
        bw = tw + 10.0
        bh = th + 4.0
        x = max(4.0, min(self.width() - bw - 4.0, anchor.x() - bw))
        y = max(4.0, min(self.height() - bh - 4.0, anchor.y()))
        rect = QRectF(x, y, bw, bh)

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(bg))
        painter.drawRoundedRect(rect, 4.0, 4.0)
        painter.setPen(QColor(224, 242, 254, 240))
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)
