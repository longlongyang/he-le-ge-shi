"""
Interactive full-screen region selector (F6) for manually calibrating a board area.
Displays a frozen screenshot of the desktop with live grid lines preview while dragging,
and outputs exact physical screen coordinates (x, y, w, h).
"""
from __future__ import annotations

import ctypes
from typing import Optional, Tuple

import cv2
import numpy as np
from PyQt6.QtCore import QPoint, QRect, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap
from PyQt6.QtWidgets import QWidget

from vision.detector import COLS, ROWS

from .win32_utils import IS_WINDOWS, capture_full_screen_bgr

if IS_WINDOWS:
    _user32 = ctypes.windll.user32
    _HWND_TOPMOST = ctypes.c_void_p(-1)
    _SWP_SHOWWINDOW = 0x0040


class RegionSelectorOverlay(QWidget):
    """Fullscreen snip overlay emitting physical screen coordinates (x, y, w, h)."""

    region_selected = pyqtSignal(int, int, int, int)
    cancelled = pyqtSignal()

    def __init__(self, parent=None, *, rows=ROWS, cols=COLS, title="【合了个十】木质棋盘区域"):
        super().__init__(parent)
        self._rows, self._cols, self._title = rows, cols, title
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setCursor(Qt.CursorShape.CrossCursor)

        self._vrect: Tuple[int, int, int, int] = (0, 0, 1920, 1080)
        self._bg_pixmap: Optional[QPixmap] = None
        self._dragging: bool = False
        self._start: QPoint = QPoint()
        self._end: QPoint = QPoint()

    def start_capture(self) -> bool:
        img_bgr, vrect = capture_full_screen_bgr()
        if img_bgr is None:
            return False
        self._vrect = vrect
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
        self._bg_pixmap = QPixmap.fromImage(qimg)

        self._dragging = False
        self._start = QPoint()
        self._end = QPoint()

        self.show()
        if IS_WINDOWS:
            hwnd = int(self.winId())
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
                vrect[0],
                vrect[1],
                vrect[2],
                vrect[3],
                _SWP_SHOWWINDOW,
            )
        else:
            self.setGeometry(*vrect)
        self.activateWindow()
        self.raise_()
        self.update()
        return True

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Escape:
            self.hide()
            self.cancelled.emit()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = True
            self._start = event.position().toPoint()
            self._end = self._start
            self.update()
        elif event.button() == Qt.MouseButton.RightButton:
            self.hide()
            self.cancelled.emit()

    def mouseMoveEvent(self, event) -> None:
        if self._dragging:
            self._end = event.position().toPoint()
            self.update()

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._dragging:
            self._dragging = False
            self._end = event.position().toPoint()
            rect = QRect(self._start, self._end).normalized()
            self.hide()
            if rect.width() >= 60 and rect.height() >= 90:
                vx, vy, vw, vh = self._vrect
                sx = vw / float(max(1, self.width()))
                sy = vh / float(max(1, self.height()))
                px = int(round(vx + rect.left() * sx))
                py = int(round(vy + rect.top() * sy))
                pw = int(round(rect.width() * sx))
                ph = int(round(rect.height() * sy))
                self.region_selected.emit(px, py, pw, ph)
            else:
                self.cancelled.emit()

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        if self._bg_pixmap is not None:
            painter.drawPixmap(self.rect(), self._bg_pixmap)

        # Dark scrim
        painter.fillRect(self.rect(), QColor(0, 0, 0, 125))

        # Top instruction banner
        banner = QRect(self.width() // 2 - 260, 24, 520, 42)
        painter.setPen(QPen(QColor(52, 211, 153, 220), 1.5))
        painter.setBrush(QColor(15, 23, 42, 220))
        painter.drawRoundedRect(banner, 10, 10)
        painter.setPen(QColor(255, 255, 255))
        painter.setFont(QFont("Microsoft YaHei UI", 11, QFont.Weight.Bold))
        painter.drawText(
            banner,
            Qt.AlignmentFlag.AlignCenter,
            f"请按住左键框选{self._title}  |  右键或 ESC 取消",
        )

        if self._dragging:
            sel = QRect(self._start, self._end).normalized()
            if sel.width() > 4 and sel.height() > 4 and self._bg_pixmap is not None:
                # Reveal clear un-darkened pixels inside selection
                sx = self._bg_pixmap.width() / float(max(1, self.width()))
                sy = self._bg_pixmap.height() / float(max(1, self.height()))
                src = QRect(
                    int(sel.left() * sx),
                    int(sel.top() * sy),
                    int(sel.width() * sx),
                    int(sel.height() * sy),
                )
                painter.drawPixmap(sel, self._bg_pixmap, src)

                # Preview grid lines inside selection
                grid_pen = QPen(QColor(56, 189, 248, 125), 1.0, Qt.PenStyle.DotLine)
                painter.setPen(grid_pen)
                for c in range(1, self._cols):
                    x = int(sel.left() + sel.width() * c / self._cols)
                    painter.drawLine(x, sel.top(), x, sel.bottom())
                for r in range(1, self._rows):
                    y = int(sel.top() + sel.height() * r / self._rows)
                    painter.drawLine(sel.left(), y, sel.right(), y)

                # Bright emerald border
                painter.setPen(QPen(QColor(52, 211, 153, 245), 2.5))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawRect(sel)
