"""The overlay and the offline screenshot preview share the same hint drawing."""

from __future__ import annotations

import math

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QImage, QPainter, QPen, QPolygonF
from PyQt6.QtWidgets import QWidget

from app.overlay import place_overlay

from .solver import COLS, ROWS, Move
from .vision import Reading, Rect


class BoardView(QWidget):
    def __init__(self, overlay: bool = False):
        super().__init__()
        self.move: Move | None = None
        self.board = b""
        self.icons: dict[int, QImage] = {}
        self.excluded = False
        if overlay:
            self.setWindowFlags(
                Qt.WindowType.FramelessWindowHint
                | Qt.WindowType.WindowStaysOnTopHint
                | Qt.WindowType.Tool
                | Qt.WindowType.WindowTransparentForInput
            )
            self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
            self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
            self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)

    def show_hint(self, rect: Rect, move: Move) -> None:
        self.move = move
        self.excluded = place_overlay(self, rect)

    def load_icons(self, reading: Reading) -> None:
        self.icons.clear()
        for label in set(reading.board) - {0}:
            face = reading.faces[label - 1]
            h, w = face.shape[:2]
            self.icons[label] = QImage(face.data, w, h, face.strides[0], QImage.Format.Format_BGR888).copy()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width() / COLS, self.height() / ROWS
        unit = min(w, h)

        def cell(i: int) -> QRectF:
            row, col = divmod(i, COLS)
            return QRectF(col * w, row * h, w, h)

        if self.icons:
            p.fillRect(self.rect(), QColor("#0a1322"))
            for i, label in enumerate(self.board):
                if label:
                    p.drawImage(cell(i).adjusted(1, 1, -1, -1), self.icons[label])
                else:
                    p.fillRect(cell(i).adjusted(1, 1, -1, -1), QColor("#192941"))

        m = self.move
        if m is None:
            return
        start, end, target = (cell(i).center() for i in (m.source, m.landing, m.target))
        p.setPen(QPen(QColor("#f59e0b"), 2.2, Qt.PenStyle.DashLine))
        p.drawLine(end, target)
        if m.slide:
            angle = math.atan2(end.y() - start.y(), end.x() - start.x())
            wings = [
                end - QPointF(math.cos(angle + a), math.sin(angle + a)) * (0.36 * unit) for a in (-0.52, 0.52)
            ]
            for color, width in (("#0c2337", 6), ("#4cdeff", 3)):
                p.setPen(QPen(QColor(color), width))
                p.drawLine(start, end)
                p.drawPolyline(QPolygonF([wings[0], end, wings[1]]))
            p.setPen(QPen(QColor("#4cdeff"), 2, Qt.PenStyle.DashLine))
            p.drawRoundedRect(cell(m.landing).adjusted(2, 2, -2, -2), 5, 5)

        for index, color in ((m.source, "#00f5a0"), (m.target, "#ffb400")):
            area = cell(index).adjusted(3, 3, -3, -3)
            p.setPen(QPen(QColor("#0c2337"), 6))
            p.drawRoundedRect(area, 5, 5)
            p.setPen(QPen(QColor(color), 3))
            p.drawRoundedRect(area, 5, 5)
