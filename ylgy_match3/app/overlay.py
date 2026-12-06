"""
Transparent click-through HUD overlay rendered directly over the PC WeChat
'羊了个羊' window. Highlights optimal click chains (① → ② → ③), prop button
triggers (移出 / 撤回 / 洗牌), and optional icon-cluster verification badges.
"""
from __future__ import annotations

import ctypes
import math
from typing import Dict, List, Optional, Tuple

from PyQt6.QtCore import QPointF, QRectF, Qt, QTimer
from PyQt6.QtGui import QBrush, QColor, QFont, QFontMetricsF, QPainter, QPainterPath, QPen
from PyQt6.QtWidgets import QWidget

from app.win32_utils import IS_WINDOWS, configure_overlay_window

from ..solver import CardNode, Match3Decision, SolverActionKind
from ..vision import DetectedBoardState, GameLayout

if IS_WINDOWS:
    _user32 = ctypes.windll.user32
    _HWND_TOPMOST = ctypes.c_void_p(-1)
    _SWP_NOACTIVATE = 0x0010
    _SWP_SHOWWINDOW = 0x0040

# Distinct high-contrast colors for icon cluster debug labels (T1..T16)
_CLUSTER_COLORS = [
    QColor(248, 113, 113), QColor(251, 146, 60), QColor(250, 204, 21), QColor(74, 222, 128),
    QColor(45, 212, 191), QColor(56, 189, 248), QColor(129, 140, 248), QColor(192, 132, 252),
    QColor(244, 114, 182), QColor(163, 230, 53), QColor(34, 211, 238), QColor(253, 186, 116),
    QColor(167, 139, 250), QColor(251, 113, 133), QColor(52, 211, 153), QColor(96, 165, 250),
]

_PROP_LABELS = {
    SolverActionKind.PROP_MOVE_OUT: ("move_out", "使用【移出 3 张】"),
    SolverActionKind.PROP_SHUFFLE: ("shuffle", "使用【洗牌】"),
    SolverActionKind.PROP_UNDO: ("undo", "使用【撤回】"),
}


class Match3OverlayWindow(QWidget):
    """Click-through translucent guidance layer for '羊了个羊'."""

    PAD_PHYS = 36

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

        self._layout: Optional[GameLayout] = None
        self._state: Optional[DetectedBoardState] = None
        self._decision: Optional[Match3Decision] = None
        self._phys_origin: Tuple[int, int] = (0, 0)
        self._phys_size: Tuple[int, int] = (460, 860)

        self.overlay_visible: bool = True
        self.show_plan_chain: bool = True
        self.show_debug_clusters: bool = False
        self.show_zone_roles: bool = False
        self._capture_excluded: bool = False

        self._pulse_phase: float = 0.0
        self._timer = QTimer(self)
        self._timer.setInterval(40)
        self._timer.timeout.connect(self._on_pulse)
        self._timer.start()

    @property
    def is_capture_excluded(self) -> bool:
        return self._capture_excluded

    def _on_pulse(self) -> None:
        if self.isVisible() and self._decision is not None:
            self._pulse_phase = (self._pulse_phase + 0.17) % (2.0 * math.pi)
            self.update()

    def sync_geometry(self, layout: GameLayout) -> None:
        self._layout = layout
        cx, cy, cw, ch = layout.canvas_rect
        pad = self.PAD_PHYS
        ox, oy = cx - pad, cy - pad
        ow, oh = max(120, cw + 2 * pad), max(160, ch + 2 * pad)
        self._phys_origin = (ox, oy)
        self._phys_size = (ow, oh)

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
                ow,
                oh,
                _SWP_NOACTIVATE | (_SWP_SHOWWINDOW if self.overlay_visible else 0),
            )
        else:
            self.setGeometry(ox, oy, ow, oh)

        if self.overlay_visible:
            self.show()
        else:
            self.hide()
        self.update()

    def update_recommendation(
        self,
        state: DetectedBoardState,
        decision: Optional[Match3Decision],
    ) -> None:
        self._state = state
        self._decision = decision
        self.sync_geometry(state.layout)

    def set_overlay_visible(self, visible: bool) -> None:
        self.overlay_visible = visible
        if visible and self._layout is not None:
            self.show()
            hwnd = int(self.winId())
            self._capture_excluded = configure_overlay_window(hwnd, exclude_from_capture=True)
            self.update()
        else:
            self.hide()

    def _p2l(self, px: float, py: float) -> Tuple[float, float]:
        ox, oy = self._phys_origin
        pw, ph = self._phys_size
        sx = self.width() / float(max(1, pw))
        sy = self.height() / float(max(1, ph))
        return (px - ox) * sx, (py - oy) * sy

    def _rect_p2l(self, x: float, y: float, w: float, h: float) -> QRectF:
        x0, y0 = self._p2l(x, y)
        x1, y1 = self._p2l(x + w, y + h)
        return QRectF(x0, y0, x1 - x0, y1 - y0)

    def paintEvent(self, _event) -> None:
        if not self.overlay_visible or self._layout is None:
            return

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        # Subtle tray frame indicator so user confirms alignment
        tx, ty, tw, th = self._layout.tray_rect
        tray_r = self._rect_p2l(tx, ty, tw, th)
        painter.setPen(QPen(QColor(52, 211, 153, 120), 1.5, Qt.PenStyle.DashLine))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(tray_r, 6, 6)

        if self._state is None:
            return

        # Optional Clear-Zone (待消区) vs Resource-Zone (资源区) live visualization
        if self.show_zone_roles and not self.show_debug_clusters:
            z_font = QFont("Microsoft YaHei UI", 7, QFont.Weight.Bold)
            painter.setFont(z_font)
            for card in self._state.cards:
                if not card.clickable or card.rect is None:
                    continue
                cr = self._rect_p2l(*card.rect)
                is_res = card.zone.is_resource
                border_col = QColor(56, 189, 248, 190) if is_res else QColor(251, 146, 60, 175)
                fill_col = QColor(14, 116, 144, 34) if is_res else QColor(234, 88, 12, 18)
                painter.setPen(QPen(border_col, 1.8, Qt.PenStyle.DashLine if is_res else Qt.PenStyle.SolidLine))
                painter.setBrush(fill_col)
                painter.drawRoundedRect(cr, 4, 4)

                tag_r = QRectF(cr.left() + 1, cr.bottom() - 14, 15, 13)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(14, 116, 144, 220) if is_res else QColor(194, 65, 12, 220))
                painter.drawRoundedRect(tag_r, 3, 3)
                painter.setPen(QColor(255, 255, 255))
                painter.drawText(tag_r, Qt.AlignmentFlag.AlignCenter, "资" if is_res else "待")

        # Optional debug visualization of all detected bright/dark cards & cluster IDs
        if self.show_debug_clusters:
            dbg_font = QFont("Segoe UI", 8, QFont.Weight.Bold)
            painter.setFont(dbg_font)
            for card in self._state.cards:
                if card.rect is None:
                    continue
                cr = self._rect_p2l(*card.rect)
                if card.clickable:
                    is_res = card.zone.is_resource
                    col = _CLUSTER_COLORS[(card.type_id - 1) % len(_CLUSTER_COLORS)] if card.type_id > 0 else QColor(200, 200, 200)
                    painter.setPen(QPen(col, 1.8, Qt.PenStyle.DashLine if is_res else Qt.PenStyle.SolidLine))
                    painter.setBrush(QColor(14, 116, 144, 28) if is_res else Qt.BrushStyle.NoBrush)
                    painter.drawRoundedRect(cr, 4, 4)
                    badge = QRectF(cr.left() + 2, cr.top() + 2, 26, 14)
                    painter.setPen(Qt.PenStyle.NoPen)
                    painter.setBrush(QColor(14, 116, 144, 215) if is_res else QColor(15, 23, 42, 210))
                    painter.drawRoundedRect(badge, 3, 3)
                    painter.setPen(col)
                    prefix = "资" if is_res else "T"
                    painter.drawText(badge, Qt.AlignmentFlag.AlignCenter, f"{prefix}{card.type_id}")
                else:
                    painter.setPen(QPen(QColor(148, 163, 184, 110), 1.0, Qt.PenStyle.DotLine))
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.drawRoundedRect(cr, 4, 4)

            # Tray type badges
            t_idx = 0
            for s_idx, occ in enumerate(self._state.tray_slot_occupied):
                if occ and t_idx < len(self._state.tray_types):
                    tid = self._state.tray_types[t_idx]
                    t_idx += 1
                    sr = self._rect_p2l(*self._layout.slot_rects[s_idx])
                    col = _CLUSTER_COLORS[(tid - 1) % len(_CLUSTER_COLORS)]
                    badge = QRectF(sr.left() + 2, sr.bottom() - 16, 22, 14)
                    painter.setPen(Qt.PenStyle.NoPen)
                    painter.setBrush(QColor(15, 23, 42, 210))
                    painter.drawRoundedRect(badge, 3, 3)
                    painter.setPen(col)
                    painter.drawText(badge, Qt.AlignmentFlag.AlignCenter, f"T{tid}")

        if self._decision is None:
            return

        pulse = 0.5 + 0.5 * math.sin(self._pulse_phase)

        # Case 1: Prop button highlight (移出 / 撤回 / 洗牌)
        if self._decision.action_kind in _PROP_LABELS:
            prop_key, label = _PROP_LABELS[self._decision.action_kind]
            pos = self._layout.prop_centers.get(prop_key)
            if pos is not None:
                lx, ly = self._p2l(pos[0], pos[1])
                rad = max(24.0, (self._layout.card_w * 0.72) * (self.width() / float(max(1, self._phys_size[0]))))
                glow = QPen(QColor(251, 146, 60, int(90 + 90 * pulse)), 8.0)
                painter.setPen(glow)
                painter.setBrush(QColor(251, 146, 60, 35))
                painter.drawEllipse(QPointF(lx, ly), rad, rad * 0.75)
                painter.setPen(QPen(QColor(254, 240, 138, 250), 3.0))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawEllipse(QPointF(lx, ly), rad, rad * 0.75)
                self._draw_pill(painter, QPointF(lx, ly - rad - 12), label, QColor(180, 83, 9, 240))
            return

        # Case 2: Card click recommendation chain (① → ② → ③)
        if self._decision.action_kind == SolverActionKind.CLICK_CARD:
            id_map: Dict[int, CardNode] = {c.card_id: c for c in self._state.cards}
            plan = self._decision.plan_card_ids[:3] if self.show_plan_chain else self._decision.plan_card_ids[:1]
            centers: List[QPointF] = []

            # Draw step #2 and #3 previews first
            for idx in range(len(plan) - 1, 0, -1):
                card = id_map.get(plan[idx])
                if card is None or card.rect is None:
                    continue
                cr = self._rect_p2l(*card.rect).adjusted(2, 2, -2, -2)
                painter.setPen(QPen(QColor(56, 189, 248, 220), 2.5, Qt.PenStyle.DashLine))
                painter.setBrush(QColor(56, 189, 248, 28))
                painter.drawRoundedRect(cr, 7, 7)
                self._draw_num_badge(painter, cr.topRight() + QPointF(-4, 4), str(idx + 1), QColor(2, 132, 199, 235))

            # Collect chain centers in forward order for arrows
            for cid in plan:
                c = id_map.get(cid)
                if c is not None and c.rect is not None:
                    centers.append(self._rect_p2l(*c.rect).center())

            # Connecting arrows between planned steps
            if len(centers) >= 2:
                pen = QPen(QColor(56, 189, 248, 180), 2.0, Qt.PenStyle.DotLine)
                painter.setPen(pen)
                for i in range(len(centers) - 1):
                    painter.drawLine(centers[i], centers[i + 1])

            # Draw primary recommended card #1 with bright pulsing gold/emerald glow!
            primary = id_map.get(plan[0]) if plan else None
            if primary is not None and primary.rect is not None:
                cr = self._rect_p2l(*primary.rect).adjusted(-1, -1, 1, 1)
                glow_pen = QPen(QColor(250, 204, 21, int(75 + 65 * pulse)), 9.0)
                glow_pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
                painter.setPen(glow_pen)
                painter.setBrush(QColor(16, 185, 129, int(26 + 16 * pulse)))
                painter.drawRoundedRect(cr, 8, 8)

                painter.setPen(QPen(QColor(254, 240, 138, 255), 3.4))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawRoundedRect(cr, 8, 8)

                self._draw_num_badge(painter, cr.topLeft() + QPointF(4, 4), "1", QColor(5, 150, 105, 250))
                tag = "必胜清场!" if self._decision.can_clear_all else "最佳点击"
                self._draw_pill(
                    painter,
                    QPointF(cr.center().x(), max(16.0, cr.top() - 15.0)),
                    f"① {tag}",
                    QColor(15, 23, 42, 235),
                )

    def _draw_num_badge(self, painter: QPainter, center: QPointF, text: str, bg: QColor) -> None:
        r = 11.0
        painter.setPen(QPen(QColor(255, 255, 255, 240), 1.6))
        painter.setBrush(QBrush(bg))
        painter.drawEllipse(center, r, r)
        painter.setFont(QFont("Segoe UI", 9, QFont.Weight.ExtraBold))
        painter.setPen(QColor(255, 255, 255))
        painter.drawText(QRectF(center.x() - r, center.y() - r, 2 * r, 2 * r), Qt.AlignmentFlag.AlignCenter, text)

    def _draw_pill(self, painter: QPainter, center: QPointF, text: str, bg: QColor) -> None:
        font = QFont("Microsoft YaHei UI", 9, QFont.Weight.Bold)
        painter.setFont(font)
        fm = QFontMetricsF(font)
        bw = fm.horizontalAdvance(text) + 16.0
        bh = fm.height() + 6.0
        cx = max(bw / 2.0 + 4.0, min(self.width() - bw / 2.0 - 4.0, center.x()))
        cy = max(bh / 2.0 + 4.0, min(self.height() - bh / 2.0 - 4.0, center.y()))
        rect = QRectF(cx - bw / 2.0, cy - bh / 2.0, bw, bh)
        painter.setPen(QPen(QColor(253, 224, 71, 220), 1.4))
        painter.setBrush(QBrush(bg))
        painter.drawRoundedRect(rect, bh / 2.0, bh / 2.0)
        painter.setPen(QColor(255, 255, 255))
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)
