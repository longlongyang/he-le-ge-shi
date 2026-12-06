"""
Floating always-on-top Control HUD for '羊了个羊' Main Match-3 Mode.
Supports:
  - F5: Single-step live scan & optimal click recommendation overlay
  - F6: Manual game window/canvas snip calibration
  - F7: Show / hide click-through transparent overlay
  - F9: Start / Emergency-Stop full-auto human-paced closed-loop play (with auto props!)
  - Live visual follow mode (auto-refreshes recommendation as you click manually)
  - Built-in interactive multi-layer simulator & screenshot CV tester
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
from PyQt6.QtCore import QPoint, Qt, QTimer
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from app.control_panel import WinHotkeyFilter
from app.region_selector import RegionSelectorOverlay
from app.win32_utils import (
    IS_WINDOWS,
    VK_F5,
    VK_F6,
    VK_F7,
    VK_F9,
    capture_full_screen_bgr,
    capture_region_bgr,
    find_game_windows,
    register_hotkey,
    unregister_hotkey,
)

from ..solver import Match3Decision, PropAvailability, SolverActionKind, decide_next_action
from ..vision import DetectedBoardState, GameLayout, IconBank, detect_board_state, detect_game_layout
from .auto_player import Match3AutoPlayerWorker
from .overlay import Match3OverlayWindow
from .simulator_dialog import Match3SimulatorDialog

HK_M3_SCAN = 2001
HK_M3_SELECT = 2002
HK_M3_TOGGLE = 2003
HK_M3_AUTO = 2004


class Match3ControlPanel(QWidget):
    """Compact sleek dark floating HUD for '羊了个羊' main 3-match mode."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("🐑 羊了个羊 · 三消通关助手")
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Window
        )
        self.setFixedWidth(332)
        self._drag_offset: Optional[QPoint] = None

        self._icon_bank = IconBank()
        self._overlay = Match3OverlayWindow()
        self._selector = RegionSelectorOverlay()
        self._selector.region_selected.connect(self._on_manual_region_selected)
        self._selector.cancelled.connect(self._on_manual_region_cancelled)
        self._sim_dialog: Optional[Match3SimulatorDialog] = None

        self._manual_box: Optional[Tuple[int, int, int, int]] = None
        self._layout: Optional[GameLayout] = None
        self._last_state: Optional[DetectedBoardState] = None
        self._last_decision: Optional[Match3Decision] = None
        self._auto_worker: Optional[Match3AutoPlayerWorker] = None

        # Continuous visual-follow timer (for manual clickers who want live updated hints)
        self._follow_timer = QTimer(self)
        self._follow_timer.setInterval(450)
        self._follow_timer.timeout.connect(self._poll_follow)

        self._build_ui()
        self._apply_style()

        self._hk_filter = WinHotkeyFilter(self._on_global_hotkey)
        app = QApplication.instance()
        if app is not None:
            app.installNativeEventFilter(self._hk_filter)
        self._hotkeys_registered = False

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if IS_WINDOWS and not self._hotkeys_registered:
            hwnd = int(self.winId())
            register_hotkey(hwnd, HK_M3_SCAN, 0, VK_F5)
            register_hotkey(hwnd, HK_M3_SELECT, 0, VK_F6)
            register_hotkey(hwnd, HK_M3_TOGGLE, 0, VK_F7)
            register_hotkey(hwnd, HK_M3_AUTO, 0, VK_F9)
            self._hotkeys_registered = True

    def closeEvent(self, event) -> None:
        self.stop_auto_play("窗口关闭")
        self._follow_timer.stop()
        if IS_WINDOWS and self._hotkeys_registered:
            hwnd = int(self.winId())
            for hk in (HK_M3_SCAN, HK_M3_SELECT, HK_M3_TOGGLE, HK_M3_AUTO):
                unregister_hotkey(hwnd, hk)
            self._hotkeys_registered = False
        self._overlay.close()
        self._selector.close()
        if self._sim_dialog is not None:
            self._sim_dialog.close()
        super().closeEvent(event)

    def _apply_style(self) -> None:
        self.setStyleSheet(
            """
            QWidget {
                background-color: #0f172a;
                color: #f8fafc;
                font-family: 'Microsoft YaHei UI', 'Segoe UI', sans-serif;
            }
            QFrame#shell {
                background-color: #0f172a;
                border: 1.5px solid #334155;
                border-radius: 12px;
            }
            QFrame#card {
                background-color: #1e293b;
                border: 1px solid #334155;
                border-radius: 9px;
            }
            QLabel#title { color: #fde047; font-size: 14px; font-weight: 800; }
            QLabel#big { color: #34d399; font-size: 18px; font-weight: 800; }
            QLabel#rec { color: #fef08a; font-size: 13px; font-weight: 700; }
            QLabel#muted { color: #94a3b8; font-size: 11px; }
            QPushButton {
                background-color: #1e293b; color: #f1f5f9; border: 1px solid #334155;
                border-radius: 7px; padding: 7px 9px; font-size: 12px; font-weight: 600;
            }
            QPushButton:hover { background-color: #334155; border-color: #38bdf8; }
            QPushButton#primary {
                background-color: #059669; border-color: #10b981;
                color: #ffffff; font-size: 13px; font-weight: 700; padding: 9px 12px;
            }
            QPushButton#primary:hover { background-color: #10b981; }
            QPushButton#autoBtn {
                background-color: #b45309; border-color: #f59e0b;
                color: #ffffff; font-size: 12px; font-weight: 700; padding: 8px 10px;
            }
            QPushButton#autoBtn:hover { background-color: #d97706; }
            QPushButton#autoBtn[running="true"] { background-color: #b91c1c; border-color: #ef4444; }
            QPushButton#autoBtn[running="true"]:hover { background-color: #dc2626; }
            QPushButton#iconBtn {
                background-color: transparent; border: none; color: #94a3b8;
                font-size: 14px; padding: 2px 6px;
            }
            QPushButton#iconBtn:hover { color: #ffffff; background-color: #334155; }
            QComboBox {
                background-color: #1e293b; color: #f8fafc; border: 1px solid #334155;
                border-radius: 6px; padding: 4px 8px; font-size: 12px;
            }
            QCheckBox { color: #cbd5e1; font-size: 12px; spacing: 5px; }
            """
        )

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        shell = QFrame()
        shell.setObjectName("shell")
        outer.addWidget(shell)

        lay = QVBoxLayout(shell)
        lay.setContentsMargins(12, 10, 12, 12)
        lay.setSpacing(8)

        # Header
        hdr = QHBoxLayout()
        title = QLabel("🐑 羊了个羊 · 三消通关助手")
        title.setObjectName("title")
        btn_min = QPushButton("—")
        btn_min.setObjectName("iconBtn")
        btn_min.setFixedSize(26, 24)
        btn_min.clicked.connect(self.showMinimized)
        btn_close = QPushButton("✕")
        btn_close.setObjectName("iconBtn")
        btn_close.setFixedSize(26, 24)
        btn_close.clicked.connect(self.close)
        hdr.addWidget(title)
        hdr.addStretch()
        hdr.addWidget(btn_min)
        hdr.addWidget(btn_close)
        lay.addLayout(hdr)

        # Primary Scan button
        self._btn_scan = QPushButton("🔍  扫描当前牌堆并推荐最佳点法 (F5)")
        self._btn_scan.setObjectName("primary")
        self._btn_scan.clicked.connect(self.scan_and_recommend)
        lay.addWidget(self._btn_scan)

        # Full-Auto Play row
        auto_row = QHBoxLayout()
        auto_row.setSpacing(6)
        self._btn_auto = QPushButton("🤖 全自动拟人通关 (F9)")
        self._btn_auto.setObjectName("autoBtn")
        self._btn_auto.setProperty("running", False)
        self._btn_auto.clicked.connect(self.toggle_auto_play)
        self._combo_speed = QComboBox()
        self._combo_speed.addItem("🚀 高速 5-6次/秒", 0.22)
        self._combo_speed.addItem("⚡ 稍快冲关", 0.72)
        self._combo_speed.addItem("🧑 稳健拟人", 1.00)
        self._combo_speed.addItem("🐢 悠闲慢速", 1.35)
        self._combo_speed.setCurrentIndex(2)
        self._combo_speed.setToolTip("高速档支持对可见三连组合进行 5~6 次/秒连点爆发，爆发结束后自动等待动画静止防误判")
        auto_row.addWidget(self._btn_auto, 1)
        auto_row.addWidget(self._combo_speed)
        lay.addLayout(auto_row)

        # Live status card
        card = QFrame()
        card.setObjectName("card")
        clay = QVBoxLayout(card)
        clay.setContentsMargins(10, 8, 10, 8)
        clay.setSpacing(4)

        top_stat = QHBoxLayout()
        self._lbl_tray = QLabel("卡槽 0 / 7")
        self._lbl_tray.setObjectName("big")
        self._lbl_counts = QLabel("亮牌 0 · 暗牌 0")
        self._lbl_counts.setObjectName("muted")
        top_stat.addWidget(self._lbl_tray)
        top_stat.addStretch()
        top_stat.addWidget(self._lbl_counts)
        clay.addLayout(top_stat)

        self._lbl_rec = QLabel("打开 PC 微信《羊了个羊》后按 F5 识别，或按 F9 直接全自动通关")
        self._lbl_rec.setObjectName("rec")
        self._lbl_rec.setWordWrap(True)
        clay.addWidget(self._lbl_rec)
        lay.addWidget(card)

        # Power-up hosting bar
        prop_box = QFrame()
        prop_box.setObjectName("card")
        play = QVBoxLayout(prop_box)
        play.setContentsMargins(9, 7, 9, 7)
        play.setSpacing(5)
        p_hdr = QHBoxLayout()
        self._chk_auto_props = QCheckBox("🛠 危急时自动托管道具")
        self._chk_auto_props.setChecked(True)
        btn_reset = QPushButton("重置新局")
        btn_reset.setFixedHeight(24)
        btn_reset.setStyleSheet("padding: 2px 8px; font-size: 11px;")
        btn_reset.clicked.connect(self.reset_round)
        p_hdr.addWidget(self._chk_auto_props)
        p_hdr.addStretch()
        p_hdr.addWidget(btn_reset)
        play.addLayout(p_hdr)

        p_row = QHBoxLayout()
        self._chk_prop_moveout = QCheckBox("移出可用")
        self._chk_prop_moveout.setChecked(True)
        self._chk_prop_shuffle = QCheckBox("洗牌可用")
        self._chk_prop_shuffle.setChecked(True)
        self._chk_prop_undo = QCheckBox("撤回可用")
        self._chk_prop_undo.setChecked(True)
        p_row.addWidget(self._chk_prop_moveout)
        p_row.addWidget(self._chk_prop_shuffle)
        p_row.addWidget(self._chk_prop_undo)
        play.addLayout(p_row)
        lay.addWidget(prop_box)

        # Tool buttons
        tools = QHBoxLayout()
        tools.setSpacing(6)
        self._btn_select = QPushButton("🎯 框选窗口 (F6)")
        self._btn_select.clicked.connect(self.start_region_select)
        self._btn_toggle = QPushButton("👁 隐藏提示 (F7)")
        self._btn_toggle.clicked.connect(self.toggle_overlay)
        tools.addWidget(self._btn_select)
        tools.addWidget(self._btn_toggle)
        lay.addLayout(tools)

        # Options row
        opt_row = QHBoxLayout()
        self._chk_follow = QCheckBox("⚡ 实时跟随")
        self._chk_follow.setChecked(False)
        self._chk_follow.toggled.connect(self._on_follow_toggled)
        self._chk_zones = QCheckBox("🛡 待消/资源区")
        self._chk_zones.setChecked(True)
        self._chk_zones.setToolTip("橙框[待]=动态待消区(优先削深层)，蓝虚框[资]=动态资源区(万不得已才用)")
        self._chk_zones.toggled.connect(self._on_debug_toggled)
        self._chk_debug = QCheckBox("🔢 图标分组")
        self._chk_debug.setChecked(False)
        self._chk_debug.toggled.connect(self._on_debug_toggled)
        opt_row.addWidget(self._chk_follow)
        opt_row.addWidget(self._chk_zones)
        opt_row.addWidget(self._chk_debug)
        lay.addLayout(opt_row)

        # Simulator / Screenshot test button
        btn_sim = QPushButton("🎮 打开 AI 通关模拟器 / 实机截图测试")
        btn_sim.clicked.connect(self.open_simulator)
        lay.addWidget(btn_sim)

        self._lbl_status = QLabel("就绪 | F5识别 F6框选 F7显隐 F9全自动/急停（晃动鼠标亦可急停）")
        self._lbl_status.setObjectName("muted")
        self._lbl_status.setWordWrap(True)
        lay.addWidget(self._lbl_status)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()

    def mouseMoveEvent(self, event) -> None:
        if self._drag_offset is not None and (event.buttons() & Qt.MouseButton.LeftButton):
            self.move(event.globalPosition().toPoint() - self._drag_offset)

    def mouseReleaseEvent(self, _event) -> None:
        self._drag_offset = None

    def keyPressEvent(self, event) -> None:
        k = event.key()
        if k == Qt.Key.Key_F5:
            self.scan_and_recommend()
        elif k == Qt.Key.Key_F6:
            self.start_region_select()
        elif k == Qt.Key.Key_F7:
            self.toggle_overlay()
        elif k == Qt.Key.Key_F9:
            self.toggle_auto_play()
        elif k == Qt.Key.Key_Escape and self.is_auto_playing():
            self.stop_auto_play("按 ESC 紧急停止")

    def _on_global_hotkey(self, hk_id: int) -> None:
        if hk_id == HK_M3_AUTO:
            self.toggle_auto_play()
            return
        if self.is_auto_playing():
            if hk_id == HK_M3_TOGGLE:
                self.toggle_overlay()
            return
        if hk_id == HK_M3_SCAN:
            self.scan_and_recommend()
        elif hk_id == HK_M3_SELECT:
            self.start_region_select()
        elif hk_id == HK_M3_TOGGLE:
            self.toggle_overlay()

    def _current_props(self) -> PropAvailability:
        return PropAvailability(
            move_out=self._chk_prop_moveout.isChecked(),
            undo=self._chk_prop_undo.isChecked(),
            shuffle=self._chk_prop_shuffle.isChecked(),
        )

    def _sync_prop_checkboxes(self, props: PropAvailability) -> None:
        self._chk_prop_moveout.setChecked(props.move_out)
        self._chk_prop_undo.setChecked(props.undo)
        self._chk_prop_shuffle.setChecked(props.shuffle)

    def reset_round(self) -> None:
        self.stop_auto_play("重置新局")
        self._icon_bank.reset()
        self._chk_prop_moveout.setChecked(True)
        self._chk_prop_shuffle.setChecked(True)
        self._chk_prop_undo.setChecked(True)
        self._lbl_status.setText("已清空图标聚类库并重置本局道具次数（移出/洗牌/撤回各 1 次）")

    def _on_debug_toggled(self, _checked: bool = False) -> None:
        self._overlay.show_zone_roles = self._chk_zones.isChecked()
        self._overlay.show_debug_clusters = self._chk_debug.isChecked()
        self._overlay.update()

    def _on_follow_toggled(self, checked: bool) -> None:
        if checked and not self.is_auto_playing() and self._layout is not None:
            self._follow_timer.start()
        else:
            self._follow_timer.stop()

    def toggle_overlay(self) -> None:
        vis = not self._overlay.overlay_visible
        self._overlay.set_overlay_visible(vis)
        self._btn_toggle.setText("👁 隐藏提示 (F7)" if vis else "👁 显示提示 (F7)")

    def start_region_select(self) -> None:
        self._follow_timer.stop()
        was_vis = self._overlay.overlay_visible
        self._overlay.hide()
        self.hide()
        QApplication.processEvents()
        ok = self._selector.start_capture()
        if not ok:
            self.show()
            if was_vis and self._layout is not None:
                self._overlay.show()
            self._lbl_status.setText("截屏失败，请重试。")

    def _on_manual_region_selected(self, x: int, y: int, w: int, h: int) -> None:
        self._manual_box = (x, y, w, h)
        self._layout = None
        self.show()
        self._lbl_status.setText(f"已锁定游戏区域 ({x},{y}) {w}×{h}，正在识别...")
        self.scan_and_recommend()

    def _on_manual_region_cancelled(self) -> None:
        self.show()
        if self._layout is not None and self._overlay.overlay_visible:
            self._overlay.show()

    def _locate_and_capture(self) -> Tuple[Optional[np.ndarray], Optional[GameLayout], Tuple[int, int]]:
        need_hide = self._overlay.isVisible() and not self._overlay.is_capture_excluded
        if need_hide:
            self._overlay.hide()
            QApplication.processEvents()
        try:
            # 1. Manual box
            if self._manual_box is not None:
                mx, my, mw, mh = self._manual_box
                img = capture_region_bgr(mx, my, mw, mh)
                if img is not None:
                    lay = detect_game_layout(img, manual_box=(0, 0, mw, mh))
                    if lay is not None:
                        return img, self._offset_layout(lay, mx, my), (mx, my)

            # 2. Candidate WeChat Mini-Game windows (strictly require valid tray+grass layout!)
            best_win_cand = None
            for _title, (wx, wy, ww, wh) in find_game_windows():
                img = capture_region_bgr(wx, wy, ww, wh)
                if img is None:
                    continue
                lay = detect_game_layout(img)
                if lay is not None and lay.confidence >= 0.85:
                    best_win_cand = (img, self._offset_layout(lay, wx, wy), (wx, wy))
                    break
            if best_win_cand is not None:
                return best_win_cand

            # 3. Full virtual desktop auto-scan (finds the game window even if window title is blank!)
            img, (vx, vy, _vw, _vh) = capture_full_screen_bgr()
            if img is None:
                return None, None, (0, 0)
            lay = detect_game_layout(img)
            if lay is None:
                return img, None, (vx, vy)
            return img, self._offset_layout(lay, vx, vy), (vx, vy)
        finally:
            if need_hide and self._overlay.overlay_visible:
                self._overlay.show()

    @staticmethod
    def _offset_layout(lay: GameLayout, ox: int, oy: int) -> GameLayout:
        return GameLayout(
            canvas_rect=(lay.canvas_rect[0] + ox, lay.canvas_rect[1] + oy, lay.canvas_rect[2], lay.canvas_rect[3]),
            tray_rect=(lay.tray_rect[0] + ox, lay.tray_rect[1] + oy, lay.tray_rect[2], lay.tray_rect[3]),
            slot_rects=[(x + ox, y + oy, w, h) for x, y, w, h in lay.slot_rects],
            playfield_rect=(
                lay.playfield_rect[0] + ox,
                lay.playfield_rect[1] + oy,
                lay.playfield_rect[2],
                lay.playfield_rect[3],
            ),
            card_w=lay.card_w,
            card_h=lay.card_h,
            prop_centers={k: (px + ox, py + oy) for k, (px, py) in lay.prop_centers.items()},
            prop_available=dict(lay.prop_available),
            confidence=lay.confidence,
        )

    def scan_and_recommend(self) -> bool:
        img, abs_layout, (ox, oy) = self._locate_and_capture()
        if img is None or abs_layout is None:
            self._lbl_status.setText("未定位到《羊了个羊》窗口，请确保游戏可见或按 F6 手动框选。")
            return False

        self._layout = abs_layout
        local_layout = self._offset_layout(abs_layout, -ox, -oy)
        local_state = detect_board_state(img, local_layout, self._icon_bank, detect_dark_peek=True)

        # Convert rects back to absolute screen coordinates
        for c in local_state.cards:
            if c.rect is not None:
                c.rect = (c.rect[0] + ox, c.rect[1] + oy, c.rect[2], c.rect[3])
        abs_state = DetectedBoardState(
            layout=abs_layout,
            cards=local_state.cards,
            tray_types=local_state.tray_types,
            tray_slot_occupied=local_state.tray_slot_occupied,
            bright_count=local_state.bright_count,
            dark_count=local_state.dark_count,
        )

        props = self._current_props() if self._chk_auto_props.isChecked() else PropAvailability(False, False, False)
        dec = decide_next_action(abs_state.cards, abs_state.tray_types, props=props, max_depth=10, beam_width=340, time_limit_ms=35)
        self._apply_state_update(abs_state, dec)
        if self._chk_follow.isChecked() and not self.is_auto_playing():
            self._follow_timer.start()
        return True

    def _poll_follow(self) -> None:
        if self.is_auto_playing() or self._layout is None:
            return
        if not self._overlay.is_capture_excluded and self._overlay.isVisible():
            return
        cx, cy, cw, ch = self._layout.canvas_rect
        img = capture_region_bgr(cx, cy, cw, ch)
        if img is None:
            return
        local_layout = self._offset_layout(self._layout, -cx, -cy)
        local_state = detect_board_state(img, local_layout, self._icon_bank, detect_dark_peek=True)
        for c in local_state.cards:
            if c.rect is not None:
                c.rect = (c.rect[0] + cx, c.rect[1] + cy, c.rect[2], c.rect[3])
        abs_state = DetectedBoardState(
            layout=self._layout,
            cards=local_state.cards,
            tray_types=local_state.tray_types,
            tray_slot_occupied=local_state.tray_slot_occupied,
            bright_count=local_state.bright_count,
            dark_count=local_state.dark_count,
        )
        props = self._current_props() if self._chk_auto_props.isChecked() else PropAvailability(False, False, False)
        dec = decide_next_action(abs_state.cards, abs_state.tray_types, props=props, max_depth=8, beam_width=240, time_limit_ms=20)
        self._apply_state_update(abs_state, dec)

    def _apply_state_update(self, state: DetectedBoardState, dec: Optional[Match3Decision]) -> None:
        self._last_state = state
        self._last_decision = dec
        self._overlay.show_zone_roles = self._chk_zones.isChecked()
        self._overlay.show_debug_clusters = self._chk_debug.isChecked()
        self._overlay.update_recommendation(state, dec)

        n_clear = sum(1 for c in state.cards if c.clickable and not c.zone.is_resource)
        n_res = sum(1 for c in state.cards if c.clickable and c.zone.is_resource)
        self._lbl_tray.setText(f"卡槽 {len(state.tray_types)} / 7")
        self._lbl_counts.setText(
            f"待消 {n_clear} · 资源 {n_res} · 暗牌 {state.dark_count} · {self._icon_bank.num_types}类"
        )
        if dec is None:
            if state.bright_count == 0 and len(state.tray_types) == 0:
                self._lbl_rec.setText("🎉 全部羊已消除，恭喜通关！")
            else:
                self._lbl_rec.setText("等待下一步指令")
        elif dec.action_kind == SolverActionKind.CLICK_CARD:
            self._lbl_rec.setText(
                f"推荐点击 ①→{len(dec.plan_card_ids[:3])} 连步 ({dec.elapsed_ms:.1f}ms) · {dec.reason}"
            )
        else:
            self._lbl_rec.setText(f"⚠ {dec.reason}")

    def is_auto_playing(self) -> bool:
        return self._auto_worker is not None and self._auto_worker.isRunning()

    def _set_auto_ui(self, running: bool) -> None:
        self._btn_auto.setProperty("running", running)
        self._btn_auto.style().unpolish(self._btn_auto)
        self._btn_auto.style().polish(self._btn_auto)
        self._btn_auto.setText("⏹ 急停自动通关 (F9)" if running else "🤖 全自动拟人通关 (F9)")
        self._btn_scan.setEnabled(not running)
        self._btn_select.setEnabled(not running)
        self._combo_speed.setEnabled(not running)

    def toggle_auto_play(self) -> None:
        if self.is_auto_playing():
            self.stop_auto_play("按 F9 / 按钮停止全自动通关")
            return
        # Reset stale icon bank if it ever grew bloated from a previous round
        if self._icon_bank.num_types > 16:
            self._icon_bank.reset()
        # Always re-locate window & verify fresh board state before starting auto-play
        if not self.scan_and_recommend():
            return
        if self._last_state is not None and self._last_state.bright_count == 0:
            self._lbl_status.setText("未检测到亮牌，请先按 F6 框选【羊了个羊】窗口确认识别成功后再按 F9！")
            return
        assert self._layout is not None
        self._follow_timer.stop()

        worker = Match3AutoPlayerWorker(
            layout=self._layout,
            icon_bank=self._icon_bank,
            props=self._current_props(),
            auto_props_enabled=self._chk_auto_props.isChecked(),
            pace_scale=float(self._combo_speed.currentData()),
            parent=self,
        )
        worker.state_updated.connect(self._apply_state_update)
        worker.props_changed.connect(self._sync_prop_checkboxes)
        worker.status_changed.connect(self._lbl_status.setText)
        worker.finished_win.connect(self._on_auto_win)
        worker.aborted.connect(self._on_auto_aborted)
        self._auto_worker = worker
        self._set_auto_ui(True)
        worker.start()

    def stop_auto_play(self, reason: str = "用户停止") -> None:
        if self._auto_worker is not None and self._auto_worker.isRunning():
            self._auto_worker.request_stop(reason)
            self._auto_worker.wait(1500)
            self._set_auto_ui(False)

    def _on_auto_win(self, clicks: int, props_used: int, elapsed_sec: float) -> None:
        self._set_auto_ui(False)
        self._lbl_rec.setText(f"🎉 通关成功！共点击 {clicks} 次，使用道具 {props_used} 次")
        self._lbl_status.setText(f"🎉 全部羊已消除！耗时 {elapsed_sec:.1f} 秒")

    def _on_auto_aborted(self, reason: str) -> None:
        self._set_auto_ui(False)
        self._lbl_status.setText(f"⏹ {reason}")
        if self._chk_follow.isChecked() and self._layout is not None:
            self._follow_timer.start()

    def open_simulator(self) -> None:
        if self._sim_dialog is None:
            self._sim_dialog = Match3SimulatorDialog(self)
        self._sim_dialog.show()
        self._sim_dialog.raise_()
        self._sim_dialog.activateWindow()
