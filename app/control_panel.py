"""
Floating always-on-top Control HUD for '合了个十' Assistant.
Manages screen scanning, background solving, transparent overlay synchronization,
global Windows hotkeys, and live auto-advance / divergence auto-re-solve.
"""
from __future__ import annotations

import ctypes
from typing import Optional, Tuple

import numpy as np
from PyQt6.QtCore import (
    QAbstractNativeEventFilter,
    QPoint,
    Qt,
    QThread,
    QTimer,
    pyqtSignal,
)
from PyQt6.QtGui import QFont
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

from solver.engine import SolveResult, solve_board
from vision import (
    BoardGrid,
    COLS,
    DEFAULT_TEMPLATE_PATH,
    DigitRecognizer,
    ROWS,
    detect_board,
    get_occupancy_mask_fast,
)

from .auto_player import AutoPlayerWorker
from .inspector_dialog import BoardInspectorDialog
from .overlay import BoardOverlayWindow
from .region_selector import RegionSelectorOverlay
from .win32_utils import (
    IS_WINDOWS,
    MOD_ALT,
    VK_F5,
    VK_F6,
    VK_F7,
    VK_F8,
    VK_F9,
    VK_LEFT,
    VK_RIGHT,
    WM_HOTKEY,
    capture_full_screen_bgr,
    capture_region_bgr,
    find_game_windows,
    register_hotkey,
    unregister_hotkey,
)

# Hotkey IDs
HK_SCAN = 1001
HK_SELECT = 1002
HK_TOGGLE = 1003
HK_NEXT_F8 = 1004
HK_NEXT_ALT = 1005
HK_PREV_ALT = 1006
HK_AUTO_F9 = 1007


class _MSG(ctypes.Structure):
    _fields_ = [
        ("hwnd", ctypes.c_void_p),
        ("message", ctypes.c_uint),
        ("wParam", ctypes.c_size_t),
        ("lParam", ctypes.c_ssize_t),
        ("time", ctypes.c_uint),
        ("pt_x", ctypes.c_long),
        ("pt_y", ctypes.c_long),
    ]


class WinHotkeyFilter(QAbstractNativeEventFilter):
    """Receives global Win32 WM_HOTKEY messages even when WeChat has focus."""

    def __init__(self, callback):
        super().__init__()
        self._callback = callback

    def nativeEventFilter(self, event_type, message):
        if IS_WINDOWS and event_type in (b"windows_generic_MSG", b"windows_dispatcher_MSG"):
            try:
                msg = _MSG.from_address(int(message))
                if msg.message == WM_HOTKEY:
                    self._callback(int(msg.wParam))
                    return True, 0
            except Exception:
                pass
        return False, 0


class SolveWorkerThread(QThread):
    """Runs C++ solver off the UI thread so the HUD and overlay remain responsive."""

    finished_solve = pyqtSignal(object, int)  # (SolveResult, generation_id)
    failed_solve = pyqtSignal(str, int)

    def __init__(self, grid: np.ndarray, time_limit_ms: int, gen_id: int, parent=None):
        super().__init__(parent)
        self._grid = grid.copy()
        self._time_limit_ms = time_limit_ms
        self._gen_id = gen_id

    def run(self) -> None:
        try:
            res = solve_board(self._grid, time_limit_ms=self._time_limit_ms)
            self.finished_solve.emit(res, self._gen_id)
        except Exception as exc:
            self.failed_solve.emit(str(exc), self._gen_id)


class ControlPanelWindow(QWidget):
    """Compact sleek dark floating HUD panel."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("合了个十 · 最优解悬浮助手")
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Window
        )
        self.setFixedWidth(326)
        self._drag_offset: Optional[QPoint] = None

        self._recognizer = DigitRecognizer(DEFAULT_TEMPLATE_PATH)
        self._overlay = BoardOverlayWindow()
        self._selector = RegionSelectorOverlay()
        self._selector.region_selected.connect(self._on_manual_region_selected)
        self._selector.cancelled.connect(self._on_manual_region_cancelled)
        self._inspector: Optional[BoardInspectorDialog] = None

        # Active board & solve state
        self._manual_box: Optional[Tuple[int, int, int, int]] = None  # physical (x, y, w, h)
        self._board: Optional[BoardGrid] = None                       # physical screen coords
        self._last_img_bgr: Optional[np.ndarray] = None
        self._last_img_origin: Tuple[int, int] = (0, 0)
        self._initial_grid: Optional[np.ndarray] = None
        self._last_conf: Optional[np.ndarray] = None
        self._result: Optional[SolveResult] = None
        self._step_idx: int = 0
        self._solve_gen: int = 0
        self._worker: Optional[SolveWorkerThread] = None
        self._auto_worker: Optional[AutoPlayerWorker] = None
        self._auto_start_after_solve: bool = False

        # Live auto-advance state
        self._last_occ: Optional[np.ndarray] = None
        self._stable_occ_count: int = 0
        self._pending_occ: Optional[np.ndarray] = None
        self._expected_occ: Optional[np.ndarray] = None
        self._live_timer = QTimer(self)
        self._live_timer.setInterval(160)
        self._live_timer.timeout.connect(self._poll_live_board)

        self._build_ui()
        self._apply_style()

        # Global hotkeys
        self._hk_filter = WinHotkeyFilter(self._on_global_hotkey)
        app = QApplication.instance()
        if app is not None:
            app.installNativeEventFilter(self._hk_filter)
        self._hotkeys_registered = False

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if IS_WINDOWS and not self._hotkeys_registered:
            hwnd = int(self.winId())
            register_hotkey(hwnd, HK_SCAN, 0, VK_F5)
            register_hotkey(hwnd, HK_SELECT, 0, VK_F6)
            register_hotkey(hwnd, HK_TOGGLE, 0, VK_F7)
            register_hotkey(hwnd, HK_NEXT_F8, 0, VK_F8)
            register_hotkey(hwnd, HK_NEXT_ALT, MOD_ALT, VK_RIGHT)
            register_hotkey(hwnd, HK_PREV_ALT, MOD_ALT, VK_LEFT)
            register_hotkey(hwnd, HK_AUTO_F9, 0, VK_F9)
            self._hotkeys_registered = True

    def closeEvent(self, event) -> None:
        self.stop_auto_play("窗口关闭")
        self._live_timer.stop()
        if IS_WINDOWS and self._hotkeys_registered:
            hwnd = int(self.winId())
            for hk in (HK_SCAN, HK_SELECT, HK_TOGGLE, HK_NEXT_F8, HK_NEXT_ALT, HK_PREV_ALT, HK_AUTO_F9):
                unregister_hotkey(hwnd, hk)
            self._hotkeys_registered = False
        self._overlay.close()
        self._selector.close()
        if self._inspector is not None:
            self._inspector.close()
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
            QLabel#title {
                color: #fde047;
                font-size: 14px;
                font-weight: 800;
            }
            QLabel#scoreBig {
                color: #34d399;
                font-size: 20px;
                font-weight: 800;
            }
            QLabel#stepMain {
                color: #fef08a;
                font-size: 15px;
                font-weight: 700;
            }
            QLabel#muted {
                color: #94a3b8;
                font-size: 11px;
            }
            QPushButton {
                background-color: #1e293b;
                color: #f1f5f9;
                border: 1px solid #334155;
                border-radius: 7px;
                padding: 7px 10px;
                font-size: 12px;
                font-weight: 600;
            }
            QPushButton:hover {
                background-color: #334155;
                border-color: #38bdf8;
            }
            QPushButton#primary {
                background-color: #059669;
                border-color: #10b981;
                color: #ffffff;
                font-size: 13px;
                font-weight: 700;
                padding: 9px 12px;
            }
            QPushButton#primary:hover {
                background-color: #10b981;
            }
            QPushButton#primary:disabled {
                background-color: #1e3a34;
                color: #94a3b8;
            }
            QPushButton#autoBtn {
                background-color: #b45309;
                border-color: #f59e0b;
                color: #ffffff;
                font-size: 12px;
                font-weight: 700;
                padding: 8px 10px;
            }
            QPushButton#autoBtn:hover {
                background-color: #d97706;
            }
            QPushButton#autoBtn[running="true"] {
                background-color: #b91c1c;
                border-color: #ef4444;
            }
            QPushButton#autoBtn[running="true"]:hover {
                background-color: #dc2626;
            }
            QPushButton#iconBtn {
                background-color: transparent;
                border: none;
                color: #94a3b8;
                font-size: 14px;
                padding: 2px 6px;
            }
            QPushButton#iconBtn:hover {
                color: #ffffff;
                background-color: #334155;
            }
            QComboBox {
                background-color: #1e293b;
                color: #f8fafc;
                border: 1px solid #334155;
                border-radius: 6px;
                padding: 4px 8px;
                font-size: 12px;
            }
            QCheckBox {
                color: #cbd5e1;
                font-size: 12px;
                spacing: 6px;
            }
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
        lay.setSpacing(9)

        # Header bar (draggable)
        hdr = QHBoxLayout()
        title = QLabel("🥟 合了个十 · 最优解助手")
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

        # Primary Scan & Solve button
        self._btn_scan = QPushButton("🔍  识别棋盘并计算最高分  (F5)")
        self._btn_scan.setObjectName("primary")
        self._btn_scan.clicked.connect(self.scan_and_solve)
        lay.addWidget(self._btn_scan)

        # Human-paced Auto-Eliminate row
        auto_row = QHBoxLayout()
        auto_row.setSpacing(6)
        self._btn_auto = QPushButton("🤖 拟人自动消除 (F9)")
        self._btn_auto.setObjectName("autoBtn")
        self._btn_auto.setProperty("running", False)
        self._btn_auto.clicked.connect(self.toggle_auto_play)
        self._combo_pace = QComboBox()
        self._combo_pace.addItem("⚡ 疾速 40秒", 40.0)
        self._combo_pace.addItem("🏃 稳健 65秒", 65.0)
        self._combo_pace.addItem("🧑 拟人 85秒", 85.0)
        self._combo_pace.addItem("🐢 慢速 100秒", 100.0)
        self._combo_pace.setCurrentIndex(2)
        self._combo_pace.setToolTip("目标吃完用时（动态匀减速，确保在倒计时内自然吃完）")
        auto_row.addWidget(self._btn_auto, 1)
        auto_row.addWidget(self._combo_pace)
        lay.addLayout(auto_row)

        # Score & current move card
        card = QFrame()
        card.setObjectName("card")
        clay = QVBoxLayout(card)
        clay.setContentsMargins(10, 9, 10, 9)
        clay.setSpacing(5)

        score_row = QHBoxLayout()
        self._lbl_score = QLabel("待识别")
        self._lbl_score.setObjectName("scoreBig")
        self._lbl_progress = QLabel("0 / 0 步")
        self._lbl_progress.setObjectName("muted")
        score_row.addWidget(self._lbl_score)
        score_row.addStretch()
        score_row.addWidget(self._lbl_progress)
        clay.addLayout(score_row)

        self._lbl_step = QLabel("打开 PC 微信【合了个十】后按 F5 开始")
        self._lbl_step.setObjectName("stepMain")
        self._lbl_step.setWordWrap(True)
        clay.addWidget(self._lbl_step)

        self._lbl_next = QLabel("纯视觉悬浮提示 · 鼠标穿透不干扰操作")
        self._lbl_next.setObjectName("muted")
        self._lbl_next.setWordWrap(True)
        clay.addWidget(self._lbl_next)
        lay.addWidget(card)

        # Step navigation row
        nav = QHBoxLayout()
        nav.setSpacing(6)
        self._btn_prev = QPushButton("◀ 上一步")
        self._btn_prev.clicked.connect(self.prev_step)
        self._btn_next = QPushButton("下一步 (F8) ▶")
        self._btn_next.clicked.connect(self.next_step)
        nav.addWidget(self._btn_prev)
        nav.addWidget(self._btn_next)
        lay.addLayout(nav)

        # Calibration & Toggle row
        tools = QHBoxLayout()
        tools.setSpacing(6)
        self._btn_select = QPushButton("🎯 框选棋盘 (F6)")
        self._btn_select.clicked.connect(self.start_region_select)
        self._btn_toggle = QPushButton("👁 隐藏提示 (F7)")
        self._btn_toggle.clicked.connect(self.toggle_overlay)
        tools.addWidget(self._btn_select)
        tools.addWidget(self._btn_toggle)
        lay.addLayout(tools)

        # Strength & Inspector row
        row_mode = QHBoxLayout()
        row_mode.setSpacing(6)
        self._combo_mode = QComboBox()
        self._combo_mode.addItem("⚡ 极速求解 (0.5s)", 500)
        self._combo_mode.addItem("⚖ 均衡冲分 (1.5s)", 1500)
        self._combo_mode.addItem("🏆 极限冲榜 (4.0s)", 4000)
        self._combo_mode.setCurrentIndex(1)
        self._btn_inspect = QPushButton("🖼 截图测试/校验")
        self._btn_inspect.clicked.connect(self.open_inspector)
        row_mode.addWidget(self._combo_mode, 1)
        row_mode.addWidget(self._btn_inspect)
        lay.addLayout(row_mode)

        # Options checkboxes (2x2 grid via two rows)
        opt1 = QHBoxLayout()
        self._chk_auto = QCheckBox("⚡ 自动步进")
        self._chk_auto.setChecked(True)
        self._chk_auto.setToolTip("监测到你消除了当前提示的方块后，自动跳到下一步")
        self._chk_resync = QCheckBox("🔄 偏离自动重算")
        self._chk_resync.setChecked(True)
        self._chk_resync.setToolTip("若手动消除了其他组合，自动按当前残局重新算最优解")
        opt1.addWidget(self._chk_auto)
        opt1.addWidget(self._chk_resync)
        lay.addLayout(opt1)

        opt2 = QHBoxLayout()
        self._chk_preview = QCheckBox("👀 预览下一步")
        self._chk_preview.setChecked(True)
        self._chk_preview.toggled.connect(self._on_display_options_changed)
        self._chk_digits = QCheckBox("🔢 显示识别数字")
        self._chk_digits.setChecked(False)
        self._chk_digits.toggled.connect(self._on_display_options_changed)
        opt2.addWidget(self._chk_preview)
        opt2.addWidget(self._chk_digits)
        lay.addLayout(opt2)

        # Status bar
        self._lbl_status = QLabel("就绪 | F5识别 F6框选 F7显隐 F8步进 F9自动/急停")
        self._lbl_status.setObjectName("muted")
        self._lbl_status.setWordWrap(True)
        lay.addWidget(self._lbl_status)

    # Draggable frameless window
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
        if k in (Qt.Key.Key_Right, Qt.Key.Key_Space):
            self.next_step()
        elif k == Qt.Key.Key_Left:
            self.prev_step()
        elif k == Qt.Key.Key_F5:
            self.scan_and_solve()
        elif k == Qt.Key.Key_F6:
            self.start_region_select()
        elif k == Qt.Key.Key_F7:
            self.toggle_overlay()
        elif k == Qt.Key.Key_F9:
            self.toggle_auto_play()
        elif k == Qt.Key.Key_Escape and self.is_auto_playing():
            self.stop_auto_play("按 ESC 紧急停止")

    def _on_global_hotkey(self, hk_id: int) -> None:
        if hk_id == HK_AUTO_F9:
            self.toggle_auto_play()
            return
        if self.is_auto_playing():
            # Allow F7 overlay toggle while running; block scan/step hotkeys until stopped
            if hk_id == HK_TOGGLE:
                self.toggle_overlay()
            return
        if hk_id == HK_SCAN:
            self.scan_and_solve()
        elif hk_id == HK_SELECT:
            self.start_region_select()
        elif hk_id == HK_TOGGLE:
            self.toggle_overlay()
        elif hk_id in (HK_NEXT_F8, HK_NEXT_ALT):
            self.next_step()
        elif hk_id == HK_PREV_ALT:
            self.prev_step()

    def _on_display_options_changed(self) -> None:
        self._overlay.show_next_preview = self._chk_preview.isChecked()
        self._overlay.show_digit_labels = self._chk_digits.isChecked()
        self._overlay.update()

    def toggle_overlay(self) -> None:
        vis = not self._overlay.overlay_visible
        self._overlay.set_overlay_visible(vis)
        self._btn_toggle.setText("👁 隐藏提示 (F7)" if vis else "👁 显示提示 (F7)")

    def start_region_select(self) -> None:
        self._live_timer.stop()
        was_vis = self._overlay.overlay_visible
        self._overlay.hide()
        self.hide()
        QApplication.processEvents()
        ok = self._selector.start_capture()
        if not ok:
            self.show()
            if was_vis and self._board is not None:
                self._overlay.show()
            self._lbl_status.setText("截屏失败，请重试。")

    def _on_manual_region_selected(self, x: int, y: int, w: int, h: int) -> None:
        self._manual_box = (x, y, w, h)
        self.show()
        self._lbl_status.setText(f"已锁定棋盘区域 ({x},{y}) {w}×{h}，正在识别求解...")
        self.scan_and_solve()

    def _on_manual_region_cancelled(self) -> None:
        self.show()
        if self._board is not None and self._overlay.overlay_visible:
            self._overlay.show()
            if self._result is not None:
                self._live_timer.start()

    def _capture_and_detect_board(self) -> Tuple[Optional[np.ndarray], Optional[BoardGrid], Tuple[int, int]]:
        """
        Capture screen & detect the 16x10 board in physical screen coordinates.
        Priority:
          1) User's manually calibrated region (F6) if set (fast + guaranteed).
          2) Discovered PC WeChat / phone-mirror window(s).
          3) Full virtual desktop auto-scan.
        """
        # Hide overlay temporarily ONLY if WDA_EXCLUDEFROMCAPTURE wasn't active
        need_hide = self._overlay.isVisible() and not self._overlay.is_capture_excluded
        if need_hide:
            self._overlay.hide()
            QApplication.processEvents()

        try:
            # 1. Manual region
            if self._manual_box is not None:
                mx, my, mw, mh = self._manual_box
                pad = 16
                img = capture_region_bgr(mx - pad, my - pad, mw + 2 * pad, mh + 2 * pad)
                if img is not None:
                    local_board = detect_board(img, manual_box=(pad, pad, mw, mh))
                    if local_board is not None:
                        abs_board = BoardGrid(
                            x0=local_board.x0 + mx - pad,
                            y0=local_board.y0 + my - pad,
                            x1=local_board.x1 + mx - pad,
                            y1=local_board.y1 + my - pad,
                            outer_box=(
                                local_board.outer_box[0] + mx - pad,
                                local_board.outer_box[1] + my - pad,
                                local_board.outer_box[2],
                                local_board.outer_box[3],
                            ),
                            confidence=local_board.confidence,
                        )
                        return img, abs_board, (mx - pad, my - pad)

            # 2. Candidate WeChat / game windows
            for _title, (wx, wy, ww, wh) in find_game_windows():
                img = capture_region_bgr(wx, wy, ww, wh)
                if img is None:
                    continue
                local_board = detect_board(img)
                if local_board is not None:
                    abs_board = BoardGrid(
                        x0=local_board.x0 + wx,
                        y0=local_board.y0 + wy,
                        x1=local_board.x1 + wx,
                        y1=local_board.y1 + wy,
                        outer_box=(
                            local_board.outer_box[0] + wx,
                            local_board.outer_box[1] + wy,
                            local_board.outer_box[2],
                            local_board.outer_box[3],
                        ),
                        confidence=local_board.confidence,
                    )
                    return img, abs_board, (wx, wy)

            # 3. Full virtual desktop auto-detect
            img, (vx, vy, _vw, _vh) = capture_full_screen_bgr()
            if img is None:
                return None, None, (0, 0)
            local_board = detect_board(img)
            if local_board is None:
                return img, None, (vx, vy)
            abs_board = BoardGrid(
                x0=local_board.x0 + vx,
                y0=local_board.y0 + vy,
                x1=local_board.x1 + vx,
                y1=local_board.y1 + vy,
                outer_box=(
                    local_board.outer_box[0] + vx,
                    local_board.outer_box[1] + vy,
                    local_board.outer_box[2],
                    local_board.outer_box[3],
                ),
                confidence=local_board.confidence,
            )
            return img, abs_board, (vx, vy)
        finally:
            if need_hide and self._overlay.overlay_visible:
                self._overlay.show()

    def scan_and_solve(self) -> None:
        self._live_timer.stop()
        self._lbl_status.setText("正在截屏并识别 16×10 棋盘...")
        self._btn_scan.setEnabled(False)
        QApplication.processEvents()

        img, abs_board, origin = self._capture_and_detect_board()
        if img is None or abs_board is None:
            self._auto_start_after_solve = False
            self._btn_scan.setEnabled(True)
            self._lbl_status.setText("未自动找到棋盘！请确保游戏窗口可见，或按 F6 手动框选。")
            return

        # Convert abs_board to local image coordinates for recognition
        ox, oy = origin
        local_board = BoardGrid(
            x0=abs_board.x0 - ox,
            y0=abs_board.y0 - oy,
            x1=abs_board.x1 - ox,
            y1=abs_board.y1 - oy,
            outer_box=(
                abs_board.outer_box[0] - ox,
                abs_board.outer_box[1] - oy,
                abs_board.outer_box[2],
                abs_board.outer_box[3],
            ),
            confidence=abs_board.confidence,
        )
        rec = self._recognizer.recognize_board(img, local_board)
        n_tiles = int(rec.occupied.sum())
        if n_tiles < 2:
            self._auto_start_after_solve = False
            self._btn_scan.setEnabled(True)
            self._lbl_status.setText(f"仅识别到 {n_tiles} 个包子，请确认已进入对局或按 F6 重新框选。")
            return

        self._board = abs_board
        self._last_img_bgr = img
        self._last_img_origin = origin
        self._initial_grid = rec.grid.copy()
        self._last_conf = rec.confidences.copy()
        self._expected_occ = rec.occupied.copy()
        self._last_occ = rec.occupied.copy()
        self._pending_occ = None
        self._stable_occ_count = 0

        low_cnt = len(rec.low_conf_cells)
        ms = int(self._combo_mode.currentData())
        warn = f"（{low_cnt}格置信度偏低，可点校验）" if low_cnt else ""
        self._lbl_status.setText(f"已识别 {n_tiles} 个包子{warn}，正在计算最高分组合 ({ms/1000:.1f}s)...")
        self._start_background_solve(self._initial_grid, ms)

    def _start_background_solve(self, grid: np.ndarray, time_limit_ms: int) -> None:
        self._solve_gen += 1
        gen = self._solve_gen
        self._btn_scan.setEnabled(False)
        worker = SolveWorkerThread(grid, time_limit_ms, gen, self)
        worker.finished_solve.connect(self._on_solve_finished)
        worker.failed_solve.connect(self._on_solve_failed)
        self._worker = worker
        worker.start()

    def _on_solve_finished(self, result: SolveResult, gen_id: int) -> None:
        if gen_id != self._solve_gen:
            return
        self._btn_scan.setEnabled(True)
        self._result = result
        self._step_idx = 0
        if self._initial_grid is not None:
            self._expected_occ = (self._initial_grid > 0).copy()

        if self._board is not None:
            self._overlay.show_next_preview = self._chk_preview.isChecked()
            self._overlay.show_digit_labels = self._chk_digits.isChecked()
            self._overlay.set_solution(self._board, result.moves, self._initial_grid, step_idx=0)
            self._live_timer.start()

        self._update_hud_labels()
        opt = " [理论最优!]" if result.is_proven_optimal else ""
        eng = "C++极速引擎" if result.used_native else "Python引擎"
        self._lbl_status.setText(
            f"求解完成 ({result.elapsed_ms:.0f}ms, {eng}){opt} · 理论上限 {result.upper_bound}"
        )
        if self._auto_start_after_solve:
            self._auto_start_after_solve = False
            if len(result.moves) > 0:
                self.start_auto_play()

    def _on_solve_failed(self, err: str, gen_id: int) -> None:
        if gen_id != self._solve_gen:
            return
        self._auto_start_after_solve = False
        self._btn_scan.setEnabled(True)
        self._lbl_status.setText(f"求解失败：{err}")

    def is_auto_playing(self) -> bool:
        return self._auto_worker is not None and self._auto_worker.isRunning()

    def _set_auto_ui_running(self, running: bool) -> None:
        self._btn_auto.setProperty("running", running)
        self._btn_auto.style().unpolish(self._btn_auto)
        self._btn_auto.style().polish(self._btn_auto)
        self._btn_auto.setText("⏹ 急停自动消除 (F9)" if running else "🤖 拟人自动消除 (F9)")
        self._btn_scan.setEnabled(not running)
        self._btn_prev.setEnabled(not running)
        self._btn_next.setEnabled(not running)
        self._btn_select.setEnabled(not running)
        self._combo_pace.setEnabled(not running)

    def toggle_auto_play(self) -> None:
        if self.is_auto_playing():
            self.stop_auto_play("按 F9 / 按钮停止自动消除")
            return
        if self._worker is not None and self._worker.isRunning():
            # Already solving: start automatically as soon as solve completes
            self._auto_start_after_solve = True
            self._lbl_status.setText("正在求解中，完成后将立即开始拟人自动消除...")
            return
        if self._board is None or self._result is None or self._step_idx >= len(self._result.moves):
            # One-key F9 convenience: scan + solve + start auto-play!
            self._auto_start_after_solve = True
            self.scan_and_solve()
            return
        self.start_auto_play()

    def start_auto_play(self) -> None:
        if self._board is None or self._result is None or self._step_idx >= len(self._result.moves):
            return
        if self.is_auto_playing():
            return
        self._live_timer.stop()
        target_sec = float(self._combo_pace.currentData())
        verify_ok = self._overlay.is_capture_excluded or not self._overlay.isVisible()

        worker = AutoPlayerWorker(
            board=self._board,
            moves=self._result.moves,
            start_idx=self._step_idx,
            target_total_sec=target_sec,
            verify_enabled=verify_ok,
            parent=self,
        )
        worker.step_started.connect(self._on_auto_step_started)
        worker.step_completed.connect(self._on_auto_step_completed)
        worker.status_changed.connect(self._lbl_status.setText)
        worker.finished_auto.connect(self._on_auto_finished)
        worker.aborted.connect(self._on_auto_aborted)
        self._auto_worker = worker
        self._set_auto_ui_running(True)
        worker.start()

    def stop_auto_play(self, reason: str = "用户停止") -> None:
        self._auto_start_after_solve = False
        if self._auto_worker is not None and self._auto_worker.isRunning():
            self._auto_worker.request_stop(reason)
            self._auto_worker.wait(1500)
            self._set_auto_ui_running(False)

    def _on_auto_step_started(self, idx: int) -> None:
        self._step_idx = idx
        self._overlay.set_step_index(idx)
        self._update_hud_labels()

    def _on_auto_step_completed(self, idx: int) -> None:
        if self._result is not None and idx < len(self._result.moves):
            if self._expected_occ is not None:
                for tr, tc, _ in self._result.moves[idx].tiles:
                    self._expected_occ[tr, tc] = False
                self._last_occ = self._expected_occ.copy()
                self._overlay.set_live_occupancy(self._expected_occ)
        self._step_idx = idx + 1
        self._overlay.set_step_index(self._step_idx)
        self._update_hud_labels()

    def _on_auto_finished(self, completed: int, elapsed_sec: float) -> None:
        self._set_auto_ui_running(False)
        total = self._result.projected_total if self._result is not None else 0
        self._lbl_status.setText(
            f"🎉 自动吃完啦！共完成 {completed} 步，用时 {elapsed_sec:.1f} 秒（总分 {total} 🥟）"
        )
        if self._board is not None and self._result is not None:
            self._live_timer.start()

    def _on_auto_aborted(self, reason: str, next_idx: int) -> None:
        self._set_auto_ui_running(False)
        self._step_idx = next_idx
        self._overlay.set_step_index(next_idx)
        self._update_hud_labels()
        self._lbl_status.setText(f"⏹ {reason}")
        if self._board is not None and self._result is not None:
            self._live_timer.start()

    def _update_hud_labels(self) -> None:
        if self._result is None:
            return
        moves = self._result.moves
        total_steps = len(moves)
        self._lbl_score.setText(f"最高 {self._result.projected_total} / 160 🥟")
        self._lbl_progress.setText(f"第 {min(self._step_idx + 1, total_steps)} / {total_steps} 步")

        if self._step_idx < total_steps:
            cur = moves[self._step_idx]
            self._lbl_step.setText(
                f"当前 #{cur.step_index}：{cur.formula_str}  (+{cur.score_gain}分)  "
                f"[{cur.r1+1}行{cur.c1+1}列→{cur.r2+1}行{cur.c2+1}列]"
            )
            if self._step_idx + 1 < total_steps:
                nxt = moves[self._step_idx + 1]
                self._lbl_next.setText(
                    f"下一步 #{nxt.step_index}：{nxt.formula_str} (+{nxt.score_gain})  |  "
                    f"执行后累计 {cur.cumulative_score} 分"
                )
            else:
                self._lbl_next.setText(f"最后一步！完成后总分 {cur.cumulative_score} 🥟")
        else:
            self._lbl_step.setText(f"🎉 已完成全部 {total_steps} 步！（总分 {self._result.projected_total} 🥟）")
            self._lbl_next.setText("开始新一局后按 F5 一键重新识别求解")

    def next_step(self) -> None:
        if self._result is None:
            return
        if self._step_idx < len(self._result.moves):
            # Advance expected occupancy along plan
            if self._expected_occ is not None:
                for tr, tc, _ in self._result.moves[self._step_idx].tiles:
                    self._expected_occ[tr, tc] = False
            self._step_idx += 1
            self._overlay.set_step_index(self._step_idx)
            self._update_hud_labels()

    def prev_step(self) -> None:
        if self._result is None or self._step_idx <= 0:
            return
        self._step_idx -= 1
        if self._expected_occ is not None:
            for tr, tc, _ in self._result.moves[self._step_idx].tiles:
                self._expected_occ[tr, tc] = True
        self._overlay.set_step_index(self._step_idx)
        self._update_hud_labels()

    def _poll_live_board(self) -> None:
        """
        Lightweight ~4ms live screen watcher:
        - Automatically advances to the next step when you finish dragging the highlighted box.
        - Automatically re-solves from remaining live digits if you diverged onto another move.
        """
        if not self._chk_auto.isChecked():
            return
        if self._board is None or self._result is None or self._initial_grid is None:
            return
        if self._worker is not None and self._worker.isRunning():
            return
        if not self._overlay.is_capture_excluded and self._overlay.isVisible():
            # Avoid reading our own overlay border on pre-Win10-2004 systems
            return

        bx = int(round(self._board.x0))
        by = int(round(self._board.y0))
        bw = int(round(self._board.width))
        bh = int(round(self._board.height))
        img = capture_region_bgr(bx, by, bw, bh)
        if img is None:
            return

        local_grid = BoardGrid(
            x0=self._board.x0 - bx,
            y0=self._board.y0 - by,
            x1=self._board.x1 - bx,
            y1=self._board.y1 - by,
            outer_box=(0, 0, bw, bh),
        )
        occ = get_occupancy_mask_fast(img, local_grid)

        # Require 2 identical frames (~320ms) to debounce pop/drag animations
        if self._pending_occ is not None and np.array_equal(occ, self._pending_occ):
            self._stable_occ_count += 1
        else:
            self._pending_occ = occ
            self._stable_occ_count = 1
            return

        if self._stable_occ_count < 2:
            return

        # No change since last processed board state
        if self._last_occ is not None and np.array_equal(occ, self._last_occ):
            return

        prev_cnt = int(self._last_occ.sum()) if self._last_occ is not None else 160
        cur_cnt = int(occ.sum())

        # New round detected (many tiles reappeared!)
        if cur_cnt >= prev_cnt + 18:
            self._last_occ = occ
            self._lbl_status.setText("检测到新对局开始！按 F5 一键识别新一局")
            return

        # Ignore temporary occlusion (e.g. popup window or mouse cursor covering many tiles then returning)
        if cur_cnt > prev_cnt:
            return

        self._last_occ = occ
        self._overlay.set_live_occupancy(occ)

        # Check if live occupancy matches executing 1..4 consecutive planned steps!
        moves = self._result.moves
        if self._expected_occ is not None and self._step_idx < len(moves):
            sim = self._expected_occ.copy()
            for look in range(1, min(5, len(moves) - self._step_idx + 1)):
                mv = moves[self._step_idx + look - 1]
                for tr, tc, _ in mv.tiles:
                    sim[tr, tc] = False
                if np.array_equal(occ, sim):
                    self._expected_occ = sim
                    self._step_idx += look
                    self._overlay.set_step_index(self._step_idx)
                    self._update_hud_labels()
                    return

            # Also handle case where current step's tiles are all gone (even if user cleared extra earlier)
            cur_mv = moves[self._step_idx]
            if all(not occ[tr, tc] for tr, tc, _ in cur_mv.tiles):
                # Check if extra unrelated tiles disappeared
                sim_one = self._expected_occ.copy()
                for tr, tc, _ in cur_mv.tiles:
                    sim_one[tr, tc] = False
                extra_cleared = int((sim_one & (~occ)).sum())
                if extra_cleared == 0:
                    self._expected_occ = occ.copy()
                    self._step_idx += 1
                    self._overlay.set_step_index(self._step_idx)
                    self._update_hud_labels()
                    return

        # Player made a different move than planned!
        if self._chk_resync.isChecked() and cur_cnt >= 2:
            # Since digits never fall or change, simply mask initial_grid by live occ!
            live_grid = np.where(occ, self._initial_grid, 0).astype(np.int32)
            # Only re-solve if tiles actually disappeared (not transient occlusion of >12 tiles at once)
            if 2 <= (prev_cnt - cur_cnt) <= 10:
                self._initial_grid = live_grid
                self._expected_occ = occ.copy()
                self._lbl_status.setText("检测到自定义消除，正在按当前残局极速重算最优解 (0.5s)...")
                self._start_background_solve(live_grid, 500)

    def open_inspector(self) -> None:
        if self._inspector is None:
            self._inspector = BoardInspectorDialog(self._recognizer, self)
        if self._initial_grid is not None and self._last_conf is not None:
            local_board = None
            if self._board is not None:
                ox, oy = self._last_img_origin
                local_board = BoardGrid(
                    x0=self._board.x0 - ox,
                    y0=self._board.y0 - oy,
                    x1=self._board.x1 - ox,
                    y1=self._board.y1 - oy,
                    outer_box=(
                        self._board.outer_box[0] - ox,
                        self._board.outer_box[1] - oy,
                        self._board.outer_box[2],
                        self._board.outer_box[3],
                    ),
                )
            self._inspector.load_state(
                self._last_img_bgr,
                local_board,
                self._initial_grid,
                self._last_conf,
                self._result,
                self._step_idx,
            )
        self._inspector.show()
        self._inspector.raise_()
        self._inspector.activateWindow()
