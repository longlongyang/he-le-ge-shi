"""Run the 搬了个砖 assistant with python -m ylgy_brick.main [--image PATH]."""

from __future__ import annotations

import argparse
import sys

import cv2
import numpy as np
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QImage, QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QApplication,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from app import win32_utils as win
from app.control_panel import WinHotkeyFilter
from app.region_selector import RegionSelectorOverlay

from .auto import AutoWorker
from .solver import COLS, ROWS, SIZE, solve
from .view import BoardView
from .vision import Reading, Rect, locate, read_board


class Panel(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("搬了个砖 · 悬浮助手")
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint)
        self.setFixedWidth(362)
        self.overlay = BoardView(overlay=True)
        self.selector = RegionSelectorOverlay(rows=ROWS, cols=COLS, title="【搬了个砖】格子（不含木框）")
        self.selector.region_selected.connect(self.select_rect)
        self.selector.cancelled.connect(self.show)
        self.region: Rect | None = None
        self.reference: Reading | None = None
        self.pending: Reading | None = None
        self.worker: AutoWorker | None = None
        self.capturing = False
        self.wants_overlay = True
        self.poller = QTimer(self)
        self.poller.setInterval(200)
        self.poller.timeout.connect(self.poll)
        self._build_ui()
        self.actions = {
            win.VK_F5: self.scan,
            win.VK_F6: self.select,
            win.VK_F7: self.toggle,
            win.VK_F8: self.advance,
            win.VK_F9: self.auto,
        }
        self.hotkeys = WinHotkeyFilter(self._dispatch)
        QApplication.instance().installNativeEventFilter(self.hotkeys)
        self.registered = set()
        for n, vk in enumerate(self.actions, 5):
            if win.IS_WINDOWS and win.register_hotkey(int(self.winId()), vk, 0, vk):
                self.registered.add(vk)
            else:
                QShortcut(QKeySequence(f"F{n}"), self, activated=self.actions[vk])
        QShortcut(QKeySequence("Ctrl+V"), self, activated=self.paste)
        QShortcut(QKeySequence("Alt+Left"), self, activated=self.back)
        QShortcut(QKeySequence("Esc"), self, activated=self.stop)

    def _dispatch(self, vk: int) -> None:
        if (
            vk in self.actions
            and not self.capturing
            and not self.selector.isVisible()
            and not QApplication.activeModalWidget()
        ):
            self.actions[vk]()

    def _build_ui(self) -> None:
        self.setStyleSheet("""
            QWidget {background:#101c2e; color:#f1f5f9; font: 10pt 'Microsoft YaHei UI';}
            QLabel#title {font-size:16pt; font-weight:700;}
            QLabel#hint {color:#67e8f9; font-weight:600;}
            QLabel#muted {color:#a6b7cd; font-size:9pt;}
            QPushButton {background:#223551; border-radius:6px; padding:8px 5px;}
            QPushButton:hover {background:#314b70;}
            QPushButton:disabled {color:#7588a1;}
            QPushButton#primary {background:#11745f; font-weight:600;}
            QPushButton#primary:hover {background:#10876d;}
        """)
        box = QVBoxLayout(self)
        box.setContentsMargins(16, 14, 16, 14)
        box.setSpacing(9)

        def label(text, name):
            widget = QLabel(text, objectName=name)
            widget.setWordWrap(True)
            box.addWidget(widget)
            return widget

        def row(*specs):
            layout = QHBoxLayout()
            box.addLayout(layout)
            buttons = []
            for text, action in specs:
                button = QPushButton(text)
                button.clicked.connect(action)
                layout.addWidget(button)
                buttons.append(button)
            return buttons

        label("搬了个砖", "title")
        self.summary = label("打开微信对局，按 F5 识别，或导入截图。", "muted")
        self.preview = BoardView()
        height = min(448, QApplication.primaryScreen().availableGeometry().height() - 370)
        height = max(210, height)
        self.preview.setFixedSize(round(height * COLS / ROWS), height)
        box.addWidget(self.preview, alignment=Qt.AlignmentFlag.AlignCenter)
        self.preview.hide()
        self.hint = label("绿框起手 · 蓝箭头拖动 · 橙框配对", "hint")
        self.scan_btn, self.select_btn = row(("F5  识别棋盘", self.scan), ("F6  框选", self.select))
        self.scan_btn.setObjectName("primary")
        self.toggle_btn, self.next_btn = row(("F7  隐藏提示", self.toggle), ("F8  刷新", self.advance))
        self.prev_btn, self.open_btn, self.paste_btn = row(
            ("上一步", self.back), ("打开截图", self.open_file), ("粘贴  Ctrl+V", self.paste)
        )
        self.prev_btn.hide()
        (self.auto_btn,) = row(("F9  自动操作", self.auto))
        self.auto_btn.setEnabled(False)
        self.note = label("默认只显示提示。自动操作中按 F9 或移动鼠标可急停。", "muted")

    def reset(self) -> None:
        self.poller.stop()
        self.overlay.hide()
        self.preview.hide()
        self.prev_btn.hide()
        self.region = self.reference = self.pending = None
        self.auto_btn.setEnabled(False)
        self.auto_btn.show()
        self.toggle_btn.show()
        self.next_btn.setText("F8  刷新")
        self.next_btn.setEnabled(True)
        self.note.setText("默认只显示提示。自动操作中按 F9 或移动鼠标可急停。")
        self.summary.setText("等待识别")
        self.hint.setText("绿框起手 · 蓝箭头拖动 · 橙框配对")
        self._fit()

    def _fit(self) -> None:
        self.layout().activate()
        self.resize(self.width(), self.layout().heightForWidth(self.width()))

    def scan(self) -> None:
        if self.worker or self.capturing or self.selector.isVisible():
            return
        self.reset()
        if not win.IS_WINDOWS:
            self.hint.setText("实时截屏需要 Windows，请打开本地截图")
            return
        self.hide()
        self.capturing = True
        QTimer.singleShot(100, self._capture)

    def _capture(self) -> None:
        try:
            image, (vx, vy, _, _) = win.capture_full_screen_bgr()
            if image is None:
                raise ValueError("截屏失败")
            (x, y, w, h), reading = locate(image)
            self.load(reading, (x + vx, y + vy, w, h))
        except ValueError as exc:
            self.hint.setText(str(exc))
        finally:
            self.capturing = False
            self.show()

    def select(self) -> None:
        if self.worker or self.capturing or self.selector.isVisible():
            return
        self.reset()
        self.hide()
        if not self.selector.start_capture():
            self.show()
            self.hint.setText("无法截屏，请在 Windows 中使用框选")

    def select_rect(self, *rect: int) -> None:
        self.capturing = True
        self.reset()
        QTimer.singleShot(100, lambda: self.refresh(rect))

    def refresh(self, rect: Rect) -> None:
        try:
            image = win.capture_region_bgr(*rect)
            if image is None:
                raise ValueError("截图失败，请重新框选")
            self.load(read_board(image), rect)
        except ValueError as exc:
            self.hint.setText(str(exc))
        finally:
            self.capturing = False
            self.show()

    def open_file(self) -> None:
        if not self.worker and not self.capturing:
            path, _ = QFileDialog.getOpenFileName(
                self, "打开截图", "", "图片 (*.png *.jpg *.jpeg *.bmp *.webp)"
            )
            if path:
                self.open_image(path)

    def open_image(self, path: str) -> None:
        self.reset()
        try:
            image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError("无法读取图片")
            self.load(locate(image)[1])
        except (OSError, ValueError, cv2.error) as exc:
            self.hint.setText(f"截图读取失败：{exc}")

    def paste(self) -> None:
        if self.worker or self.capturing:
            return
        image = QApplication.clipboard().image().convertToFormat(QImage.Format.Format_RGB888)
        if image.isNull():
            self.hint.setText("剪贴板没有截图")
            return
        self.reset()
        data = image.constBits().asstring(image.sizeInBytes())
        rgb = np.frombuffer(data, np.uint8).reshape(image.height(), -1)[:, : image.width() * 3]
        try:
            self.load(locate(cv2.cvtColor(rgb.reshape(image.height(), -1, 3), cv2.COLOR_RGB2BGR))[1])
        except ValueError as exc:
            self.hint.setText(str(exc))

    def load(self, reading: Reading, rect: Rect | None = None) -> None:
        self.reference, self.region = reading, rect
        self.pending, self.misses = None, 0
        self.moves = solve(reading.board)
        self.states = [reading.board]
        for m in self.moves:
            self.states.append(m.apply(self.states[-1]))
        self.index = 0
        if rect is None:
            self.preview.load_icons(reading)
            self.preview.show()
            self.auto_btn.hide()
            self.prev_btn.show()
            self.toggle_btn.hide()
            self.next_btn.setText("F8  下一步")
        else:
            self.poller.start()
        self.render_step()

    def render_step(self) -> None:
        board = self.states[self.index]
        move = self.moves[self.index] if self.index < len(self.moves) else None
        left = SIZE - board.count(0)
        route = "清盘路线" if not any(self.states[-1]) else "部分路线"
        mode = "实时" if self.region else "截图"
        self.summary.setText(f"{mode}  ·  剩余 {left} 块  ·  {route} {self.index}/{len(self.moves)}")
        self.hint.setText(
            move.describe() if move else ("推演结束" if not left else "暂无可用步骤，请检查盘面或洗牌")
        )
        self.auto_btn.setEnabled(bool(move and self.region and not move.choose))
        if not self.region:
            self.prev_btn.setEnabled(self.index > 0)
            self.next_btn.setEnabled(move is not None)
            self.preview.board, self.preview.move = board, move
            self.preview.update()
            self.note.setText("仅截图推演 · 绿框起手，蓝箭头拖动，橙框配对。")
        else:
            if move and self.wants_overlay:
                self.overlay.show_hint(self.region, move)
            else:
                self.overlay.hide()
            note = (
                "若出现多个目标，请手动选择橙框。"
                if move and move.choose
                else "绿框起手，蓝箭头拖动，橙框配对。"
            )
            if win.IS_WINDOWS and win.VK_F9 not in self.registered:
                note = "F9 已被占用，自动操作不可用。请关闭其他助手后重启。"
                self.auto_btn.setEnabled(False)
            if self.overlay.isVisible() and not self.overlay.excluded:
                note = "当前系统不能排除悬浮层，请按 F8 手动刷新。"
            self.note.setText(note)
        self._fit()

    def toggle(self) -> None:
        if self.region and not self.worker:
            self.wants_overlay = not self.wants_overlay
            self.toggle_btn.setText("F7  隐藏提示" if self.wants_overlay else "F7  显示提示")
            self.render_step()

    def back(self) -> None:
        if self.reference and not self.region and self.index:
            self.index -= 1
            self.render_step()

    def advance(self) -> None:
        if not self.reference or self.worker or self.capturing:
            return
        if self.region:
            self.select_rect(*self.region)
        elif self.index < len(self.moves):
            self.index += 1
            self.render_step()

    def poll(self) -> None:
        if not self.region or self.worker or (self.overlay.isVisible() and not self.overlay.excluded):
            return
        image = win.capture_region_bgr(*self.region)
        try:
            if image is None:
                raise ValueError("截屏失败")
            current = read_board(image)
        except ValueError:
            self.pending = None
            self.misses += 1
            if self.misses >= 3:
                self.overlay.hide()
            if self.misses >= 8:
                self.reset()
                self.hint.setText("未检测到稳定盘面。若对局仍在继续，请按 F5。")
            return
        self.misses = 0
        if current.matches(self.states[self.index], self.reference):
            self.pending = None
            if self.wants_overlay and self.moves and not self.overlay.isVisible():
                self.render_step()
            return
        if self.pending is None or not current.matches(self.pending.board, self.pending):
            self.pending = current
            return
        self.pending = None
        if self.index + 1 < len(self.moves) and current.matches(self.states[self.index + 1], self.reference):
            self.index += 1
            self.render_step()
        else:
            self.load(current, self.region)

    def stop(self) -> None:
        if self.worker:
            self.worker.stop.set()

    def auto(self) -> None:
        if self.worker:
            self.stop()
            return
        if not self.region or not self.auto_btn.isEnabled():
            return
        if win.VK_F9 not in self.registered:
            return
        self.overlay.hide()
        self.poller.stop()
        self.worker = AutoWorker(
            self.region, self.reference, self.states[self.index], self.moves[self.index :]
        )
        self.worker.progress.connect(self._progress)
        self.worker.finished.connect(self._stopped)
        self.auto_btn.setText("F9  立即停止")
        self.note.setText("自动操作中，按 F9 或移动鼠标可急停。")
        self.worker.start()

    def _progress(self, completed: int) -> None:
        self.summary.setText(f"自动操作  ·  已核验 {completed} 步")
        self.hint.setText(
            self.worker.moves[completed].describe() if completed < len(self.worker.moves) else "路线已走完"
        )

    def _stopped(self) -> None:
        message = self.worker.message
        self.worker.deleteLater()
        self.worker = None
        self.reset()
        self.auto_btn.setText("F9  自动操作")
        self.hint.setText(message)

    def closeEvent(self, event) -> None:
        self.stop()
        if self.worker and not self.worker.wait(2500):
            event.ignore()
            return
        self.poller.stop()
        self.overlay.close()
        self.selector.close()
        QApplication.instance().removeNativeEventFilter(self.hotkeys)
        for vk in self.registered:
            win.unregister_hotkey(int(self.winId()), vk)
        super().closeEvent(event)


def main() -> int:
    parser = argparse.ArgumentParser(description="搬了个砖 · 悬浮助手")
    parser.add_argument("--image", help="打开截图进行离线推演")
    args = parser.parse_args()
    win.enable_dpi_awareness()
    app = QApplication(sys.argv)
    panel = Panel()
    if args.image:
        panel.open_image(args.image)
    desktop = app.primaryScreen().availableGeometry()
    panel.move(desktop.right() - panel.width() - 30, desktop.top() + 30)
    panel.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
