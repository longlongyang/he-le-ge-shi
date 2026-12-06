"""
Interactive '羊了个羊' Multi-Layer Fog-of-War Simulator & Real Screenshot CV Inspector.
Allows users to:
  1. Watch the C++17 AI clear realistic Level 1 / Medium / Level 2 Hard / Hell rounds
     live under strict fog-of-war (with automatic 移出 / 洗牌 / 撤回 power-up triggers).
  2. Open or paste (Ctrl+V) any real PC WeChat '羊了个羊' screenshot to inspect detected
     tray slots, bright/dark cards, online icon clusters (T1..T14), and AI click recommendations.
"""
from __future__ import annotations

from typing import Optional

import cv2
import numpy as np
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QImage, QKeySequence, QPixmap, QShortcut
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..simulator import YangLeGeYangGame
from ..solver import PropAvailability, SolverActionKind, decide_next_action
from ..vision import IconBank, detect_board_state, detect_game_layout


def _bgr_to_pixmap(img_bgr: np.ndarray, max_w: int = 440, max_h: int = 680) -> QPixmap:
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
    pm = QPixmap.fromImage(qimg)
    return pm.scaled(max_w, max_h, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)


def _draw_cv_annotations(img_bgr: np.ndarray, state, decision) -> np.ndarray:
    vis = img_bgr.copy()
    # Draw tray outline
    tx, ty, tw, th = state.layout.tray_rect
    cv2.rectangle(vis, (tx, ty), (tx + tw, ty + th), (60, 230, 140), 2)

    palette = [
        (80, 120, 255), (60, 220, 255), (80, 220, 100), (240, 120, 220),
        (255, 190, 60), (140, 140, 255), (200, 240, 80), (255, 140, 180),
        (100, 255, 200), (255, 180, 120), (180, 120, 255), (120, 200, 255),
    ]
    id_map = {c.card_id: c for c in state.cards}

    for card in state.cards:
        if card.rect is None:
            continue
        x, y, w, h = card.rect
        if card.clickable:
            col = palette[(card.type_id - 1) % len(palette)] if card.type_id > 0 else (200, 200, 200)
            cv2.rectangle(vis, (x, y), (x + w, y + h), col, 2)
            cv2.rectangle(vis, (x, y), (x + 26, y + 16), (20, 28, 45), -1)
            cv2.putText(vis, f"T{card.type_id}", (x + 2, y + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)
        else:
            cv2.rectangle(vis, (x, y), (x + w, y + h), (150, 155, 165), 1)

    if decision is not None and decision.action_kind == SolverActionKind.CLICK_CARD:
        for idx, cid in enumerate(decision.plan_card_ids[:3]):
            card = id_map.get(cid)
            if card is None or card.rect is None:
                continue
            x, y, w, h = card.rect
            col = (0, 230, 255) if idx == 0 else (255, 195, 40)
            thick = 4 if idx == 0 else 2
            cv2.rectangle(vis, (x - 2, y - 2), (x + w + 2, y + h + 2), col, thick)
            cv2.circle(vis, (x + w - 10, y + 10), 11, (20, 160, 90) if idx == 0 else (180, 110, 20), -1)
            cv2.putText(vis, str(idx + 1), (x + w - 14, y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2, cv2.LINE_AA)
    elif decision is not None and decision.action_kind in (
        SolverActionKind.PROP_MOVE_OUT,
        SolverActionKind.PROP_SHUFFLE,
        SolverActionKind.PROP_UNDO,
    ):
        key_map = {
            SolverActionKind.PROP_MOVE_OUT: "move_out",
            SolverActionKind.PROP_SHUFFLE: "shuffle",
            SolverActionKind.PROP_UNDO: "undo",
        }
        ppos = state.layout.prop_centers.get(key_map[decision.action_kind])
        if ppos is not None:
            cv2.circle(vis, ppos, 32, (0, 180, 255), 4)

    return vis


class Match3SimulatorDialog(QDialog):
    """Interactive simulator + real screenshot inspector dialog."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("🐑 羊了个羊 · AI 通关模拟演练 & 实机截图识别测试")
        self.resize(520, 820)
        self.setStyleSheet(
            """
            QDialog { background-color: #0f172a; color: #f8fafc; font-family: 'Microsoft YaHei UI'; }
            QTabWidget::pane { border: 1px solid #334155; border-radius: 6px; padding: 6px; }
            QTabBar::tab {
                background: #1e293b; color: #cbd5e1; padding: 7px 14px;
                border-top-left-radius: 6px; border-top-right-radius: 6px; margin-right: 4px;
            }
            QTabBar::tab:selected { background: #059669; color: #ffffff; font-weight: bold; }
            QPushButton {
                background-color: #1e293b; color: #f8fafc; border: 1px solid #334155;
                border-radius: 6px; padding: 6px 10px; font-weight: 600;
            }
            QPushButton:hover { background-color: #334155; border-color: #38bdf8; }
            QPushButton#primary { background-color: #059669; border-color: #10b981; }
            QPushButton#primary:hover { background-color: #10b981; }
            QComboBox {
                background-color: #1e293b; color: #f8fafc; border: 1px solid #334155;
                border-radius: 6px; padding: 5px 8px;
            }
            QLabel#info { color: #34d399; font-size: 13px; font-weight: bold; }
            """
        )

        self._game: Optional[YangLeGeYangGame] = None
        self._seed_counter = 2026
        self._sim_timer = QTimer(self)
        self._sim_timer.setInterval(180)
        self._sim_timer.timeout.connect(self._sim_step)

        self._build_ui()
        QShortcut(QKeySequence("Ctrl+V"), self, self._paste_screenshot)
        self._new_sim_game()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        self._tabs = QTabWidget()
        root.addWidget(self._tabs)

        # ---- Tab 1: Interactive Fog-of-War AI Simulator ----
        t1 = QWidget()
        l1 = QVBoxLayout(t1)
        row1 = QHBoxLayout()
        self._combo_diff = QComboBox()
        self._combo_diff.addItem("第一关 (18张)", "level1")
        self._combo_diff.addItem("中等难度 (90张/5层)", "medium")
        self._combo_diff.addItem("第二关困难 (144张/7层)", "level2_hard")
        self._combo_diff.addItem("真实大别墅 (186张/11层+盲盒)", "level2_villa")
        self._combo_diff.addItem("地狱难度 (180张/9层)", "hell")
        self._combo_diff.setCurrentIndex(3)
        btn_new = QPushButton("新开一局")
        btn_new.clicked.connect(self._new_sim_game)
        btn_step = QPushButton("AI 走一步")
        btn_step.clicked.connect(self._sim_step)
        self._btn_play = QPushButton("▶ AI 自动通关")
        self._btn_play.setObjectName("primary")
        self._btn_play.clicked.connect(self._toggle_sim_play)
        row1.addWidget(self._combo_diff, 1)
        row1.addWidget(btn_new)
        row1.addWidget(btn_step)
        row1.addWidget(self._btn_play)
        l1.addLayout(row1)

        self._lbl_sim_info = QLabel("就绪")
        self._lbl_sim_info.setObjectName("info")
        self._lbl_sim_info.setWordWrap(True)
        l1.addWidget(self._lbl_sim_info)

        self._lbl_sim_canvas = QLabel()
        self._lbl_sim_canvas.setAlignment(Qt.AlignmentFlag.AlignCenter)
        l1.addWidget(self._lbl_sim_canvas, 1)
        self._tabs.addTab(t1, "🎮 AI 盲牌通关模拟器")

        # ---- Tab 2: Real Screenshot CV Inspector ----
        t2 = QWidget()
        l2 = QVBoxLayout(t2)
        row2 = QHBoxLayout()
        btn_open = QPushButton("打开实机截图...")
        btn_open.clicked.connect(self._open_screenshot)
        btn_paste = QPushButton("粘贴截图 (Ctrl+V)")
        btn_paste.setObjectName("primary")
        btn_paste.clicked.connect(self._paste_screenshot)
        row2.addWidget(btn_open)
        row2.addWidget(btn_paste)
        row2.addStretch()
        l2.addLayout(row2)

        self._lbl_cv_info = QLabel("打开或 Ctrl+V 粘贴一张 PC 微信《羊了个羊》截图，立即测试识别与 AI 推荐")
        self._lbl_cv_info.setObjectName("info")
        self._lbl_cv_info.setWordWrap(True)
        l2.addWidget(self._lbl_cv_info)

        self._lbl_cv_canvas = QLabel()
        self._lbl_cv_canvas.setAlignment(Qt.AlignmentFlag.AlignCenter)
        l2.addWidget(self._lbl_cv_canvas, 1)
        self._tabs.addTab(t2, "🖼 实机截图识别测试")

    def closeEvent(self, event) -> None:
        self._sim_timer.stop()
        super().closeEvent(event)

    def _new_sim_game(self) -> None:
        self._sim_timer.stop()
        self._btn_play.setText("▶ AI 自动通关")
        diff = str(self._combo_diff.currentData())
        self._seed_counter += 13
        self._game = YangLeGeYangGame.generate(diff, seed=self._seed_counter)
        self._render_sim("新局已生成（严格盲牌视野：AI 仅能看到最上层与部分露出的下一层暗牌）")

    def _toggle_sim_play(self) -> None:
        if self._sim_timer.isActive():
            self._sim_timer.stop()
            self._btn_play.setText("▶ AI 自动通关")
        else:
            if self._game is None or self._game.is_won() or self._game.is_lost():
                self._new_sim_game()
            self._sim_timer.start()
            self._btn_play.setText("⏸ 暂停演练")

    def _sim_step(self) -> None:
        if self._game is None or self._game.is_won() or self._game.is_lost():
            self._sim_timer.stop()
            self._btn_play.setText("▶ AI 自动通关")
            return

        nodes, tray = self._game.observe_fog_of_war()
        dec = decide_next_action(nodes, tray, props=self._game.props, max_depth=10, beam_width=320, time_limit_ms=30)

        msg = dec.reason
        if dec.action_kind == SolverActionKind.CLICK_CARD and dec.target_card_id is not None:
            self._game.click_card(dec.target_card_id)
        elif dec.action_kind == SolverActionKind.PROP_MOVE_OUT:
            self._game.use_move_out()
        elif dec.action_kind == SolverActionKind.PROP_SHUFFLE:
            self._game.use_shuffle()
        elif dec.action_kind == SolverActionKind.PROP_UNDO:
            self._game.use_undo()
        else:
            self._sim_timer.stop()
            self._btn_play.setText("▶ AI 自动通关")

        if self._game.is_won():
            self._sim_timer.stop()
            self._btn_play.setText("▶ AI 自动通关")
            msg = f"🎉 通关成功！共点击 {self._game.clicks} 次，消耗道具 {self._game.props_used} 次！"
        elif self._game.is_lost():
            self._sim_timer.stop()
            self._btn_play.setText("▶ AI 自动通关")
            msg = f"卡槽满 7/7 失败（已消除 {len(self._game.cards) - self._game.remaining_count() - len(self._game.tray)}/{len(self._game.cards)}）"

        self._render_sim(msg, highlight_id=dec.target_card_id if not self._game.is_won() else None)

    def _render_sim(self, msg: str, highlight_id: Optional[int] = None) -> None:
        if self._game is None:
            return
        frame, _meta = self._game.render_frame(width=420, height=760)
        rem = self._game.remaining_count()
        total = len(self._game.cards)
        cleared = total - rem - len(self._game.tray)
        props_txt = (
            f"移出:{'✓' if self._game.props.move_out else '✗'} "
            f"撤回:{'✓' if self._game.props.undo else '✗'} "
            f"洗牌:{'✓' if self._game.props.shuffle else '✗'}"
        )
        self._lbl_sim_info.setText(
            f"已消 {cleared}/{total} | 剩余 {rem} | 卡槽 {len(self._game.tray)}/7 | {props_txt}\n{msg}"
        )
        self._lbl_sim_canvas.setPixmap(_bgr_to_pixmap(frame, 440, 650))

    def _open_screenshot(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "选择《羊了个羊》截图", "", "图片 (*.png *.jpg *.jpeg *.bmp *.webp);;所有文件 (*.*)"
        )
        if not path:
            return
        data = np.fromfile(path, dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img is None:
            QMessageBox.warning(self, "读取失败", "无法解码该图片。")
            return
        self.inspect_image(img)

    def _paste_screenshot(self) -> None:
        qimg = QApplication.clipboard().image()
        if qimg.isNull():
            return
        qimg = qimg.convertToFormat(QImage.Format.Format_RGBA8888)
        w, h = qimg.width(), qimg.height()
        ptr = qimg.bits()
        ptr.setsize(h * w * 4)
        arr = np.frombuffer(ptr, dtype=np.uint8).reshape((h, w, 4))
        img_bgr = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
        self._tabs.setCurrentIndex(1)
        self.inspect_image(img_bgr)

    def inspect_image(self, img_bgr: np.ndarray) -> None:
        layout = detect_game_layout(img_bgr)
        if layout is None:
            self._lbl_cv_info.setText("未能识别到游戏区域与 7 格卡槽，请确认截图包含完整游戏界面。")
            return
        bank = IconBank()
        state = detect_board_state(img_bgr, layout, bank, detect_dark_peek=True)
        dec = decide_next_action(state.cards, state.tray_types, props=PropAvailability(), max_depth=10, beam_width=340, time_limit_ms=35)
        vis = _draw_cv_annotations(img_bgr, state, dec)

        # Crop to canvas for clean display
        cx, cy, cw, ch = layout.canvas_rect
        crop = vis[cy:cy + ch, cx:cx + cw]
        self._lbl_cv_canvas.setPixmap(_bgr_to_pixmap(crop, 440, 650))
        self._lbl_cv_info.setText(
            f"识别亮牌 {state.bright_count} 张 · 暗牌 {state.dark_count} 张 · 图标聚类 {bank.num_types} 类 · "
            f"卡槽 {len(state.tray_types)}/7\nAI 决策 ({dec.elapsed_ms:.1f}ms): {dec.reason}"
        )
