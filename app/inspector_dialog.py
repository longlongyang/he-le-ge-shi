"""
Screenshot Tester, Board Verifier/Editor, and Step-by-Step Replay Dialog.

Allows users to:
- Load any local screenshot (including Unicode Chinese paths) or paste from clipboard (Ctrl+V).
- Inspect the auto-detected 16x10 board and every recognized digit (low-confidence cells highlighted).
- Click any cell to manually edit a digit (0..9) and re-solve instantly.
- Step through the entire optimal solution visually with highlighted rectangles and move list.
"""
from __future__ import annotations

from typing import List, Optional

import cv2
import numpy as np
from PyQt6.QtCore import QRectF, Qt
from PyQt6.QtGui import (
    QColor,
    QFont,
    QImage,
    QKeySequence,
    QPainter,
    QPen,
    QPixmap,
    QShortcut,
)
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from solver.engine import SolveResult, SolverMove, solve_board
from vision import BoardGrid, COLS, DigitRecognizer, ROWS, detect_board


class BoardPreviewCanvas(QWidget):
    """Renders the board image (or clean synthetic 16x10 grid) with current step highlight."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(340, 540)
        self._img_pixmap: Optional[QPixmap] = None
        self._board: Optional[BoardGrid] = None
        self._grid: np.ndarray = np.zeros((ROWS, COLS), dtype=np.int32)
        self._conf: np.ndarray = np.ones((ROWS, COLS), dtype=np.float32)
        self._moves: List[SolverMove] = []
        self._step_idx: int = 0
        self._on_cell_clicked = None

    def set_cell_click_handler(self, cb):
        self._on_cell_clicked = cb

    def set_data(
        self,
        img_bgr: Optional[np.ndarray],
        board: Optional[BoardGrid],
        grid: np.ndarray,
        conf: np.ndarray,
        moves: List[SolverMove],
        step_idx: int = 0,
    ) -> None:
        self._board = board
        self._grid = grid.copy()
        self._conf = conf.copy()
        self._moves = moves
        self._step_idx = step_idx

        if img_bgr is not None and board is not None:
            H, W = img_bgr.shape[:2]
            x0 = max(0, int(round(board.x0 - board.cell_w * 0.25)))
            y0 = max(0, int(round(board.y0 - board.cell_h * 0.25)))
            x1 = min(W, int(round(board.x1 + board.cell_w * 0.25)))
            y1 = min(H, int(round(board.y1 + board.cell_h * 0.25)))
            crop = img_bgr[y0:y1, x0:x1]
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            ch, cw, _ = rgb.shape
            qimg = QImage(rgb.data, cw, ch, 3 * cw, QImage.Format.Format_RGB888).copy()
            self._img_pixmap = QPixmap.fromImage(qimg)
            self._crop_origin = (x0, y0)
            self._crop_size = (cw, ch)
        else:
            self._img_pixmap = None
            self._crop_origin = (0, 0)
            self._crop_size = (1, 1)
        self.update()

    def set_step(self, idx: int) -> None:
        self._step_idx = max(0, min(idx, len(self._moves)))
        self.update()

    def _compute_draw_rect(self) -> QRectF:
        pad = 12.0
        avail_w = max(40.0, self.width() - 2 * pad)
        avail_h = max(64.0, self.height() - 2 * pad)
        target_ratio = COLS / float(ROWS)
        if avail_w / avail_h > target_ratio:
            h = avail_h
            w = h * target_ratio
        else:
            w = avail_w
            h = w / target_ratio
        return QRectF((self.width() - w) / 2.0, (self.height() - h) / 2.0, w, h)

    def _board_state_at_step(self) -> np.ndarray:
        g = self._grid.copy()
        for i in range(min(self._step_idx, len(self._moves))):
            for tr, tc, _ in self._moves[i].tiles:
                g[tr, tc] = 0
        return g

    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton or self._on_cell_clicked is None:
            return
        rect = self._compute_draw_rect()
        pt = event.position()
        if not rect.contains(pt):
            return
        c = int((pt.x() - rect.left()) / (rect.width() / COLS))
        r = int((pt.y() - rect.top()) / (rect.height() / ROWS))
        if 0 <= r < ROWS and 0 <= c < COLS:
            self._on_cell_clicked(r, c)

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), QColor(15, 23, 42))

        grid_rect = self._compute_draw_rect()
        cw = grid_rect.width() / COLS
        ch = grid_rect.height() / ROWS

        # Draw wooden background
        painter.setPen(QPen(QColor(146, 102, 58), 3))
        painter.setBrush(QColor(186, 134, 82))
        painter.drawRoundedRect(grid_rect.adjusted(-4, -4, 4, 4), 8, 8)

        cur_board = self._board_state_at_step()

        # Draw grid lines & tiles
        font = QFont("Segoe UI", max(9, int(min(cw, ch) * 0.44)), QFont.Weight.Bold)
        painter.setFont(font)

        for r in range(ROWS):
            for c in range(COLS):
                cell_r = QRectF(grid_rect.left() + c * cw, grid_rect.top() + r * ch, cw, ch)
                painter.setPen(QPen(QColor(155, 108, 60, 140), 1))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawRect(cell_r)

                val = int(cur_board[r, c])
                if val <= 0:
                    continue
                # Baozi circle
                baozi = cell_r.adjusted(cw * 0.10, ch * 0.10, -cw * 0.10, -ch * 0.10)
                low_c = self._conf[r, c] < 0.78
                painter.setPen(QPen(QColor(245, 158, 11) if low_c else QColor(200, 195, 185), 1.5))
                painter.setBrush(QColor(254, 243, 199) if low_c else QColor(250, 250, 250))
                painter.drawEllipse(baozi)

                painter.setPen(QColor(25, 25, 25))
                painter.drawText(baozi, Qt.AlignmentFlag.AlignCenter, str(val))

        # Highlight next step (preview)
        if (self._step_idx + 1) < len(self._moves):
            nxt = self._moves[self._step_idx + 1]
            nr = QRectF(
                grid_rect.left() + nxt.c1 * cw + 2,
                grid_rect.top() + nxt.r1 * ch + 2,
                (nxt.c2 - nxt.c1 + 1) * cw - 4,
                (nxt.r2 - nxt.r1 + 1) * ch - 4,
            )
            painter.setPen(QPen(QColor(56, 189, 248, 200), 2, Qt.PenStyle.DashLine))
            painter.setBrush(QColor(56, 189, 248, 30))
            painter.drawRoundedRect(nr, 6, 6)

        # Highlight current step
        if self._step_idx < len(self._moves):
            cur = self._moves[self._step_idx]
            cr = QRectF(
                grid_rect.left() + cur.c1 * cw + 1,
                grid_rect.top() + cur.r1 * ch + 1,
                (cur.c2 - cur.c1 + 1) * cw - 2,
                (cur.r2 - cur.r1 + 1) * ch - 2,
            )
            painter.setPen(QPen(QColor(253, 224, 71), 3.2))
            painter.setBrush(QColor(16, 185, 129, 55))
            painter.drawRoundedRect(cr, 7, 7)


class BoardInspectorDialog(QDialog):
    """Interactive screenshot tester, digit editor, and full move-sequence replay window."""

    def __init__(self, recognizer: DigitRecognizer, parent=None):
        super().__init__(parent)
        self.setWindowTitle("合了个十 · 截图测试 / 盘面校验与推演")
        self.resize(780, 680)
        self.setStyleSheet(
            """
            QDialog { background-color: #0f172a; color: #f8fafc; font-family: 'Microsoft YaHei UI'; }
            QPushButton {
                background-color: #1e293b; color: #f8fafc; border: 1px solid #334155;
                border-radius: 6px; padding: 6px 12px; font-weight: 600;
            }
            QPushButton:hover { background-color: #334155; border-color: #38bdf8; }
            QPushButton#primary { background-color: #059669; border-color: #10b981; }
            QPushButton#primary:hover { background-color: #10b981; }
            QListWidget {
                background-color: #1e293b; border: 1px solid #334155; border-radius: 6px;
                color: #e2e8f0; font-size: 13px; padding: 4px;
            }
            QListWidget::item:selected { background-color: #0369a1; color: #ffffff; border-radius: 4px; }
            QComboBox {
                background-color: #1e293b; color: #f8fafc; border: 1px solid #334155;
                border-radius: 6px; padding: 5px 10px;
            }
            QLabel#stat { color: #34d399; font-size: 14px; font-weight: bold; }
            """
        )

        self._recognizer = recognizer
        self._img_bgr: Optional[np.ndarray] = None
        self._board: Optional[BoardGrid] = None
        self._grid: np.ndarray = np.zeros((ROWS, COLS), dtype=np.int32)
        self._conf: np.ndarray = np.ones((ROWS, COLS), dtype=np.float32)
        self._result: Optional[SolveResult] = None
        self._step_idx: int = 0

        self._build_ui()
        QShortcut(QKeySequence("Ctrl+V"), self, self._paste_clipboard)
        QShortcut(QKeySequence(Qt.Key.Key_Right), self, self._next_step)
        QShortcut(QKeySequence(Qt.Key.Key_Left), self, self._prev_step)

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setSpacing(10)

        # Top toolbar
        top = QHBoxLayout()
        btn_open = QPushButton("打开截图...")
        btn_open.clicked.connect(self._open_file)
        btn_paste = QPushButton("粘贴截图 (Ctrl+V)")
        btn_paste.clicked.connect(self._paste_clipboard)
        self._mode_combo = QComboBox()
        self._mode_combo.addItem("极速求解 (0.5s)", 500)
        self._mode_combo.addItem("均衡求解 (1.5s)", 1500)
        self._mode_combo.addItem("极限冲榜 (4.0s)", 4000)
        self._mode_combo.setCurrentIndex(1)
        btn_solve = QPushButton("重新求解最佳组合")
        btn_solve.setObjectName("primary")
        btn_solve.clicked.connect(self._run_solve)

        top.addWidget(btn_open)
        top.addWidget(btn_paste)
        top.addStretch()
        top.addWidget(self._mode_combo)
        top.addWidget(btn_solve)
        root.addLayout(top)

        self._stat_label = QLabel("请打开或粘贴一张游戏截图（也可点击盘面任意格子修改数字）")
        self._stat_label.setObjectName("stat")
        root.addWidget(self._stat_label)

        # Body: left canvas, right move list
        body = QHBoxLayout()
        self._canvas = BoardPreviewCanvas(self)
        self._canvas.set_cell_click_handler(self._on_cell_clicked)
        body.addWidget(self._canvas, 3)

        right = QVBoxLayout()
        right.addWidget(QLabel("最优消除步骤列表（点击或按 ← / → 切换）："))
        self._list = QListWidget()
        self._list.currentRowChanged.connect(self._on_list_row_changed)
        right.addWidget(self._list, 1)

        nav = QHBoxLayout()
        btn_prev = QPushButton("◀ 上一步")
        btn_prev.clicked.connect(self._prev_step)
        btn_next = QPushButton("下一步 ▶")
        btn_next.clicked.connect(self._next_step)
        btn_reset = QPushButton("回到开头")
        btn_reset.clicked.connect(lambda: self._goto_step(0))
        nav.addWidget(btn_prev)
        nav.addWidget(btn_next)
        nav.addWidget(btn_reset)
        right.addLayout(nav)
        body.addLayout(right, 2)
        root.addLayout(body, 1)

    def load_state(
        self,
        img_bgr: Optional[np.ndarray],
        board: Optional[BoardGrid],
        grid: np.ndarray,
        conf: np.ndarray,
        result: Optional[SolveResult],
        step_idx: int = 0,
    ) -> None:
        self._img_bgr = img_bgr
        self._board = board
        self._grid = grid.copy()
        self._conf = conf.copy()
        self._result = result
        self._step_idx = step_idx
        self._refresh_views()

    def _open_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择游戏截图",
            "",
            "图片文件 (*.png *.jpg *.jpeg *.bmp *.webp);;所有文件 (*.*)",
        )
        if not path:
            return
        try:
            data = np.fromfile(path, dtype=np.uint8)
            img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        except Exception as e:
            QMessageBox.warning(self, "读取失败", f"无法读取图片：{e}")
            return
        if img is None:
            QMessageBox.warning(self, "读取失败", "图片解码失败，请确认文件有效。")
            return
        self._process_image(img)

    def _paste_clipboard(self) -> None:
        clip = QApplication.clipboard()
        qimg = clip.image()
        if qimg.isNull():
            QMessageBox.information(self, "剪贴板为空", "剪贴板中没有图片，请先截图或复制图片。")
            return
        qimg = qimg.convertToFormat(QImage.Format.Format_RGBA8888)
        w, h = qimg.width(), qimg.height()
        ptr = qimg.bits()
        ptr.setsize(h * w * 4)
        arr = np.frombuffer(ptr, dtype=np.uint8).reshape((h, w, 4))
        img_bgr = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
        self._process_image(img_bgr)

    def _process_image(self, img_bgr: np.ndarray) -> None:
        board = detect_board(img_bgr)
        if board is None:
            QMessageBox.warning(self, "未检测到棋盘", "未能在图片中自动定位到 16×10 木质棋盘。")
            return
        rec = self._recognizer.recognize_board(img_bgr, board)
        self._img_bgr = img_bgr
        self._board = board
        self._grid = rec.grid
        self._conf = rec.confidences
        self._run_solve()

    def _run_solve(self) -> None:
        if int((self._grid > 0).sum()) < 2:
            self._stat_label.setText("当前盘面数字不足，无法求解。")
            return
        ms = int(self._mode_combo.currentData())
        self._stat_label.setText(f"正在计算全局最优解 ({ms / 1000:.1f}s)...")
        QApplication.processEvents()
        self._result = solve_board(self._grid, time_limit_ms=ms)
        self._step_idx = 0
        self._refresh_views()

    def _refresh_views(self) -> None:
        moves = self._result.moves if self._result is not None else []
        self._canvas.set_data(self._img_bgr, self._board, self._grid, self._conf, moves, self._step_idx)

        self._list.blockSignals(True)
        self._list.clear()
        for m in moves:
            item = QListWidgetItem(
                f"第 {m.step_index:2d} 步 | ({m.r1+1},{m.c1+1})→({m.r2+1},{m.c2+1}) | {m.formula_str}  (+{m.score_gain} → {m.cumulative_score}分)"
            )
            self._list.addItem(item)
        if moves and self._step_idx < len(moves):
            self._list.setCurrentRow(self._step_idx)
        self._list.blockSignals(False)

        if self._result is not None:
            opt = " [理论最优!]" if self._result.is_proven_optimal else ""
            low_cnt = int(((self._grid > 0) & (self._conf < 0.78)).sum())
            warn = f" | 待复核格子: {low_cnt}" if low_cnt > 0 else " | 识别置信度极佳"
            self._stat_label.setText(
                f"预测最终得分: {self._result.projected_total} / 160 🥟 "
                f"(共 {len(moves)} 步, 理论上限 {self._result.upper_bound}, 耗时 {self._result.elapsed_ms:.0f}ms){opt}{warn}"
            )

    def _on_cell_clicked(self, r: int, c: int) -> None:
        cur_val = int(self._grid[r, c])
        val, ok = QInputDialog.getInt(
            self,
            f"修改格子 ({r+1}行, {c+1}列)",
            "请输入数字 (0 表示空位, 1~9 表示包子数字):",
            cur_val,
            0,
            9,
            1,
        )
        if ok and val != cur_val:
            self._grid[r, c] = val
            self._conf[r, c] = 1.0
            self._run_solve()

    def _on_list_row_changed(self, row: int) -> None:
        if row >= 0:
            self._step_idx = row
            self._canvas.set_step(row)

    def _goto_step(self, idx: int) -> None:
        if self._result is None:
            return
        idx = max(0, min(idx, len(self._result.moves)))
        self._step_idx = idx
        self._canvas.set_step(idx)
        if idx < self._list.count():
            self._list.blockSignals(True)
            self._list.setCurrentRow(idx)
            self._list.blockSignals(False)

    def _next_step(self) -> None:
        self._goto_step(self._step_idx + 1)

    def _prev_step(self) -> None:
        self._goto_step(self._step_idx - 1)
