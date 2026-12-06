"""
End-to-end Windows PyQt6 smoke test (offscreen / headless safe):
Verifies all GUI components, vision pipeline, native solver.dll, overlay rendering,
inspector dialog screenshot loading, and step navigation without leaving any hanging windows.
"""
import os
import sys

# Offscreen Qt platform so smoke test runs cleanly in CI/terminal without flashing windows
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from PyQt6.QtWidgets import QApplication
from app.control_panel import ControlPanelWindow
from app.inspector_dialog import BoardInspectorDialog
from app.overlay import BoardOverlayWindow
from app.region_selector import RegionSelectorOverlay
from solver import solve_board
from vision import DEFAULT_TEMPLATE_PATH, DigitRecognizer, detect_board


def main():
    img_path = sys.argv[1]
    data = np.fromfile(img_path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    assert img is not None, f"Failed to read {img_path}"

    app = QApplication(sys.argv)

    # 1. Construct all top-level windows
    panel = ControlPanelWindow()
    overlay = BoardOverlayWindow()
    selector = RegionSelectorOverlay()
    recognizer = DigitRecognizer(DEFAULT_TEMPLATE_PATH)
    inspector = BoardInspectorDialog(recognizer)

    # 2. Full vision + solver pipeline on real screenshot
    board = detect_board(img)
    assert board is not None, "Board detection failed"
    rec = recognizer.recognize_board(img, board)
    assert int(rec.occupied.sum()) == 160, f"Expected 160 tiles, got {rec.occupied.sum()}"

    res = solve_board(rec.grid, time_limit_ms=600)
    assert res.used_native, "Expected native solver.dll / libsolver.so"
    assert res.projected_total >= 110, f"Expected high score >=110, got {res.projected_total}"
    assert len(res.moves) > 0

    # 3. Render overlay & test step navigation + digit-label toggle
    overlay.set_solution(board, res.moves, rec.grid, step_idx=0)
    overlay.resize(450, 720)
    pm1 = overlay.grab()
    assert not pm1.isNull() and pm1.width() > 0

    overlay.show_digit_labels = True
    overlay.set_step_index(1)
    pm2 = overlay.grab()
    assert not pm2.isNull()

    # 4. Test Inspector dialog loading, canvas paint, and step navigation
    inspector.load_state(img, board, rec.grid, rec.confidences, res, step_idx=0)
    inspector.resize(780, 680)
    pm3 = inspector.grab()
    assert not pm3.isNull()
    inspector._next_step()
    assert inspector._step_idx == 1
    inspector._prev_step()
    assert inspector._step_idx == 0

    # 5. Test ControlPanel HUD state & step controls
    panel._board = board
    panel._initial_grid = rec.grid.copy()
    panel._last_conf = rec.confidences.copy()
    panel._expected_occ = rec.occupied.copy()
    panel._result = res
    panel._step_idx = 0
    panel._update_hud_labels()
    assert str(res.projected_total) in panel._lbl_score.text()
    panel.next_step()
    assert panel._step_idx == 1
    panel.prev_step()
    assert panel._step_idx == 0

    panel.close()
    overlay.close()
    selector.close()
    inspector.close()
    app.quit()

    print(
        f"SMOKE TEST PASSED! score={res.projected_total}/160 (UB={res.upper_bound}), "
        f"moves={len(res.moves)}, native={res.used_native}, "
        f"overlay_render={pm1.width()}x{pm1.height()}, inspector_render={pm3.width()}x{pm3.height()}"
    )


if __name__ == "__main__":
    main()
