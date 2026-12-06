"""
Entrypoint for the '羊了个羊' Main 3-Match Windows Desktop Assistant.

Usage:
    python -m ylgy_match3.app.main
    python -m ylgy_match3.app.main --simulator
    python -m ylgy_match3.app.main --image path/to/screenshot.jpg
"""
from __future__ import annotations

import argparse
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from app.win32_utils import enable_dpi_awareness


def main() -> int:
    parser = argparse.ArgumentParser(description="🐑 羊了个羊 · 三消通关桌面悬浮助手")
    parser.add_argument("--simulator", action="store_true", help="启动时直接打开 AI 通关模拟器窗口")
    parser.add_argument("--image", type=str, default=None, help="直接加载一张实机截图测试识别与推荐")
    args = parser.parse_args()

    enable_dpi_awareness()

    from PyQt6.QtWidgets import QApplication
    from ylgy_match3.app.control_panel import Match3ControlPanel

    app = QApplication(sys.argv)
    app.setApplicationName("羊了个羊 · 三消通关助手")

    panel = Match3ControlPanel()
    screen = app.primaryScreen()
    if screen is not None:
        geo = screen.availableGeometry()
        panel.move(geo.right() - panel.width() - 36, geo.top() + 80)
    panel.show()

    if args.simulator:
        panel.open_simulator()
    elif args.image:
        import cv2
        import numpy as np

        data = np.fromfile(args.image, dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img is not None:
            panel.open_simulator()
            if panel._sim_dialog is not None:
                panel._sim_dialog._tabs.setCurrentIndex(1)
                panel._sim_dialog.inspect_image(img)

    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
