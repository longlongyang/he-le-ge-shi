"""
Entrypoint for the '合了个十' (羊了个羊 · 干了个饭) Windows Desktop Overlay Assistant.

Usage:
    python -m app.main
    python -m app.main --image path/to/screenshot.jpg   # open directly in screenshot test mode
"""
from __future__ import annotations

import argparse
import os
import sys

# Ensure project root is on sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from app.win32_utils import enable_dpi_awareness


def main() -> int:
    parser = argparse.ArgumentParser(description="合了个十 · Windows 桌面悬浮最优解助手")
    parser.add_argument("--image", type=str, default=None, help="直接加载一张游戏截图进行识别与推演")
    args = parser.parse_args()

    # Enable Per-Monitor V2 DPI Awareness BEFORE initializing QApplication
    enable_dpi_awareness()

    from PyQt6.QtWidgets import QApplication
    from app.control_panel import ControlPanelWindow

    app = QApplication(sys.argv)
    app.setApplicationName("合了个十 · 最优解助手")

    panel = ControlPanelWindow()
    # Place neatly near top-right of primary screen
    screen = app.primaryScreen()
    if screen is not None:
        geo = screen.availableGeometry()
        panel.move(geo.right() - panel.width() - 36, geo.top() + 80)
    panel.show()

    if args.image:
        import cv2
        import numpy as np

        data = np.fromfile(args.image, dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img is not None:
            panel.open_inspector()
            if panel._inspector is not None:
                panel._inspector._process_image(img)

    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
