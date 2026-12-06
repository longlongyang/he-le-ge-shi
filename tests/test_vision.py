"""
Build canonical templates from the real screenshot and run comprehensive
board-detection + digit-recognition accuracy and robustness tests.
"""
import os
import sys
import time

import cv2
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from vision import (
    DEFAULT_TEMPLATE_PATH,
    DigitRecognizer,
    build_templates_from_image,
    detect_board,
    get_occupancy_mask_fast,
)

GROUND_TRUTH = np.array([
    [4, 9, 6, 4, 8, 8, 1, 2, 5, 9],
    [7, 3, 1, 9, 1, 3, 6, 8, 4, 9],
    [2, 8, 5, 3, 3, 7, 6, 5, 2, 8],
    [7, 4, 5, 5, 7, 8, 8, 7, 5, 3],
    [9, 9, 8, 7, 4, 2, 5, 2, 4, 2],
    [9, 4, 7, 8, 1, 1, 8, 8, 7, 2],
    [4, 5, 9, 5, 7, 7, 9, 1, 9, 8],
    [8, 5, 9, 1, 9, 1, 2, 7, 1, 4],
    [5, 2, 9, 4, 6, 8, 3, 7, 8, 6],
    [6, 2, 6, 6, 6, 2, 6, 8, 2, 1],
    [6, 5, 8, 2, 3, 8, 3, 5, 3, 6],
    [2, 8, 4, 9, 3, 1, 9, 5, 1, 3],
    [2, 4, 7, 8, 6, 4, 9, 8, 3, 3],
    [3, 3, 9, 9, 5, 4, 6, 4, 1, 7],
    [1, 6, 1, 7, 7, 9, 6, 6, 6, 2],
    [8, 4, 5, 7, 2, 3, 1, 8, 3, 8],
], dtype=np.int32)


def imread_unicode(path: str) -> np.ndarray:
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def main():
    img_path = sys.argv[1]
    img = imread_unicode(img_path)
    assert img is not None, f"Failed to load {img_path}"
    print(f"Loaded sample screenshot: {img.shape}")

    # 1. Auto-detect board on original screenshot
    t0 = time.perf_counter()
    board = detect_board(img)
    t_det = (time.perf_counter() - t0) * 1000
    assert board is not None, "Failed to detect board on original screenshot!"
    print(
        f"[Original] Detected board in {t_det:.1f}ms: "
        f"grid=({board.x0:.1f},{board.y0:.1f})-({board.x1:.1f},{board.y1:.1f}) "
        f"cell={board.cell_w:.2f}x{board.cell_h:.2f} conf={board.confidence:.3f}"
    )

    # 2. Build and save canonical templates
    tmpl_info = build_templates_from_image(img, board, GROUND_TRUTH, DEFAULT_TEMPLATE_PATH)
    print(f"Saved canonical templates to {DEFAULT_TEMPLATE_PATH}")
    print("  Template aspects:", np.round(tmpl_info["tmpl_aspect"], 3))
    print("  Template holes (cnt, y):", np.round(tmpl_info["tmpl_holes"], 2).tolist())

    recognizer = DigitRecognizer(DEFAULT_TEMPLATE_PATH)

    # 3. Verify original image 160/160
    t0 = time.perf_counter()
    res = recognizer.recognize_board(img, board)
    t_rec = (time.perf_counter() - t0) * 1000
    matches = int((res.grid == GROUND_TRUTH).sum())
    print(
        f"[Original] Accuracy: {matches}/160 | min_conf={res.confidences.min():.3f} "
        f"| low_conf={len(res.low_conf_cells)} | time={t_rec:.1f}ms"
    )
    if matches < 160:
        for r in range(16):
            for c in range(10):
                if res.grid[r, c] != GROUND_TRUTH[r, c]:
                    print(f"  MISMATCH ({r},{c}): pred={res.grid[r,c]} gt={GROUND_TRUTH[r,c]} conf={res.confidences[r,c]:.3f}")
        sys.exit(1)

    # 4. Multi-scale tests (simulating PC WeChat mini-game window sizes!)
    for scale in [0.22, 0.30, 0.40, 0.55, 0.75]:
        small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        b = detect_board(small)
        assert b is not None, f"detect_board failed at scale {scale}"
        r_res = recognizer.recognize_board(small, b)
        acc = int((r_res.grid == GROUND_TRUTH).sum())
        print(
            f"[Scale {scale:.2f} -> {small.shape[1]}x{small.shape[0]}, cell={b.cell_w:.1f}px] "
            f"Accuracy: {acc}/160 | min_conf={r_res.confidences.min():.3f}"
        )
        assert acc == 160, f"Scale {scale} got only {acc}/160!"

    # 5. Embedded inside a busy 1920x1080 desktop screenshot (simulating PC WeChat!)
    desktop = np.full((1080, 1920, 3), (32, 34, 38), dtype=np.uint8)
    # Add fake white browser panel, fake brown/wood icons, fake text lines
    cv2.rectangle(desktop, (40, 40), (800, 1020), (245, 245, 245), -1)
    cv2.rectangle(desktop, (100, 100), (300, 260), (80, 140, 200), -1)
    cv2.rectangle(desktop, (1400, 120), (1860, 960), (45, 45, 50), -1)
    # Paste scaled game window (typical PC WeChat size ~420x933)
    win_h = 900
    win_w = int(round(img.shape[1] * win_h / img.shape[0]))
    game_win = cv2.resize(img, (win_w, win_h), interpolation=cv2.INTER_AREA)
    wx, wy = 900, 90
    desktop[wy:wy+win_h, wx:wx+win_w] = game_win
    t0 = time.perf_counter()
    b_desk = detect_board(desktop)
    t_d = (time.perf_counter() - t0) * 1000
    assert b_desk is not None, "Failed to detect board inside 1920x1080 desktop!"
    r_desk = recognizer.recognize_board(desktop, b_desk)
    acc_desk = int((r_desk.grid == GROUND_TRUTH).sum())
    print(f"[Desktop 1920x1080 w/ PC WeChat {win_w}x{win_h}] detect={t_d:.1f}ms | Accuracy: {acc_desk}/160")
    assert acc_desk == 160, f"Desktop test got {acc_desk}/160"

    # 6. Partially-cleared mid-game board test (35% and 70% cleared!)
    # Sample real wood background pixel from between cell (0,0) and (0,1)
    mid_y = int(round(board.y0 + 0.05 * board.cell_h))
    mid_x = int(round(board.x0 + 0.5 * board.cell_w))
    wood_color = img[mid_y, mid_x].copy()

    rng = np.random.default_rng(42)
    for clear_frac in [0.35, 0.70]:
        mid_img = game_win.copy()
        b_win = detect_board(mid_img)
        assert b_win is not None
        gt_mid = GROUND_TRUTH.copy()
        cleared_mask = rng.random((16, 10)) < clear_frac
        for r in range(16):
            for c in range(10):
                if cleared_mask[r, c]:
                    x, y, cw, ch = b_win.cell_rect(r, c)
                    x0, y0 = int(round(x + 2)), int(round(y + 2))
                    x1, y1 = int(round(x + cw - 2)), int(round(y + ch - 2))
                    mid_img[y0:y1, x0:x1] = wood_color
                    gt_mid[r, c] = 0
        # Re-detect from scratch on partially cleared board!
        b_mid = detect_board(mid_img)
        assert b_mid is not None, f"detect_board failed on {int(clear_frac*100)}% cleared board!"
        r_mid = recognizer.recognize_board(mid_img, b_mid)
        acc_mid = int((r_mid.grid == gt_mid).sum())
        t0 = time.perf_counter()
        occ_fast = get_occupancy_mask_fast(mid_img, b_mid)
        t_fast = (time.perf_counter() - t0) * 1000
        occ_acc = int((occ_fast == (gt_mid > 0)).sum())
        print(
            f"[Mid-game {int(clear_frac*100)}% cleared] Full Rec: {acc_mid}/160 | "
            f"Fast Occ: {occ_acc}/160 in {t_fast:.2f}ms"
        )
        assert acc_mid == 160, f"Mid-game {clear_frac} full rec got {acc_mid}/160"
        assert occ_acc == 160, f"Mid-game {clear_frac} fast occ got {occ_acc}/160"

    # 7. JPEG compression artifact test (quality=45)
    ok, enc = cv2.imencode(".jpg", game_win, [int(cv2.IMWRITE_JPEG_QUALITY), 45])
    assert ok
    noisy = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    b_n = detect_board(noisy)
    assert b_n is not None
    r_n = recognizer.recognize_board(noisy, b_n)
    acc_n = int((r_n.grid == GROUND_TRUTH).sum())
    print(f"[JPEG Q=45 compressed] Accuracy: {acc_n}/160")
    assert acc_n == 160, f"JPEG Q=45 got {acc_n}/160"

    print("\nALL VISION TESTS PASSED 100%!")


if __name__ == "__main__":
    main()
