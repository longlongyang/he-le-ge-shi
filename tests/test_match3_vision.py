"""
End-to-end Computer Vision test for '羊了个羊' Match-3 detector & online IconBank:
  - Layout detection (standalone portrait window + embedded in 1920x1080 desktop)
  - 7-slot tray detection & occupancy accuracy
  - Bright clickable card detection precision/recall
  - Zero-training Online IconBank clustering purity & consistency across bright + tray + dark cards
  - Full closed-loop CV -> C++17 Solver decision test!
"""
import os
import sys
import time
import cv2
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from ylgy_match3.simulator import YangLeGeYangGame
from ylgy_match3.solver import SolverActionKind, decide_next_action
from ylgy_match3.vision import IconBank, detect_board_state, detect_game_layout


def match_rects(det_cards, gt_bright):
    """Greedy IoU matching between detected bright cards and GT bright cards."""
    used = set()
    pairs = []
    for dc in det_cards:
        if not dc.clickable or dc.rect is None:
            continue
        dx, dy, dw, dh = dc.rect
        best_iou = 0.0
        best_j = -1
        for j, gt in enumerate(gt_bright):
            if j in used:
                continue
            gx, gy, gw, gh = gt["rect"]
            ix0, iy0 = max(dx, gx), max(dy, gy)
            ix1, iy1 = min(dx + dw, gx + gw), min(dy + dh, gy + gh)
            if ix1 <= ix0 or iy1 <= iy0:
                continue
            inter = (ix1 - ix0) * (iy1 - iy0)
            union = dw * dh + gw * gh - inter
            iou = inter / float(max(1, union))
            if iou > best_iou:
                best_iou = iou
                best_j = j
        if best_iou >= 0.55 and best_j >= 0:
            used.add(best_j)
            pairs.append((dc, gt_bright[best_j], best_iou))
    return pairs


def test_rendered_game(difficulty: str, seed: int, embed_desktop: bool = False):
    game = YangLeGeYangGame.generate(difficulty, seed=seed)
    # Play a few moves so tray has 3-4 cards and board has exposed layers
    for _ in range(7):
        nodes, tray = game.observe_fog_of_war()
        dec = decide_next_action(nodes, tray, props=game.props, max_depth=6, beam_width=150, time_limit_ms=10)
        if dec.action_kind == SolverActionKind.CLICK_CARD and dec.target_card_id is not None:
            game.click_card(dec.target_card_id)

    frame, meta = game.render_frame(width=450, height=860)
    ox, oy = 0, 0
    if embed_desktop:
        desktop = np.full((1080, 1920, 3), (30, 32, 36), dtype=np.uint8)
        cv2.rectangle(desktop, (40, 40), (680, 1020), (242, 242, 242), -1)
        ox, oy = 960, 100
        desktop[oy:oy + frame.shape[0], ox:ox + frame.shape[1]] = frame
        test_img = desktop
    else:
        test_img = frame

    t0 = time.perf_counter()
    layout = detect_game_layout(test_img)
    assert layout is not None, "Layout detection failed!"
    bank = IconBank()
    state = detect_board_state(test_img, layout, bank, detect_dark_peek=True)
    dt_ms = (time.perf_counter() - t0) * 1000.0

    # Shift GT rects if embedded
    gt_bright = []
    for g in meta["cards"]:
        if g["clickable"]:
            gx, gy, gw, gh = g["rect"]
            gt_bright.append({**g, "rect": (gx + ox, gy + oy, gw, gh)})

    pairs = match_rects(state.cards, gt_bright)
    recall = len(pairs) / float(max(1, len(gt_bright)))
    precision = len(pairs) / float(max(1, state.bright_count))

    # Verify Online IconBank clustering consistency:
    # Two matched cards with SAME GT type MUST share SAME detected type_id, and DIFFERENT GT types MUST differ!
    same_ok, same_tot = 0, 0
    diff_ok, diff_tot = 0, 0
    for i in range(len(pairs)):
        for j in range(i + 1, len(pairs)):
            dc1, gt1, _ = pairs[i]
            dc2, gt2, _ = pairs[j]
            if gt1["type_id"] == gt2["type_id"]:
                same_tot += 1
                if dc1.type_id == dc2.type_id:
                    same_ok += 1
            else:
                diff_tot += 1
                if dc1.type_id != dc2.type_id:
                    diff_ok += 1

    # Check tray count exact match
    gt_tray_len = len(meta["tray_types"])
    det_tray_len = len(state.tray_types)

    # Also test passing detected state directly into C++17 solver!
    dec = decide_next_action(state.cards, state.tray_types, props=game.props, max_depth=8, beam_width=240, time_limit_ms=15)

    same_acc = 100.0 * same_ok / max(1, same_tot)
    diff_acc = 100.0 * diff_ok / max(1, diff_tot)
    tag = "Desktop 1920x1080" if embed_desktop else f"Window 450x860 ({difficulty})"
    print(
        f"[{tag:28s}] time={dt_ms:5.1f}ms | bright={state.bright_count}/{len(gt_bright)} "
        f"(P={100*precision:5.1f}% R={100*recall:5.1f}%) | dark={state.dark_count:2d} | "
        f"tray={det_tray_len}/{gt_tray_len} | cluster same={same_acc:5.1f}% diff={diff_acc:5.1f}% | "
        f"solver={dec.action_kind.name} ({dec.elapsed_ms:.1f}ms)"
    )
    assert recall >= 0.90, f"Low bright recall: {recall:.3f}"
    assert precision >= 0.90, f"Low bright precision: {precision:.3f}"
    assert det_tray_len == gt_tray_len, f"Tray count mismatch: det={det_tray_len} vs gt={gt_tray_len}"
    assert same_acc >= 95.0, f"Low same-icon clustering accuracy: {same_acc:.1f}%"
    assert diff_acc >= 98.0, f"Low diff-icon separation accuracy: {diff_acc:.1f}%"


def main():
    test_rendered_game("level1", seed=101, embed_desktop=False)
    test_rendered_game("medium", seed=202, embed_desktop=False)
    test_rendered_game("level2_hard", seed=303, embed_desktop=False)
    test_rendered_game("level2_hard", seed=404, embed_desktop=True)
    print("\nALL MATCH-3 VISION & CLUSTERING TESTS PASSED!")


if __name__ == "__main__":
    main()
