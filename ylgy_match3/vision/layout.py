"""
Automatic game canvas, 7-slot wooden tray, playfield zone, and 3-prop-button
layout detector for PC WeChat '羊了个羊' (classic layered 3-match mode).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class GameLayout:
    canvas_rect: Tuple[int, int, int, int]          # (x, y, w, h)
    tray_rect: Tuple[int, int, int, int]            # (x, y, w, h) of 7-slot wooden tray
    slot_rects: List[Tuple[int, int, int, int]]     # 7 exact (x, y, w, h) slot boxes
    playfield_rect: Tuple[int, int, int, int]       # (x, y, w, h) region containing cards
    card_w: int
    card_h: int
    prop_centers: Dict[str, Tuple[int, int]]        # 'move_out', 'undo', 'shuffle'
    prop_available: Dict[str, bool]
    confidence: float = 1.0


def _detect_tray_in_roi(roi_bgr: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """Locate the wide horizontal brown wooden 7-slot tray in the lower portion of the game."""
    H, W = roi_bgr.shape[:2]
    if H < 180 or W < 140:
        return None

    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    # Warm wooden brown tray (both frame & dark inner trough)
    wood = (
        (hsv[:, :, 0] >= 6) & (hsv[:, :, 0] <= 34)
        & (hsv[:, :, 1] >= 42) & (hsv[:, :, 1] <= 240)
        & (hsv[:, :, 2] >= 45) & (hsv[:, :, 2] <= 225)
    ).astype(np.uint8) * 255

    # Only search lower half (y in [55%..93%]) where the 7-slot tray always resides
    y_start = int(H * 0.55)
    y_end = int(H * 0.94)
    sub = wood[y_start:y_end, :]

    # Morphologically bridge horizontally across any white cards sitting inside the tray!
    # Pad image with zeros horizontally so closing never bleeds to image border.
    k_h = max(15, int(W * 0.14)) | 1
    k_v = max(5, int(H * 0.012)) | 1
    pad_x = k_h
    sub_pad = cv2.copyMakeBorder(sub, 0, 0, pad_x, pad_x, cv2.BORDER_CONSTANT, value=0)
    closed_pad = cv2.morphologyEx(sub_pad, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k_h, k_v)))
    closed = closed_pad[:, pad_x:pad_x + W]
    closed = cv2.morphologyEx(closed, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 5)))

    # Tight non-grass mask (wood + bright cream cards + dark border) for exact edge snapping
    grass = (
        (hsv[:, :, 0] >= 32) & (hsv[:, :, 0] <= 88)
        & (hsv[:, :, 1] >= 45) & (hsv[:, :, 2] >= 120)
    )
    solid_tray_px = (~grass)[y_start:y_end, :]

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best_score = -1.0
    best_box = None

    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        # Tighten to exact non-grass wooden tray bounds
        roi_solid = solid_tray_px[y:y + h, x:x + w]
        if roi_solid.size > 0:
            col_ok = np.where(roi_solid.mean(axis=0) >= 0.55)[0]
            row_ok = np.where(roi_solid.mean(axis=1) >= 0.55)[0]
            if col_ok.size >= 40 and row_ok.size >= 16:
                x0_t, x1_t = int(col_ok[0]), int(col_ok[-1]) + 1
                y0_t, y1_t = int(row_ok[0]), int(row_ok[-1]) + 1
                x, y, w, h = x + x0_t, y + y0_t, x1_t - x0_t, y1_t - y0_t

        if w < W * 0.45 or h < 22:
            continue
        aspect = w / float(h)
        if not (3.6 <= aspect <= 10.5):
            continue
        # Must be horizontally centered roughly inside canvas
        cx_rel = (x + 0.5 * w) / float(W)
        if not (0.25 <= cx_rel <= 0.75):
            continue
        fill = cv2.contourArea(cnt) / float(max(1, w * h))
        if fill < 0.65:
            continue

        # Bonus for bright green grass above the tray
        gy = max(0, y_start + y - max(10, h // 2))
        green_strip = hsv[max(0, gy - 8):gy + 2, x:x + w]
        green_ratio = float(
            (
                (green_strip[:, :, 0] >= 32) & (green_strip[:, :, 0] <= 88)
                & (green_strip[:, :, 1] >= 45) & (green_strip[:, :, 2] >= 120)
            ).mean()
        ) if green_strip.size > 0 else 0.0

        aspect_score = max(0.1, 1.0 - abs(aspect - 5.9) / 5.5)
        width_score = min(1.0, w / (W * 0.85))
        score = aspect_score * width_score * fill * (1.0 + 0.6 * green_ratio)
        if score > best_score:
            best_score = score
            best_box = (x, y_start + y, w, h)

    return best_box


def _detect_props_below_tray(
    roi_bgr: np.ndarray,
    tray_rect: Tuple[int, int, int, int],
) -> Tuple[Dict[str, Tuple[int, int]], Dict[str, bool]]:
    """Find the 3 power-up buttons (移出 / 撤回 / 洗牌) below the wooden tray."""
    H, W = roi_bgr.shape[:2]
    tx, ty, tw, th = tray_rect

    # Proportional defaults (very stable across classic '羊了个羊' UI)
    py_def = min(H - 12, int(round(ty + th + th * 0.92)))
    defaults = {
        "move_out": (int(round(tx + tw * 0.16)), py_def),
        "undo": (int(round(tx + tw * 0.50)), py_def),
        "shuffle": (int(round(tx + tw * 0.84)), py_def),
    }
    avail = {"move_out": True, "undo": True, "shuffle": True}

    y0 = min(H - 2, ty + th + 4)
    y1 = min(H, ty + th + int(th * 2.4))
    if y1 <= y0 + 16:
        return defaults, avail

    sub_hsv = cv2.cvtColor(roi_bgr[y0:y1, tx:tx + tw], cv2.COLOR_BGR2HSV)
    # Active prop buttons are bright blue/cyan/amber rounded rectangles
    btn_mask = (
        ((sub_hsv[:, :, 0] >= 85) & (sub_hsv[:, :, 0] <= 135) & (sub_hsv[:, :, 1] >= 75) & (sub_hsv[:, :, 2] >= 110))
        | ((sub_hsv[:, :, 0] >= 10) & (sub_hsv[:, :, 0] <= 32) & (sub_hsv[:, :, 1] >= 110) & (sub_hsv[:, :, 2] >= 140))
    ).astype(np.uint8) * 255
    btn_mask = cv2.morphologyEx(btn_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)))
    contours, _ = cv2.findContours(btn_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    found = []
    min_bw = tw * 0.12
    min_bh = max(16, th * 0.35)
    for cnt in contours:
        bx, by, bw, bh = cv2.boundingRect(cnt)
        if bw >= min_bw and bh >= min_bh and bw <= tw * 0.38:
            found.append((tx + bx + bw // 2, y0 + by + bh // 2, bw, bh))

    if len(found) == 3:
        found.sort(key=lambda t: t[0])
        defaults = {
            "move_out": (found[0][0], found[0][1]),
            "undo": (found[1][0], found[1][1]),
            "shuffle": (found[2][0], found[2][1]),
        }
    elif len(found) in (1, 2):
        # Snap Y coordinate from detected active button(s)
        mean_y = int(round(np.mean([f[1] for f in found])))
        for k in defaults:
            defaults[k] = (defaults[k][0], mean_y)

    # Check saturation around each prop center to estimate if dimmed/used
    hsv_full = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    for k, (px, py) in defaults.items():
        r = max(6, int(th * 0.22))
        patch = hsv_full[max(0, py - r):min(H, py + r), max(0, px - r):min(W, px + r)]
        if patch.size > 0:
            avail[k] = bool(float(patch[:, :, 1].mean()) >= 42.0)

    return defaults, avail


def detect_game_layout(
    img_bgr: np.ndarray,
    manual_box: Optional[Tuple[int, int, int, int]] = None,
) -> Optional[GameLayout]:
    """
    Detect the '羊了个羊' playfield, 7-slot wooden tray, exact card size, and 3 prop buttons.
    Works on standalone game windows, full desktop screenshots, or manual F6 boxes.
    """
    if img_bgr is None or img_bgr.size == 0:
        return None
    H, W = img_bgr.shape[:2]

    if manual_box is not None:
        cx, cy, cw, ch = manual_box
        cx = max(0, min(W - 2, int(cx)))
        cy = max(0, min(H - 2, int(cy)))
        cw = max(2, min(W - cx, int(cw)))
        ch = max(2, min(H - cy, int(ch)))
    else:
        # Check if full image is already a portrait game window, or search for grassy game canvas on desktop
        aspect = W / float(max(1, H))
        if 0.36 <= aspect <= 0.78:
            cx, cy, cw, ch = 0, 0, W, H
        else:
            # Find largest bright-green grassy portrait region on desktop
            hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
            grass = (
                (hsv[:, :, 0] >= 32) & (hsv[:, :, 0] <= 88)
                & (hsv[:, :, 1] >= 45) & (hsv[:, :, 2] >= 120)
            ).astype(np.uint8) * 255
            k = max(11, int(min(W, H) * 0.025)) | 1
            closed = cv2.morphologyEx(grass, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
            contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            best = None
            best_area = 0
            for cnt in contours:
                x, y, w, h = cv2.boundingRect(cnt)
                a = w / float(max(1, h))
                if w >= 220 and h >= 360 and 0.36 <= a <= 0.80 and w * h > best_area:
                    best_area = w * h
                    best = (x, y, w, h)
            if best is None:
                cx, cy, cw, ch = 0, 0, W, H
            else:
                cx, cy, cw, ch = best

    roi = img_bgr[cy:cy + ch, cx:cx + cw]
    tray_local = _detect_tray_in_roi(roi)
    if tray_local is None:
        # Proportional fallback inside canvas
        tw = int(cw * 0.88)
        tx = (cw - tw) // 2
        card_w = max(24, int(round(tw / 7.25)))
        card_h = int(round(card_w * 1.12))
        th = int(round(card_h * 1.24))
        ty = int(round(ch * 0.745))
        tray_local = (tx, ty, tw, th)
        conf = 0.60
    else:
        conf = 0.96

    tx, ty, tw, th = tray_local
    # Derive exact canonical card dimensions directly from the 7-slot tray width!
    # In classic '羊了个羊', 7 cards fit cleanly inside the wooden tray with tiny outer walls.
    inner_pad_x = max(2, int(round(tw * 0.015)))
    inner_w = tw - 2 * inner_pad_x
    slot_w = inner_w / 7.0
    card_w = max(22, int(round(slot_w * 0.94)))
    card_h = max(24, int(round(card_w * 1.12)))
    # Clamp card_h to tray height if tray is tighter
    if card_h > th * 1.04:
        card_h = max(22, int(round(th * 0.94)))

    slot_rects: List[Tuple[int, int, int, int]] = []
    for s in range(7):
        sx = cx + tx + inner_pad_x + int(round(s * slot_w + (slot_w - card_w) * 0.5))
        sy = cy + ty + int(round((th - card_h) * 0.5))
        slot_rects.append((sx, sy, card_w, card_h))

    props_local, prop_avail = _detect_props_below_tray(roi, tray_local)
    prop_centers = {k: (cx + px, cy + py) for k, (px, py) in props_local.items()}

    # Playfield sits above tray, below top title bar (~9% of canvas)
    pf_x = cx + max(0, int(round(cw * 0.02)))
    pf_y = cy + int(round(ch * 0.08))
    pf_w = max(40, cw - 2 * max(0, int(round(cw * 0.02))))
    pf_h = max(80, (cy + ty - 4) - pf_y)

    return GameLayout(
        canvas_rect=(cx, cy, cw, ch),
        tray_rect=(cx + tx, cy + ty, tw, th),
        slot_rects=slot_rects,
        playfield_rect=(pf_x, pf_y, pf_w, pf_h),
        card_w=card_w,
        card_h=card_h,
        prop_centers=prop_centers,
        prop_available=prop_avail,
        confidence=conf,
    )
