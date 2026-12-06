"""
Automatic game canvas, 7-slot tray (dark grey OR wooden brown), playfield zone,
and 3-prop-button layout detector for PC WeChat '羊了个羊' (classic & seasonal skins).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class GameLayout:
    canvas_rect: Tuple[int, int, int, int]          # (x, y, w, h)
    tray_rect: Tuple[int, int, int, int]            # (x, y, w, h) of 7-slot tray
    slot_rects: List[Tuple[int, int, int, int]]     # 7 exact (x, y, w, h) tray slot boxes
    playfield_rect: Tuple[int, int, int, int]       # (x, y, w, h) region containing playfield cards
    card_w: int                                     # estimated playfield card width (auto-refined from contours)
    card_h: int                                     # estimated playfield card height
    prop_centers: Dict[str, Tuple[int, int]]        # 'move_out', 'undo', 'shuffle'
    prop_available: Dict[str, bool]
    confidence: float = 1.0


def _grass_bg_mask(hsv: np.ndarray) -> np.ndarray:
    """
    Matches both classic bright yellow-green (#C3FE8B, H~45..65, S~110) AND
    PC WeChat teal-green (#48A889, H~75..92, S~156) '羊了个羊' backgrounds,
    while NEVER matching pale warm-cream card faces (H~36, S~45..55, V~255).
    """
    return (
        (hsv[:, :, 0] >= 38) & (hsv[:, :, 0] <= 98)
        & (hsv[:, :, 1] >= 75) & (hsv[:, :, 2] >= 105)
    )


def _find_game_canvas_in_image(img_bgr: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """
    Locate the green/teal portrait '羊了个羊' game canvas inside a window or full desktop.
    Returns None if no valid game background is present (prevents false matches on chat/editor windows!).
    """
    H, W = img_bgr.shape[:2]
    if H < 240 or W < 160:
        return None

    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    grass = _grass_bg_mask(hsv).astype(np.uint8) * 255

    # If the whole image is already mostly a portrait game window (>= 22% green/teal bg)
    aspect = W / float(H)
    full_green_ratio = float((grass > 0).mean())
    if 0.36 <= aspect <= 0.78 and full_green_ratio >= 0.22:
        # Trim off any white PC WeChat top title bar / window borders cleanly!
        row_g = (grass > 0).mean(axis=1)
        col_g = (grass > 0).mean(axis=0)
        gy = np.where(row_g >= 0.12)[0]
        gx = np.where(col_g >= 0.12)[0]
        if gy.size >= 180 and gx.size >= 140:
            return (int(gx[0]), int(gy[0]), int(gx[-1] - gx[0] + 1), int(gy[-1] - gy[0] + 1))

    # Search for largest grassy portrait region on a larger screen/desktop
    k = max(11, int(min(W, H) * 0.028)) | 1
    closed = cv2.morphologyEx(grass, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best = None
    best_score = 0.0
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w < 180 or h < 300:
            continue
        a = w / float(h)
        if not (0.36 <= a <= 0.80):
            continue
        roi_g = float((grass[y:y + h, x:x + w] > 0).mean())
        if roi_g < 0.22:
            continue
        score = (w * h) * roi_g * max(0.2, 1.0 - abs(a - 0.56))
        if score > best_score:
            best_score = score
            best = (x, y, w, h)
    return best


def _detect_tray_in_roi(roi_bgr: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """
    Locate the wide horizontal 7-slot tray in the lower portion of the game canvas.
    Supports BOTH:
      - Dark warm-grey tray (real PC WeChat '羊了个羊': HSV H~10..30, S~10..45, V~55..115)
      - Warm brown wooden tray (classic/simulated theme: HSV H~6..34, S~40..240, V~45..225)
    """
    H, W = roi_bgr.shape[:2]
    if H < 200 or W < 150:
        return None

    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    grass = _grass_bg_mask(hsv)

    # Candidate tray interior/frame pixels: dark charcoal/warm-grey OR brown wood (strictly NOT grass & NOT blue prop!)
    blue_prop = (hsv[:, :, 0] >= 88) & (hsv[:, :, 0] <= 135) & (hsv[:, :, 1] >= 85) & (hsv[:, :, 2] >= 110)
    dark_grey = (hsv[:, :, 1] <= 75) & (hsv[:, :, 2] >= 32) & (hsv[:, :, 2] <= 145)
    brown_wood = (
        (hsv[:, :, 0] >= 6) & (hsv[:, :, 0] <= 34)
        & (hsv[:, :, 1] >= 35) & (hsv[:, :, 1] <= 240)
        & (hsv[:, :, 2] >= 40) & (hsv[:, :, 2] <= 225)
    )
    tray_px = ((dark_grey | brown_wood) & (~grass) & (~blue_prop)).astype(np.uint8) * 255

    y_start = int(H * 0.62)
    y_end = int(H * 0.92)
    sub = tray_px[y_start:y_end, :]

    # Pad horizontally with 0 before closing so closing bridges across cards in tray WITHOUT touching image edges
    k_h = max(15, int(W * 0.16)) | 1
    k_v = max(5, int(H * 0.012)) | 1
    sub_pad = cv2.copyMakeBorder(sub, 0, 0, k_h, k_h, cv2.BORDER_CONSTANT, value=0)
    closed_pad = cv2.morphologyEx(sub_pad, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k_h, k_v)))
    closed = closed_pad[:, k_h:k_h + W]
    closed = cv2.morphologyEx(closed, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 5)))

    solid_non_grass = ((~grass) & (~blue_prop))[y_start:y_end, :]
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best_score = -1.0
    best_box = None

    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        # Tighten to exact non-grass tray perimeter
        roi_s = solid_non_grass[y:y + h, x:x + w]
        if roi_s.size > 0:
            col_ok = np.where(roi_s.mean(axis=0) >= 0.55)[0]
            row_ok = np.where(roi_s.mean(axis=1) >= 0.55)[0]
            if col_ok.size >= int(W * 0.50) and row_ok.size >= 18:
                x0_t, x1_t = int(col_ok[0]), int(col_ok[-1]) + 1
                y0_t, y1_t = int(row_ok[0]), int(row_ok[-1]) + 1
                x, y, w, h = x + x0_t, y + y0_t, x1_t - x0_t, y1_t - y0_t

        if w < W * 0.55 or h < 22 or h > H * 0.18:
            continue
        aspect = w / float(h)
        if not (3.4 <= aspect <= 9.5):
            continue
        cx_rel = (x + 0.5 * w) / float(W)
        if not (0.30 <= cx_rel <= 0.70):
            continue
        fill = float(solid_non_grass[y:y + h, x:x + w].mean())
        if fill < 0.72:
            continue

        # Check green/teal background right above the tray
        gy = max(0, y_start + y - max(8, h // 3))
        g_strip = grass[max(0, gy - 8):gy + 2, x:x + w]
        green_ratio = float(g_strip.mean()) if g_strip.size > 0 else 0.0

        aspect_score = max(0.1, 1.0 - abs(aspect - 5.2) / 5.0)
        width_score = min(1.0, w / (W * 0.88))
        score = aspect_score * width_score * fill * (1.0 + 0.65 * green_ratio)
        if score > best_score:
            best_score = score
            best_box = (x, y_start + y, w, h)

    return best_box


def _detect_props_below_tray(
    roi_bgr: np.ndarray,
    tray_rect: Tuple[int, int, int, int],
) -> Tuple[Dict[str, Tuple[int, int]], Dict[str, bool], int]:
    """
    Find the 3 power-up buttons (移出 / 撤回 / 洗牌) below the tray.
    Returns (prop_centers, prop_available, num_buttons_detected).
    """
    H, W = roi_bgr.shape[:2]
    tx, ty, tw, th = tray_rect

    py_def = min(H - 12, int(round(ty + th + th * 0.80)))
    defaults = {
        "move_out": (int(round(tx + tw * 0.17)), py_def),
        "undo": (int(round(tx + tw * 0.50)), py_def),
        "shuffle": (int(round(tx + tw * 0.83)), py_def),
    }
    avail = {"move_out": True, "undo": True, "shuffle": True}

    y0 = min(H - 2, ty + th + 4)
    y1 = min(H, ty + th + int(th * 2.3))
    if y1 <= y0 + 16:
        return defaults, avail, 0

    sub_hsv = cv2.cvtColor(roi_bgr[y0:y1, tx:tx + tw], cv2.COLOR_BGR2HSV)
    btn_mask = (
        ((sub_hsv[:, :, 0] >= 88) & (sub_hsv[:, :, 0] <= 135) & (sub_hsv[:, :, 1] >= 80) & (sub_hsv[:, :, 2] >= 110))
        | ((sub_hsv[:, :, 0] >= 10) & (sub_hsv[:, :, 0] <= 32) & (sub_hsv[:, :, 1] >= 110) & (sub_hsv[:, :, 2] >= 140))
    ).astype(np.uint8) * 255
    btn_mask = cv2.morphologyEx(btn_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)))
    contours, _ = cv2.findContours(btn_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    found = []
    min_bw = tw * 0.12
    min_bh = max(16, th * 0.32)
    for cnt in contours:
        bx, by, bw, bh = cv2.boundingRect(cnt)
        if bw >= min_bw and bh >= min_bh and bw <= tw * 0.36:
            found.append((tx + bx + bw // 2, y0 + by + bh // 2, bw, bh))

    if len(found) == 3:
        found.sort(key=lambda t: t[0])
        defaults = {
            "move_out": (found[0][0], found[0][1]),
            "undo": (found[1][0], found[1][1]),
            "shuffle": (found[2][0], found[2][1]),
        }
    elif len(found) in (1, 2):
        mean_y = int(round(np.mean([f[1] for f in found])))
        for k in defaults:
            defaults[k] = (defaults[k][0], mean_y)

    hsv_full = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    for k, (px, py) in defaults.items():
        r = max(6, int(th * 0.22))
        patch = hsv_full[max(0, py - r):min(H, py + r), max(0, px - r):min(W, px + r)]
        if patch.size > 0:
            avail[k] = bool(float(patch[:, :, 1].mean()) >= 42.0)

    return defaults, avail, len(found)


def detect_game_layout(
    img_bgr: np.ndarray,
    manual_box: Optional[Tuple[int, int, int, int]] = None,
) -> Optional[GameLayout]:
    """
    Detect the '羊了个羊' playfield, 7-slot tray, and 3 prop buttons.
    Returns None if `img_bgr` does NOT contain a valid '羊了个羊' screen (when `manual_box` is None),
    preventing false positives on non-game WeChat chat/browser windows!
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
        found_canvas = _find_game_canvas_in_image(img_bgr)
        if found_canvas is None:
            return None
        cx, cy, cw, ch = found_canvas

    roi = img_bgr[cy:cy + ch, cx:cx + cw]
    tray_local = _detect_tray_in_roi(roi)

    if tray_local is None:
        if manual_box is None:
            # Strict rejection when auto-scanning so we never lock onto a random green window!
            return None
        tw = int(cw * 0.90)
        tx = (cw - tw) // 2
        th = max(36, int(round(tw / 5.1)))
        ty = int(round(ch * 0.75))
        tray_local = (tx, ty, tw, th)
        conf = 0.65
    else:
        conf = 0.96

    tx, ty, tw, th = tray_local
    props_local, prop_avail, n_props = _detect_props_below_tray(roi, tray_local)
    if n_props == 3:
        conf = min(1.0, conf + 0.04)

    # Compute 7 exact tray slot boxes inside the tray's inner trough
    inner_pad_x = max(3, int(round(tw * 0.025)))
    inner_pad_y = max(3, int(round(th * 0.08)))
    inner_w = tw - 2 * inner_pad_x
    inner_h = max(20, th - 2 * inner_pad_y)
    slot_w = inner_w / 7.0
    tray_card_w = max(20, int(round(slot_w * 0.92)))
    tray_card_h = max(22, min(inner_h, int(round(tray_card_w * 1.12))))

    slot_rects: List[Tuple[int, int, int, int]] = []
    for s in range(7):
        sx = cx + tx + inner_pad_x + int(round(s * slot_w + (slot_w - tray_card_w) * 0.5))
        sy = cy + ty + inner_pad_y + int(round((inner_h - tray_card_h) * 0.5))
        slot_rects.append((sx, sy, tray_card_w, tray_card_h))

    prop_centers = {k: (cx + px, cy + py) for k, (px, py) in props_local.items()}

    # Playfield sits below top date/settings HUD (~11% of canvas) and right above tray
    pf_pad_x = max(2, int(round(cw * 0.02)))
    pf_x = cx + pf_pad_x
    pf_y = cy + int(round(ch * 0.11))
    pf_w = max(40, cw - 2 * pf_pad_x)
    pf_h = max(80, (cy + ty - 4) - pf_y)

    # Initial playfield card size prior (will be auto-refined to exact pixel size from bright card contours!)
    est_card_w = max(22, int(round(cw * 0.090)))
    est_card_h = max(24, int(round(est_card_w * 1.14)))

    return GameLayout(
        canvas_rect=(cx, cy, cw, ch),
        tray_rect=(cx + tx, cy + ty, tw, th),
        slot_rects=slot_rects,
        playfield_rect=(pf_x, pf_y, pf_w, pf_h),
        card_w=est_card_w,
        card_h=est_card_h,
        prop_centers=prop_centers,
        prop_available=prop_avail,
        confidence=conf,
    )
