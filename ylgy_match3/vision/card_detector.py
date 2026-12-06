"""
Scale-Free Adaptive Bright & Darkened Card Detector + Blocker Graph Builder
for PC WeChat '羊了个羊'.

Bright clickable cards are localized directly from their crisp cream-face external
contours (auto-measuring exact playfield card dimensions `(face_w, face_h)` on every
frame with zero scale assumptions — works identically when playfield cards are smaller
than the 7-slot tray!). Darkened (1-layer-down blocked) cards are then matched at
that exact measured card scale, and tray slots snap tightly to each card's cream face
for 100% consistent IconBank clustering between playfield and tray.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from ..solver import CardNode, CardZone
from .icon_bank import IconBank
from .layout import GameLayout, _grass_bg_mask


@dataclass
class DetectedBoardState:
    layout: GameLayout
    cards: List[CardNode]           # all detected playfield cards (bright + peeking darkened)
    tray_types: List[int]           # ordered icon type_ids currently in tray (0..7)
    tray_slot_occupied: List[bool]  # length 7 bool flags
    bright_count: int
    dark_count: int


def _box_sum(ii: np.ndarray, x0: np.ndarray, y0: np.ndarray, x1: np.ndarray, y1: np.ndarray) -> np.ndarray:
    return ii[y1, x1] - ii[y0, x1] - ii[y1, x0] + ii[y0, x0]


def _estimate_playfield_bg(pf_bgr: np.ndarray) -> np.ndarray:
    """Estimate background color robustly from the left/right/top margins of the playfield."""
    H, W = pf_bgr.shape[:2]
    m_y = max(8, min(36, H // 8))
    m_x = max(8, min(24, W // 12))
    samples = np.concatenate(
        [
            pf_bgr[:m_y, :m_x].reshape(-1, 3),
            pf_bgr[:m_y, -m_x:].reshape(-1, 3),
            pf_bgr[-m_y:, :m_x].reshape(-1, 3),
            pf_bgr[-m_y:, -m_x:].reshape(-1, 3),
        ],
        axis=0,
    )
    return np.median(samples, axis=0).astype(np.float32)


def _detect_bright_card_faces(
    pf_bgr: np.ndarray,
    est_w: int,
    est_h: int,
) -> Tuple[List[Tuple[int, int, int, int, float]], int, int]:
    """
    Scale-free bright clickable card face detector.
    Returns `(faces, med_face_w, med_face_h)` where each face is `(x, y, w, h, conf)`
    in `pf_bgr` coordinates.
    """
    H, W = pf_bgr.shape[:2]
    if H < 24 or W < 24:
        return [], est_w, est_h

    hsv = cv2.cvtColor(pf_bgr, cv2.COLOR_BGR2HSV)
    bg_bgr = _estimate_playfield_bg(pf_bgr)
    dist_bg = np.linalg.norm(pf_bgr.astype(np.float32) - bg_bgr[None, None, :], axis=2)

    # Bright cream card face mask:
    # Real PC WeChat card face is HSV ~ (36, 50, 255); classic white card is S ~ 5..45, V ~ 220..255.
    # dist_bg >= 32 cleanly rejects ANY playfield background color (teal or light green) without touching pale cream!
    cream = (
        (hsv[:, :, 2] >= 200)
        & (hsv[:, :, 1] <= 86)
        & (dist_bg >= 32.0)
    ).astype(np.uint8) * 255

    contours, _ = cv2.findContours(cream, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    min_dim = max(18, int(round(W * 0.055)))
    max_dim = max(48, int(round(W * 0.22)))

    single_cands = []
    merged_cands = []

    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w < min_dim or h < min_dim:
            continue
        aspect = w / float(h)
        if w <= max_dim and h <= max_dim and 0.68 <= aspect <= 1.32:
            # Verify substantial bright cream coverage around perimeter (filters out tiny bright artifacts)
            sub_c = cream[y:y + h, x:x + w]
            border_cov = float(
                (
                    (sub_c[:3, :] > 0).mean()
                    + (sub_c[-3:, :] > 0).mean()
                    + (sub_c[:, :3] > 0).mean()
                    + (sub_c[:, -3:] > 0).mean()
                )
                * 0.25
            )
            if border_cov >= 0.28:
                single_cands.append((x, y, w, h, min(1.0, 0.55 + 0.45 * border_cov)))
        elif w <= max_dim * 4 and h <= max_dim * 4:
            # Possible 2+ touching bright cards without a dark gap between them
            merged_cands.append((x, y, w, h))

    if not single_cands:
        return [], est_w, est_h

    # Auto-measure exact canonical card face size (med_w, med_h) from clean single cards!
    ws = np.array([c[2] for c in single_cands], dtype=np.float32)
    hs = np.array([c[3] for c in single_cands], dtype=np.float32)
    med_w = int(round(float(np.median(ws))))
    med_h = int(round(float(np.median(hs))))

    # Keep only cards consistent with the canonical playfield card size (rejects stray UI badges!)
    faces: List[Tuple[int, int, int, int, float]] = []
    for x, y, w, h, conf in single_cands:
        if 0.72 * med_w <= w <= 1.28 * med_w and 0.72 * med_h <= h <= 1.28 * med_h:
            # Normalize slightly clipped faces (e.g. 31px vs 34px) to canonical (med_w, med_h) centered
            cx = x + 0.5 * w
            cy = y + 0.5 * h
            nx = max(0, min(W - med_w, int(round(cx - 0.5 * med_w))))
            ny = max(0, min(H - med_h, int(round(cy - 0.5 * med_h))))
            faces.append((nx, ny, med_w, med_h, conf))

    # Subdivide any merged touching contours (in case a theme has very faint card borders)
    for mx, my, mw, mh in merged_cands:
        nx_cnt = max(1, int(round(mw / float(max(1, med_w)))))
        ny_cnt = max(1, int(round(mh / float(max(1, med_h)))))
        if nx_cnt * ny_cnt <= 1 or nx_cnt > 8 or ny_cnt > 8:
            continue
        if not (0.75 <= (mw / (nx_cnt * med_w)) <= 1.25 and 0.75 <= (mh / (ny_cnt * med_h)) <= 1.25):
            continue
        step_x = mw / float(nx_cnt)
        step_y = mh / float(ny_cnt)
        for ry in range(ny_cnt):
            for rx in range(nx_cnt):
                cx = mx + (rx + 0.5) * step_x
                cy = my + (ry + 0.5) * step_y
                sx = max(0, min(W - med_w, int(round(cx - 0.5 * med_w))))
                sy = max(0, min(H - med_h, int(round(cy - 0.5 * med_h))))
                if float((cream[sy:sy + med_h, sx:sx + med_w] > 0).mean()) >= 0.22:
                    faces.append((sx, sy, med_w, med_h, 0.85))

    # Light NMS to eliminate any overlapping duplicate detections
    faces.sort(key=lambda t: t[4], reverse=True)
    kept: List[Tuple[int, int, int, int, float]] = []
    for fx, fy, fw, fh, conf in faces:
        clash = False
        for kx, ky, kw, kh, _ in kept:
            if abs(fx - kx) < 0.72 * med_w and abs(fy - ky) < 0.72 * med_h:
                clash = True
                break
        if not clash:
            kept.append((fx, fy, fw, fh, conf))

    return kept, med_w, med_h


def _detect_dark_cards_at_scale(
    pf_bgr: np.ndarray,
    face_w: int,
    face_h: int,
    bright_mask: np.ndarray,
) -> Tuple[List[Tuple[int, int, float]], np.ndarray]:
    """
    Detect partially visible darkened (blocked) cards at exact scale (face_w, face_h)
    outside `bright_mask`, and return `(detections, dark_px_map)`.
    """
    H, W = pf_bgr.shape[:2]
    hsv = cv2.cvtColor(pf_bgr, cv2.COLOR_BGR2HSV)
    bg_bgr = _estimate_playfield_bg(pf_bgr)
    dist_bg = np.linalg.norm(pf_bgr.astype(np.float32) - bg_bgr[None, None, :], axis=2)
    grass = _grass_bg_mask(hsv)

    # Darkened card cream face: real game is H~35..38, S~45..90, V~105..165; classic dim white is S<=75, V~80..178
    dark_px = (
        (hsv[:, :, 1] <= 98)
        & (hsv[:, :, 2] >= 78) & (hsv[:, :, 2] <= 185)
        & (dist_bg >= 26.0)
        & (~grass)
        & (bright_mask == 0)
    )

    if H < face_h + 2 or W < face_w + 2:
        return [], dark_px

    face_f = dark_px.astype(np.float32)
    gray = cv2.cvtColor(pf_bgr, cv2.COLOR_BGR2GRAY)
    edges = ((cv2.Canny(gray, 40, 120) > 0) & (bright_mask == 0)).astype(np.float32)

    ii_face = cv2.integral(face_f)
    ii_edge = cv2.integral(edges)

    pad_o = max(1, int(round(face_w * 0.05)))
    in_x0 = max(pad_o + 2, int(round(face_w * 0.20)))
    in_x1 = min(face_w - pad_o - 2, int(round(face_w * 0.80)))
    in_y0 = max(pad_o + 2, int(round(face_h * 0.20)))
    in_y1 = min(face_h - pad_o - 2, int(round(face_h * 0.80)))
    out_area = float((face_w - 2 * pad_o) * (face_h - 2 * pad_o))
    in_area = float(max(1, (in_x1 - in_x0) * (in_y1 - in_y0)))
    ring_area = max(1.0, out_area - in_area)
    perim_len = float(2 * (face_w + face_h))

    stride = 2
    ys = np.arange(0, H - face_h, stride)
    xs = np.arange(0, W - face_w, stride)
    if ys.size == 0 or xs.size == 0:
        return [], dark_px
    gx, gy = np.meshgrid(xs, ys)

    s_out = _box_sum(ii_face, gx + pad_o, gy + pad_o, gx + face_w - pad_o, gy + face_h - pad_o)
    s_in = _box_sum(ii_face, gx + in_x0, gy + in_y0, gx + in_x1, gy + in_y1)
    ring_ratio = (s_out - s_in) / ring_area

    po = _box_sum(ii_edge, gx, gy, gx + face_w, gy + face_h)
    pi = _box_sum(ii_edge, gx + 3, gy + 3, gx + face_w - 3, gy + face_h - 3)
    border_edge = np.clip((po - pi) / (perim_len * 1.4), 0.0, 1.0)

    score_map = 0.78 * ring_ratio + 0.22 * border_edge
    valid = (ring_ratio >= 0.26) & (score_map >= 0.28)
    vy, vx = np.where(valid)
    if vy.size == 0:
        return [], dark_px

    cand_scores = score_map[vy, vx]
    order = np.argsort(cand_scores)[::-1]
    nms_dx = face_w * 0.70
    nms_dy = face_h * 0.70

    kept: List[Tuple[int, int, float]] = []
    for k in order:
        px = int(xs[vx[k]])
        py = int(ys[vy[k]])
        sc = float(cand_scores[k])
        if any(abs(px - kx) < nms_dx and abs(py - ky) < nms_dy for kx, ky, _ in kept):
            continue
        kept.append((px, py, sc))
        if len(kept) >= 75:
            break
    return kept, dark_px


def _extract_tray_card_face(
    img_bgr: np.ndarray,
    slot_rect: Tuple[int, int, int, int],
) -> Optional[np.ndarray]:
    """
    Detect whether a 7-slot tray slot holds a card, and return its exact snapped
    bright cream face crop (matching the playfield bright card face crop cleanly!).
    """
    H, W = img_bgr.shape[:2]
    sx, sy, sw, sh = slot_rect
    cx0, cy0 = max(0, sx), max(0, sy)
    cx1, cy1 = min(W, sx + sw), min(H, sy + sh)
    if cx1 <= cx0 + 10 or cy1 <= cy0 + 10:
        return None

    nom = img_bgr[cy0:cy1, cx0:cx1]
    hsv = cv2.cvtColor(nom, cv2.COLOR_BGR2HSV)
    # Bright cream card face inside dark-grey OR brown tray
    cream = (hsv[:, :, 2] >= 195) & (hsv[:, :, 1] <= 86)
    cream_mean = float(cream.mean())
    if cream_mean < 0.24:
        return None
    # Reject uniform bright white 3-match explosion flash (a real card has an icon with color/contrast inside!)
    if cream_mean > 0.94 and float(nom.std()) < 16.0:
        return None

    # Search slightly padded window around slot to snap tightly to the exact cream card face
    pad_x = max(3, int(round(sw * 0.12)))
    pad_y = max(3, int(round(sh * 0.14)))
    rx0, ry0 = max(0, sx - pad_x), max(0, sy - pad_y)
    rx1, ry1 = min(W, sx + sw + pad_x), min(H, sy + sh + pad_y)
    search = img_bgr[ry0:ry1, rx0:rx1]
    shsv = cv2.cvtColor(search, cv2.COLOR_BGR2HSV)
    scream = ((shsv[:, :, 2] >= 200) & (shsv[:, :, 1] <= 86)).astype(np.uint8) * 255

    # Constrain horizontally to this slot so adjacent cards in the tray never merge
    keep_l = max(0, int(round(sx - rx0 - sw * 0.06)))
    keep_r = min(rx1 - rx0, int(round(sx + sw - rx0 + sw * 0.06)))
    mask = np.zeros_like(scream)
    mask[:, keep_l:keep_r] = scream[:, keep_l:keep_r]

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    best_area = 0
    for cnt in contours:
        bx, by, bw, bh = cv2.boundingRect(cnt)
        if bw >= sw * 0.55 and bh >= sh * 0.50 and bw * bh > best_area:
            best_area = bw * bh
            best = (rx0 + bx, ry0 + by, bw, bh)

    if best is not None:
        bx, by, bw, bh = best
        return img_bgr[by:by + bh, bx:bx + bw]

    # Fallback: top 86% of nominal slot
    face_h = max(12, int(round((cy1 - cy0) * 0.86)))
    return nom[:face_h, :]


def _estimate_blind_stripe_score(
    pf_bgr: np.ndarray,
    bright_mask: np.ndarray,
    lx: int,
    ly: int,
    fw: int,
    fh: int,
) -> float:
    """
    Detect stacked blind-card horizontal/vertical stripes adjacent to a bright card
    (e.g., the tall stacked card edges right above/beside blind stacks in PC WeChat '羊了个羊').
    Returns an estimated stack height score (0.0 = no stripes, ~1.0..15.0 = tall blind stack).
    """
    H, W = pf_bgr.shape[:2]
    gray = cv2.cvtColor(pf_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    best_stripes = 0.0

    # Check strip directly above the card (classic vertical blind stack!)
    sy0 = max(0, ly - int(round(fh * 1.65)))
    sy1 = max(0, ly - 2)
    sx0 = max(0, lx + max(2, fw // 6))
    sx1 = min(W, lx + fw - max(2, fw // 6))
    if sy1 - sy0 >= 10 and sx1 - sx0 >= 8:
        sub_bm = bright_mask[sy0:sy1, sx0:sx1]
        if float((sub_bm > 0).mean()) < 0.15:
            strip = gray[sy0:sy1, sx0:sx1]
            # Stacked card edges are horizontally uniform (low row-wise std) with sharp vertical oscillation!
            row_stds = strip.std(axis=1)
            row_means = strip.mean(axis=1)
            uniform_rows = row_stds < 18.0
            if float(uniform_rows.mean()) >= 0.55:
                dy = np.diff(row_means)
                # Count strong alternating edge transitions (dark outline <-> grey card rim)
                strong = np.abs(dy) >= 14.0
                # Also require rows are greyish (not teal background, which has near-zero dy)
                transitions = int(strong.sum())
                if transitions >= 5:
                    best_stripes = max(best_stripes, transitions * 0.55)

    # Also check left/right strips for horizontal blind stacks (some daily layouts stack sideways!)
    for side in (-1, 1):
        if side == -1:
            hx0, hx1 = max(0, lx - int(round(fw * 1.5))), max(0, lx - 2)
        else:
            hx0, hx1 = min(W, lx + fw + 2), min(W, lx + fw + int(round(fw * 1.5)))
        hy0, hy1 = max(0, ly + max(2, fh // 6)), min(H, ly + fh - max(2, fh // 6))
        if hx1 - hx0 >= 10 and hy1 - hy0 >= 8:
            if float((bright_mask[hy0:hy1, hx0:hx1] > 0).mean()) < 0.15:
                strip = gray[hy0:hy1, hx0:hx1]
                col_stds = strip.std(axis=0)
                col_means = strip.mean(axis=0)
                if float((col_stds < 18.0).mean()) >= 0.55:
                    dx = np.diff(col_means)
                    transitions = int((np.abs(dx) >= 14.0).sum())
                    if transitions >= 5:
                        best_stripes = max(best_stripes, transitions * 0.55)

    return float(best_stripes)


def _assign_dynamic_clear_vs_resource_zones(
    cards: List[CardNode],
    pf_bgr: np.ndarray,
    bright_mask: np.ndarray,
    dark_px_map: Optional[np.ndarray],
    layout: GameLayout,
    pf_origin: Tuple[int, int],
    face_w: int,
    face_h: int,
) -> None:
    """
    Dynamically classify every clickable bright card on the current frame into:
      - `CardZone.MAIN` (待消区): Active deep stacked tower(s) — dig down first!
      - `CardZone.SHALLOW_RES` / `BUFFER` / `BLIND_LEFT` / `BLIND_RIGHT` (资源区):
        Shallow/surface cards & blind-stack reserves — preserved as a virtual extra tray
        bank and NOT consumed unless necessary!

    Dynamic Role Switching ("资源区也是可以动态变换的"):
      - While deep central towers remain, shallow fringe/bottom cards & blind stacks are 资源区.
      - Once deep central towers are dug flat (low dark density & few cards left), tall
        blind stacks or the tallest remaining sub-pile AUTOMATICALLY promote to 待消区,
        and previously main flat cards demote to 资源区!
      - In late endgame when everything is flat (no deep piles anywhere), all cards become 待消区.
    """
    bright_cards = [c for c in cards if c.clickable and c.rect is not None]
    if len(bright_cards) <= 3:
        for c in bright_cards:
            c.zone = CardZone.MAIN
        return

    pf_x0, pf_y0 = pf_origin
    can_x, _can_y, can_w, _can_h = layout.canvas_rect
    _tx, ty, _tw, _th = layout.tray_rect
    can_mid_x = can_x + 0.5 * can_w

    # Count direct darkened cards unlocked by each bright card
    direct_unlocks = {c.card_id: 0 for c in bright_cards}
    for c in cards:
        if not c.clickable:
            for bid in c.blockers:
                if bid in direct_unlocks:
                    direct_unlocks[bid] += 1

    # Measure per-card depth signals: local dark pixel mass + blind-stack stripe height
    dark_density = {}
    stripe_scores = {}
    is_buffer_shelf = {}

    for c in bright_cards:
        ax, ay, w, h = c.rect
        lx, ly = ax - pf_x0, ay - pf_y0
        cx, cy = ax + 0.5 * w, ay + 0.5 * h

        # Shifted-out 3-card buffer shelf sits tightly right above tray center (< 1.45 card heights above tray)
        is_buf = (cy >= ty - 1.45 * face_h) and (abs(cx - can_mid_x) < 0.30 * can_w)
        is_buffer_shelf[c.card_id] = is_buf

        if dark_px_map is not None and pf_bgr.size > 0:
            pad_x = max(3, int(face_w * 0.22))
            pad_y = max(3, int(face_h * 0.22))
            sy0, sy1 = max(0, ly - pad_y), min(pf_bgr.shape[0], ly + h + pad_y)
            sx0, sx1 = max(0, lx - pad_x), min(pf_bgr.shape[1], lx + w + pad_x)
            dd = float(dark_px_map[sy0:sy1, sx0:sx1].mean()) if (sy1 > sy0 and sx1 > sx0) else 0.0
        else:
            dd = 0.0
        dark_density[c.card_id] = dd

        st_sc = _estimate_blind_stripe_score(pf_bgr, bright_mask, lx, ly, face_w, face_h)
        stripe_scores[c.card_id] = st_sc

    # Identify blind stacks: cards with strong stacked stripes OR classic outer lower blind positions
    blind_ids = set()
    for c in bright_cards:
        ax, ay, w, h = c.rect
        cx, cy = ax + 0.5 * w, ay + 0.5 * h
        if stripe_scores[c.card_id] >= 3.0:
            blind_ids.add(c.card_id)
        elif (
            cy >= ty - 3.6 * face_h
            and abs(cx - can_mid_x) >= max(2.55 * face_w, 0.24 * can_w)
            and direct_unlocks[c.card_id] == 0
        ):
            blind_ids.add(c.card_id)

    # Compute local "mountain urgency" for non-blind, non-buffer cards
    main_cands = [c for c in bright_cards if c.card_id not in blind_ids and not is_buffer_shelf[c.card_id]]

    # Local cluster dark density (cards surrounded by lots of darkened layers = deep villa core!)
    urgency = {}
    for c in main_cands:
        ax, ay, w, h = c.rect
        cx, cy = ax + 0.5 * w, ay + 0.5 * h
        # Count nearby darkened cards within 1.8 card widths (mountain elevation signal)
        near_dark = 0
        for d in cards:
            if d.clickable or d.rect is None:
                continue
            dx = (d.rect[0] + 0.5 * d.rect[2]) - cx
            dy = (d.rect[1] + 0.5 * d.rect[3]) - cy
            if abs(dx) <= 1.65 * face_w and abs(dy) <= 1.65 * face_h:
                near_dark += 1

        u = (
            1.6 * direct_unlocks[c.card_id]
            + 5.5 * dark_density[c.card_id]
            + 0.35 * min(near_dark, 8)
        )
        urgency[c.card_id] = u

    max_main_u = max(urgency.values()) if urgency else 0.0
    max_blind_stripe = max((stripe_scores[cid] for cid in blind_ids), default=0.0)

    # Dynamic Role Switch #1: If main pile is dug flat (or <= 8 cards left) while a blind stack is still tall,
    # promote the tall blind stack(s) into 待消区 (ZONE_MAIN) and demote flat main cards into 资源区!
    promote_blinds = (
        len(blind_ids) > 0
        and max_blind_stripe >= 4.0
        and (len(main_cands) <= 8 or max_main_u < 1.00)
    )

    if promote_blinds:
        for c in bright_cards:
            if c.card_id in blind_ids and stripe_scores[c.card_id] >= 3.5:
                c.zone = CardZone.MAIN
                c.depth_bonus = min(3.4, 1.4 + 0.18 * stripe_scores[c.card_id])
            elif is_buffer_shelf[c.card_id]:
                c.zone = CardZone.BUFFER
                c.depth_bonus = 0.0
            elif c.card_id in blind_ids:
                cx = c.rect[0] + 0.5 * c.rect[2]
                c.zone = CardZone.BLIND_LEFT if cx < can_mid_x else CardZone.BLIND_RIGHT
                c.depth_bonus = 0.0
            else:
                c.zone = CardZone.SHALLOW_RES
                c.depth_bonus = 0.0
        return

    # Dynamic Role Switch #2: Normal mid-game with deep main tower(s) active!
    # Cards with strong underlying dark mass/unlocks -> 待消区 (ZONE_MAIN)
    # Surface/shallow fringe cards (0 unlocks + very low local dark mass) -> 动态浅层资源区 (SHALLOW_RES)
    deep_ids = set()
    if max_main_u >= 0.80:
        u_vals = sorted(urgency.values())
        q30 = u_vals[int(len(u_vals) * 0.30)] if u_vals else 0.0
        shallow_cut = max(0.65, min(1.45, q30))

        for c in main_cands:
            u = urgency[c.card_id]
            du = direct_unlocks[c.card_id]
            dd = dark_density[c.card_id]
            # Truly flat/shallow card with 0 direct unlocks and minimal local dark pixels -> 资源区!
            if du == 0 and dd < 0.11:
                continue
            if du >= 1 or dd >= 0.15 or (u >= shallow_cut and dd >= 0.11):
                deep_ids.add(c.card_id)

    # Safety valve: if deep_ids is empty (late endgame where all piles are shallow), promote all main cards!
    if not deep_ids:
        for c in main_cands:
            deep_ids.add(c.card_id)

    for c in bright_cards:
        ax, ay, w, h = c.rect
        cx = ax + 0.5 * w
        if is_buffer_shelf[c.card_id]:
            c.zone = CardZone.BUFFER
            c.depth_bonus = 0.0
        elif c.card_id in blind_ids:
            c.zone = CardZone.BLIND_LEFT if cx < can_mid_x else CardZone.BLIND_RIGHT
            c.depth_bonus = 0.0
        elif c.card_id in deep_ids:
            c.zone = CardZone.MAIN
            c.depth_bonus = min(3.6, 0.55 + 0.50 * urgency.get(c.card_id, 0.0))
        else:
            c.zone = CardZone.SHALLOW_RES
            c.depth_bonus = 0.0


def detect_board_state(
    img_bgr: np.ndarray,
    layout: GameLayout,
    icon_bank: IconBank,
    detect_dark_peek: bool = True,
) -> DetectedBoardState:
    """
    Full single-frame visual perception for '羊了个羊':
      1. Detects all clickable (bright) playfield cards via scale-free cream contours,
         auto-measuring exact playfield card dimensions `(face_w, face_h)`.
      2. Reads occupied cards in the 7-slot tray with exact cream-face snapping.
      3. Detects partially visible 1-layer-down darkened cards at exact scale, builds
         blocker edges, and runs Dynamic Clear-Zone vs Resource-Zone classification.
    """
    H, W = img_bgr.shape[:2]

    # 1. Playfield bright clickable cards FIRST
    px, py, pw, ph = layout.playfield_rect
    pf_x0, pf_y0 = max(0, px), max(0, py)
    pf_x1, pf_y1 = min(W, px + pw), min(H, py + ph)
    pf_bgr = img_bgr[pf_y0:pf_y1, pf_x0:pf_x1]

    bright_faces, face_w, face_h = _detect_bright_card_faces(pf_bgr, layout.card_w, layout.card_h)
    full_card_h = int(round(face_h * 1.14))

    refined_layout = GameLayout(
        canvas_rect=layout.canvas_rect,
        tray_rect=layout.tray_rect,
        slot_rects=layout.slot_rects,
        playfield_rect=layout.playfield_rect,
        card_w=face_w,
        card_h=full_card_h,
        prop_centers=layout.prop_centers,
        prop_available=layout.prop_available,
        confidence=layout.confidence,
    )

    cards: List[CardNode] = []
    bright_mask = np.zeros((pf_bgr.shape[0], pf_bgr.shape[1]), dtype=np.uint8)
    bright_rects: List[Tuple[int, int, int, int, int]] = []
    next_id = 0

    bright_faces.sort(key=lambda t: (t[1] // max(1, face_h // 2), t[0]))

    for rx, ry, fw, fh, det_sc in bright_faces:
        ax, ay = pf_x0 + rx, pf_y0 + ry
        face_patch = img_bgr[ay:ay + fh, ax:ax + fw]
        tid, cls_conf = icon_bank.classify_card(face_patch, is_darkened=False, allow_create=True, face_only=True)
        if tid <= 0:
            continue

        cards.append(
            CardNode(
                card_id=next_id,
                type_id=tid,
                zone=CardZone.MAIN,  # refined dynamically below after dark-card & stripe analysis!
                depth_bonus=1.0,
                blockers=[],
                rect=(ax, ay, fw, min(full_card_h, H - ay)),
                clickable=True,
                confidence=float(min(det_sc, cls_conf)),
            )
        )
        bright_rects.append((next_id, ax, ay, fw, fh))
        lip_end = min(pf_bgr.shape[0], ry + full_card_h)
        bright_mask[ry:lip_end, rx:rx + fw] = 255
        next_id += 1

    # 2. Tray slots (0..6) with exact cream-face snapping
    tray_types: List[int] = []
    slot_occ: List[bool] = []
    for s_rect in refined_layout.slot_rects:
        face_patch = _extract_tray_card_face(img_bgr, s_rect)
        if face_patch is not None:
            tid, _conf = icon_bank.classify_card(
                face_patch, is_darkened=False, allow_create=True, face_only=True, is_tray=True
            )
            slot_occ.append(True)
            if tid > 0:
                tray_types.append(tid)
        else:
            slot_occ.append(False)

    # 3. Darkened (blocked) next-layer cards + blocker graph
    dark_count = 0
    dark_px_map = None
    if detect_dark_peek and pf_bgr.size > 0 and len(bright_rects) > 0:
        dark_dets, dark_px_map = _detect_dark_cards_at_scale(pf_bgr, face_w, face_h, bright_mask)

        for rx, ry, det_sc in dark_dets:
            ax, ay = pf_x0 + rx, pf_y0 + ry
            blockers = []
            for bid, bx, by, bw, bh in bright_rects:
                ix0, iy0 = max(ax, bx), max(ay, by)
                ix1, iy1 = min(ax + face_w, bx + bw), min(ay + face_h, by + bh)
                if ix1 > ix0 and iy1 > iy0:
                    inter = (ix1 - ix0) * (iy1 - iy0)
                    if inter >= 0.04 * face_w * face_h:
                        blockers.append(bid)
            if not blockers:
                continue

            sub_bm = bright_mask[ry:ry + face_h, rx:rx + face_w]
            vis_frac = 1.0 - float((sub_bm > 0).mean())
            tid = 0
            cls_conf = 0.0
            if vis_frac >= 0.55:
                face_patch = img_bgr[ay:ay + face_h, ax:ax + face_w]
                tid, cls_conf = icon_bank.classify_card(
                    face_patch, is_darkened=True, allow_create=False, face_only=True
                )

            cards.append(
                CardNode(
                    card_id=next_id,
                    type_id=tid,
                    zone=CardZone.MAIN,
                    depth_bonus=0.5,
                    blockers=blockers,
                    rect=(ax, ay, face_w, min(full_card_h, H - ay)),
                    clickable=False,
                    confidence=float(cls_conf if tid > 0 else det_sc),
                )
            )
            dark_count += 1
            next_id += 1

    # 4. Dynamic '待消区 vs 资源区' classification!
    _assign_dynamic_clear_vs_resource_zones(
        cards=cards,
        pf_bgr=pf_bgr,
        bright_mask=bright_mask,
        dark_px_map=dark_px_map,
        layout=refined_layout,
        pf_origin=(pf_x0, pf_y0),
        face_w=face_w,
        face_h=face_h,
    )

    return DetectedBoardState(
        layout=refined_layout,
        cards=cards,
        tray_types=tray_types,
        tray_slot_occupied=slot_occ,
        bright_count=len(bright_rects),
        dark_count=dark_count,
    )
