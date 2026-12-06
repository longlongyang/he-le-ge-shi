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


def _classify_zone(
    cx: float,
    cy: float,
    layout: GameLayout,
    face_w: int,
    face_h: int,
    all_bright_xs: List[float],
) -> CardZone:
    """Classify card into MAIN pile, BUFFER shelf, or BLIND_LEFT / BLIND_RIGHT stack."""
    can_x, _can_y, can_w, _can_h = layout.canvas_rect
    _tx, ty, _tw, _th = layout.tray_rect
    can_mid_x = can_x + 0.5 * can_w

    # Lower band right above the tray (where blind stacks & shifted-out buffer live)
    if cy >= ty - 3.6 * face_h:
        # Left/right outer flanks (typical blind stacks sit >= 2.6 card widths from center)
        if abs(cx - can_mid_x) >= max(2.55 * face_w, 0.24 * can_w):
            return CardZone.BLIND_LEFT if cx < can_mid_x else CardZone.BLIND_RIGHT
        # Shifted-out buffer sits right above the tray (< 1.5 card heights from tray top)
        if cy >= ty - 1.45 * face_h:
            return CardZone.BUFFER
    return CardZone.MAIN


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
         blocker edges, and scores deep stacks.
    """
    H, W = img_bgr.shape[:2]

    # 1. Playfield bright clickable cards FIRST (so playfield populates crisp prototypes first!)
    px, py, pw, ph = layout.playfield_rect
    pf_x0, pf_y0 = max(0, px), max(0, py)
    pf_x1, pf_y1 = min(W, px + pw), min(H, py + ph)
    pf_bgr = img_bgr[pf_y0:pf_y1, pf_x0:pf_x1]

    bright_faces, face_w, face_h = _detect_bright_card_faces(pf_bgr, layout.card_w, layout.card_h)
    full_card_h = int(round(face_h * 1.14))

    # Update layout card dimensions to the true measured playfield card size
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
    can_cx = refined_layout.canvas_rect[0] + 0.5 * refined_layout.canvas_rect[2]
    pf_cy = pf_y0 + 0.44 * (pf_y1 - pf_y0)

    all_bright_xs = [pf_x0 + fx + 0.5 * fw for fx, _fy, fw, _fh, _c in bright_faces]
    bright_rects: List[Tuple[int, int, int, int, int]] = []
    next_id = 0

    # Deterministic top-to-bottom, left-to-right ordering
    bright_faces.sort(key=lambda t: (t[1] // max(1, face_h // 2), t[0]))

    for rx, ry, fw, fh, det_sc in bright_faces:
        ax, ay = pf_x0 + rx, pf_y0 + ry
        face_patch = img_bgr[ay:ay + fh, ax:ax + fw]
        tid, cls_conf = icon_bank.classify_card(face_patch, is_darkened=False, allow_create=True, face_only=True)
        if tid <= 0:
            continue

        zone = _classify_zone(ax + 0.5 * fw, ay + 0.5 * fh, refined_layout, face_w, face_h, all_bright_xs)
        if zone == CardZone.MAIN:
            dist_norm = math.hypot((ax + 0.5 * fw - can_cx) / max(1.0, face_w), (ay + 0.5 * fh - pf_cy) / max(1.0, face_h))
            depth_b = max(0.2, 2.2 - 0.35 * dist_norm)
        else:
            depth_b = 0.0

        # Card rect spans face + small lip height for accurate overlay & safe clicking
        cards.append(
            CardNode(
                card_id=next_id,
                type_id=tid,
                zone=zone,
                depth_bonus=depth_b,
                blockers=[],
                rect=(ax, ay, fw, min(full_card_h, H - ay)),
                clickable=True,
                confidence=float(min(det_sc, cls_conf)),
            )
        )
        bright_rects.append((next_id, ax, ay, fw, fh))
        # Mask out bright face + green bottom lip so dark detector ignores bright cards completely
        lip_end = min(pf_bgr.shape[0], ry + full_card_h)
        bright_mask[ry:lip_end, rx:rx + fw] = 255
        next_id += 1

    # 2. Tray slots (0..6) with exact cream-face snapping (scale-invariant match against playfield!)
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

    # 3. Darkened (blocked) next-layer cards + blocker graph + deep-stack density bonus
    dark_count = 0
    if detect_dark_peek and pf_bgr.size > 0 and len(bright_rects) > 0:
        dark_dets, dark_px_map = _detect_dark_cards_at_scale(pf_bgr, face_w, face_h, bright_mask)

        # Boost depth_bonus for bright cards sitting directly atop darkened piles / striped stacks
        for card in cards:
            if card.rect is None:
                continue
            ax, ay, w, h = card.rect
            lx, ly = ax - pf_x0, ay - pf_y0
            pad = max(5, int(face_w * 0.25))
            sy0, sy1 = max(0, ly - pad), min(pf_bgr.shape[0], ly + h + pad)
            sx0, sx1 = max(0, lx - pad), min(pf_bgr.shape[1], lx + w + pad)
            ring_dark = float(dark_px_map[sy0:sy1, sx0:sx1].mean()) if (sy1 > sy0 and sx1 > sx0) else 0.0
            card.depth_bonus += min(2.2, ring_dark * 4.5)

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

            zone = _classify_zone(ax + 0.5 * face_w, ay + 0.5 * face_h, refined_layout, face_w, face_h, all_bright_xs)
            cards.append(
                CardNode(
                    card_id=next_id,
                    type_id=tid,
                    zone=zone,
                    depth_bonus=0.5 if zone == CardZone.MAIN else 0.0,
                    blockers=blockers,
                    rect=(ax, ay, face_w, min(full_card_h, H - ay)),
                    clickable=False,
                    confidence=float(cls_conf if tid > 0 else det_sc),
                )
            )
            dark_count += 1
            next_id += 1

    return DetectedBoardState(
        layout=refined_layout,
        cards=cards,
        tray_types=tray_types,
        tray_slot_occupied=slot_occ,
        bright_count=len(bright_rects),
        dark_count=dark_count,
    )
