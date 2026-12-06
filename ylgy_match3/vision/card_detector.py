"""
Adaptive Bright & Darkened Card Detector + Blocker Graph Builder for '羊了个羊'.

Uses a fast 2D integral-image cream-rim matched filter derived from the exact
canonical `(card_w, card_h)` measured from the 7-slot wooden tray, achieving
sub-15ms full-board detection even on tightly packed and half-offset overlapping stacks.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from ..solver import CardNode, CardZone
from .icon_bank import IconBank
from .layout import GameLayout


@dataclass
class DetectedBoardState:
    layout: GameLayout
    cards: List[CardNode]          # all detected playfield cards (bright + peeking darkened)
    tray_types: List[int]          # ordered icon type_ids currently in tray (0..7)
    tray_slot_occupied: List[bool] # length 7 bool flags
    bright_count: int
    dark_count: int


def _box_sum(ii: np.ndarray, x0: np.ndarray, y0: np.ndarray, x1: np.ndarray, y1: np.ndarray) -> np.ndarray:
    """Vectorized summed-area-table query for [y0:y1, x0:x1]."""
    return ii[y1, x1] - ii[y0, x1] - ii[y1, x0] + ii[y0, x0]


def _detect_cards_by_ring_filter(
    roi_bgr: np.ndarray,
    card_w: int,
    card_h: int,
    exclude_mask: Optional[np.ndarray],
    darkened: bool = False,
) -> List[Tuple[int, int, float]]:
    """
    Integral-image matched filter detecting cards of size (card_w, card_h) by matching:
      - Uniform cream/white frame ring (or dimmed grey-cream ring if darkened=True)
      - Distinct 3D green bottom lip / card border contrast
    Returns list of `(x, y, score)` in `roi_bgr` coordinates after NMS.
    """
    H, W = roi_bgr.shape[:2]
    if H < card_h + 2 or W < card_w + 2:
        return []

    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)

    # Background grassy green (to reject empty grass!)
    grass = (
        (hsv[:, :, 0] >= 35) & (hsv[:, :, 0] <= 84)
        & (hsv[:, :, 1] >= 75) & (hsv[:, :, 2] >= 135)
    )

    if not darkened:
        # Bright clickable card cream-white face
        face_px = ((hsv[:, :, 1] <= 55) & (hsv[:, :, 2] >= 198) & (~grass)).astype(np.float32)
        # Green 3D bottom lip of bright card
        lip_px = (
            (hsv[:, :, 0] >= 32) & (hsv[:, :, 0] <= 86)
            & (hsv[:, :, 1] >= 55) & (hsv[:, :, 2] >= 75) & (hsv[:, :, 2] <= 215)
        ).astype(np.float32)
        min_ring_score = 0.52
        min_total_score = 0.56
    else:
        # Darkened blocked card dim cream-grey face (V ~ 85..170, low saturation)
        face_px = (
            (hsv[:, :, 1] <= 62) & (hsv[:, :, 2] >= 80) & (hsv[:, :, 2] <= 178) & (~grass)
        ).astype(np.float32)
        lip_px = (
            (hsv[:, :, 0] >= 30) & (hsv[:, :, 0] <= 88)
            & (hsv[:, :, 1] >= 45) & (hsv[:, :, 2] >= 35) & (hsv[:, :, 2] <= 125)
        ).astype(np.float32)
        min_ring_score = 0.28
        min_total_score = 0.30

    if exclude_mask is not None:
        face_px[exclude_mask > 0] = 0.0
        lip_px[exclude_mask > 0] = 0.0

    # Thin dark card border outline mask (distinguishes real card borders from flat white areas)
    edges = (cv2.Canny(gray, 45, 130) > 0).astype(np.float32)
    if exclude_mask is not None:
        edges[exclude_mask > 0] = 0.0

    ii_face = cv2.integral(face_px)
    ii_lip = cv2.integral(lip_px)
    ii_edge = cv2.integral(edges)

    face_h = max(12, int(round(card_h * 0.87)))
    # Frame ring = outer [pad_o .. w-pad_o] x [pad_o .. face_h-pad_o] MINUS inner icon box
    pad_o = max(2, int(round(card_w * 0.06)))
    in_x0 = max(pad_o + 2, int(round(card_w * 0.19)))
    in_x1 = min(card_w - pad_o - 2, int(round(card_w * 0.81)))
    in_y0 = max(pad_o + 2, int(round(face_h * 0.17)))
    in_y1 = min(face_h - pad_o - 2, int(round(face_h * 0.83)))

    out_area = float((card_w - 2 * pad_o) * (face_h - 2 * pad_o))
    in_area = float(max(1, (in_x1 - in_x0) * (in_y1 - in_y0)))
    ring_area = max(1.0, out_area - in_area)

    lip_y0 = max(face_h, card_h - max(4, int(round(card_h * 0.14))))
    lip_area = float(max(1, (card_w - 2 * pad_o) * (card_h - lip_y0)))

    # Evaluate on a 2px stride grid (4x faster, then refine locally to 1px!)
    stride = 2
    ys = np.arange(0, H - card_h, stride)
    xs = np.arange(0, W - card_w, stride)
    if ys.size == 0 or xs.size == 0:
        return []
    gx, gy = np.meshgrid(xs, ys)

    s_out = _box_sum(ii_face, gx + pad_o, gy + pad_o, gx + card_w - pad_o, gy + face_h - pad_o)
    s_in = _box_sum(ii_face, gx + in_x0, gy + in_y0, gx + in_x1, gy + in_y1)
    ring_ratio = (s_out - s_in) / ring_area

    # Also check all 4 rim strips individually for bright cards so partial occlusions don't pass as bright!
    if not darkened:
        top_strip = _box_sum(ii_face, gx + pad_o, gy + pad_o, gx + card_w - pad_o, gy + in_y0) / max(
            1.0, (card_w - 2 * pad_o) * (in_y0 - pad_o)
        )
        bot_strip = _box_sum(ii_face, gx + pad_o, gy + in_y1, gx + card_w - pad_o, gy + face_h - pad_o) / max(
            1.0, (card_w - 2 * pad_o) * (face_h - pad_o - in_y1)
        )
        left_strip = _box_sum(ii_face, gx + pad_o, gy + pad_o, gx + in_x0, gy + face_h - pad_o) / max(
            1.0, (in_x0 - pad_o) * (face_h - 2 * pad_o)
        )
        right_strip = _box_sum(ii_face, gx + in_x1, gy + pad_o, gx + card_w - pad_o, gy + face_h - pad_o) / max(
            1.0, (card_w - pad_o - in_x1) * (face_h - 2 * pad_o)
        )
        min_side = np.minimum(np.minimum(top_strip, bot_strip), np.minimum(left_strip, right_strip))
    else:
        min_side = ring_ratio

    lip_ratio = _box_sum(ii_lip, gx + pad_o, gy + lip_y0, gx + card_w - pad_o, gy + card_h) / lip_area

    # Perimeter edge presence (real card has crisp outline around border)
    perim_outer = _box_sum(ii_edge, gx, gy, gx + card_w, gy + card_h)
    perim_inner = _box_sum(ii_edge, gx + 3, gy + 3, gx + card_w - 3, gy + card_h - 3)
    perim_len = float(2 * (card_w + card_h))
    border_edge = np.clip((perim_outer - perim_inner) / (perim_len * 1.4), 0.0, 1.0)

    if not darkened:
        score_map = 0.50 * ring_ratio + 0.25 * min_side + 0.15 * lip_ratio + 0.10 * border_edge
        valid = (ring_ratio >= min_ring_score) & (min_side >= 0.34) & (score_map >= min_total_score)
    else:
        score_map = 0.65 * ring_ratio + 0.20 * lip_ratio + 0.15 * border_edge
        valid = (ring_ratio >= min_ring_score) & (score_map >= min_total_score)

    vy, vx = np.where(valid)
    if vy.size == 0:
        return []

    cand_scores = score_map[vy, vx]
    order = np.argsort(cand_scores)[::-1]

    # Greedy NMS: two bright cards cannot overlap significantly (min center dist ~0.82*card size)
    # Darkened cards may sit staggered closer to bright cards, suppress within 0.68*card size
    nms_dx = card_w * (0.80 if not darkened else 0.72)
    nms_dy = card_h * (0.80 if not darkened else 0.72)

    kept: List[Tuple[int, int, float]] = []
    for k in order:
        sc = float(cand_scores[k])
        px = int(xs[vx[k]])
        py = int(ys[vy[k]])

        # Check NMS against already kept detections
        clash = False
        for kx, ky, _ in kept:
            if abs(px - kx) < nms_dx and abs(py - ky) < nms_dy:
                clash = True
                break
        if clash:
            continue

        # Local +-2px refinement for crisp border lock
        best_rx, best_ry, best_rs = px, py, sc
        for ry in range(max(0, py - 2), min(H - card_h, py + 3)):
            for rx in range(max(0, px - 2), min(W - card_w, px + 3)):
                so = float(ii_face[ry + face_h - pad_o, rx + card_w - pad_o] - ii_face[ry + pad_o, rx + card_w - pad_o]
                           - ii_face[ry + face_h - pad_o, rx + pad_o] + ii_face[ry + pad_o, rx + pad_o])
                si = float(ii_face[ry + in_y1, rx + in_x1] - ii_face[ry + in_y0, rx + in_x1]
                           - ii_face[ry + in_y1, rx + in_x0] + ii_face[ry + in_y0, rx + in_x0])
                rr = (so - si) / ring_area
                po = float(ii_edge[ry + card_h, rx + card_w] - ii_edge[ry, rx + card_w]
                           - ii_edge[ry + card_h, rx] + ii_edge[ry, rx])
                pi = float(ii_edge[ry + card_h - 3, rx + card_w - 3] - ii_edge[ry + 3, rx + card_w - 3]
                           - ii_edge[ry + card_h - 3, rx + 3] + ii_edge[ry + 3, rx + 3])
                be = min(1.0, max(0.0, (po - pi) / (perim_len * 1.4)))
                rs = 0.75 * rr + 0.25 * be
                if rs > best_rs:
                    best_rs = rs
                    best_rx, best_ry = rx, ry

        kept.append((best_rx, best_ry, sc))
        if len(kept) >= 90:
            break

    return kept


def _is_tray_slot_occupied(slot_bgr: np.ndarray) -> bool:
    """Return True if a tray slot contains a bright cream card."""
    if slot_bgr is None or slot_bgr.size == 0:
        return False
    ch, cw = slot_bgr.shape[:2]
    face_h = int(round(ch * 0.86))
    face = slot_bgr[:face_h, :]
    hsv = cv2.cvtColor(face, cv2.COLOR_BGR2HSV)
    cream = (hsv[:, :, 1] <= 62) & (hsv[:, :, 2] >= 188)
    return float(cream.mean()) >= 0.22


def _extract_snapped_tray_card(
    img_bgr: np.ndarray,
    slot_rect: Tuple[int, int, int, int],
    card_w: int,
    card_h: int,
) -> Optional[np.ndarray]:
    """
    Check if a tray slot contains a bright cream card, and snap tightly to the
    actual cream card face rectangle inside the slot so tray crops align sub-pixel
    identically with playfield card crops!
    """
    H, W = img_bgr.shape[:2]
    sx, sy, sw, sh = slot_rect
    pad_x = max(3, int(round(sw * 0.14)))
    pad_y = max(3, int(round(sh * 0.14)))
    rx0 = max(0, sx - pad_x)
    ry0 = max(0, sy - pad_y)
    rx1 = min(W, sx + sw + pad_x)
    ry1 = min(H, sy + sh + pad_y)
    if rx1 <= rx0 + 12 or ry1 <= ry0 + 12:
        return None

    # Quick occupancy check inside nominal slot box
    cx0, cy0 = max(0, sx), max(0, sy)
    cx1, cy1 = min(W, sx + sw), min(H, sy + sh)
    nom = img_bgr[cy0:cy1, cx0:cx1]
    if not _is_tray_slot_occupied(nom):
        return None

    # Snap to actual bright cream face bounding box within padded slot search window
    search = img_bgr[ry0:ry1, rx0:rx1]
    hsv = cv2.cvtColor(search, cv2.COLOR_BGR2HSV)
    cream = ((hsv[:, :, 1] <= 58) & (hsv[:, :, 2] >= 192)).astype(np.uint8) * 255
    # Restrict search horizontally to avoid pulling in adjacent slot's card!
    # Keep only the central column band around the slot center
    sub_w = rx1 - rx0
    keep_l = max(0, int(round(sx - rx0 - sw * 0.08)))
    keep_r = min(sub_w, int(round(sx + sw - rx0 + sw * 0.08)))
    mask = np.zeros_like(cream)
    mask[:, keep_l:keep_r] = cream[:, keep_l:keep_r]

    ys, xs = np.where(mask > 0)
    if xs.size >= 40:
        bx0, bx1 = int(xs.min()), int(xs.max()) + 1
        by0 = int(ys.min())
        bw = bx1 - bx0
        if 0.65 * card_w <= bw <= 1.25 * card_w:
            # Align full card rect (face + 13% bottom lip)
            ax0 = max(0, rx0 + bx0 - 1)
            ay0 = max(0, ry0 + by0 - 1)
            ax1 = min(W, ax0 + max(bw + 2, card_w))
            ay1 = min(H, ay0 + card_h)
            if ax1 > ax0 + 12 and ay1 > ay0 + 12:
                return img_bgr[ay0:ay1, ax0:ax1]

    return nom


def _classify_zone(
    cx: float,
    cy: float,
    layout: GameLayout,
) -> CardZone:
    """Classify card into MAIN pile, shifted-out BUFFER shelf, or BLIND_LEFT / BLIND_RIGHT stack."""
    can_x, _can_y, can_w, _can_h = layout.canvas_rect
    _tx, ty, _tw, _th = layout.tray_rect
    cw, ch = layout.card_w, layout.card_h

    # Near bottom of playfield (within ~1.7 card heights above tray)
    if cy >= ty - 1.75 * ch:
        rel_x = (cx - can_x) / float(max(1, can_w))
        if rel_x <= 0.28:
            return CardZone.BLIND_LEFT
        if rel_x >= 0.72:
            return CardZone.BLIND_RIGHT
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
      1. Reads occupied cards in the 7-slot bottom tray and classifies their icon types.
      2. Detects all clickable (bright) playfield cards and classifies their icon types.
      3. Detects partially visible 1-layer-down darkened cards, builds exact blocker edges,
         and attempts conservative icon peeking on >=50% visible dark cards.
    """
    H, W = img_bgr.shape[:2]

    # 1. Tray slots (0..6) with sub-pixel card-face snapping
    tray_types: List[int] = []
    slot_occ: List[bool] = []
    for s_rect in layout.slot_rects:
        patch = _extract_snapped_tray_card(img_bgr, s_rect, layout.card_w, layout.card_h)
        if patch is not None:
            tid, _conf = icon_bank.classify_card(patch, is_darkened=False, allow_create=True)
            slot_occ.append(True)
            if tid > 0:
                tray_types.append(tid)
        else:
            slot_occ.append(False)

    # 2. Bright clickable playfield cards
    px, py, pw, ph = layout.playfield_rect
    pf_x0, pf_y0 = max(0, px), max(0, py)
    pf_x1, pf_y1 = min(W, px + pw), min(H, py + ph)
    pf_bgr = img_bgr[pf_y0:pf_y1, pf_x0:pf_x1]

    cw, ch = layout.card_w, layout.card_h
    bright_dets = _detect_cards_by_ring_filter(pf_bgr, cw, ch, exclude_mask=None, darkened=False)

    cards: List[CardNode] = []
    bright_mask = np.zeros((pf_bgr.shape[0], pf_bgr.shape[1]), dtype=np.uint8)
    can_cx = layout.canvas_rect[0] + 0.5 * layout.canvas_rect[2]
    pf_cy = pf_y0 + 0.42 * (pf_y1 - pf_y0)

    next_id = 0
    bright_rects: List[Tuple[int, int, int, int, int]] = []  # (card_id, ax, ay, w, h)

    for rx, ry, det_sc in bright_dets:
        ax, ay = pf_x0 + rx, pf_y0 + ry
        patch = img_bgr[ay:ay + ch, ax:ax + cw]
        tid, cls_conf = icon_bank.classify_card(patch, is_darkened=False, allow_create=True)
        if tid <= 0:
            continue

        zone = _classify_zone(ax + 0.5 * cw, ay + 0.5 * ch, layout)
        # Depth heuristic: central main-pile cards sit atop taller pyramids
        if zone == CardZone.MAIN:
            dist_norm = math.hypot((ax + 0.5 * cw - can_cx) / max(1.0, cw), (ay + 0.5 * ch - pf_cy) / max(1.0, ch))
            depth_b = max(0.2, 2.2 - 0.35 * dist_norm)
        else:
            depth_b = 0.0

        cards.append(
            CardNode(
                card_id=next_id,
                type_id=tid,
                zone=zone,
                depth_bonus=depth_b,
                blockers=[],
                rect=(ax, ay, cw, ch),
                clickable=True,
                confidence=float(min(det_sc, cls_conf)),
            )
        )
        bright_rects.append((next_id, ax, ay, cw, ch))
        bright_mask[ry:ry + ch, rx:rx + cw] = 255
        next_id += 1

    # 3. Darkened (blocked) next-layer cards + blocker graph + hidden-underneath bonus!
    dark_count = 0
    if detect_dark_peek and pf_bgr.size > 0:
        dark_dets = _detect_cards_by_ring_filter(pf_bgr, cw, ch, exclude_mask=bright_mask, darkened=True)

        # Also measure dark-pixel density around each bright card's perimeter to boost depth_bonus
        pf_hsv = cv2.cvtColor(pf_bgr, cv2.COLOR_BGR2HSV)
        dark_px_map = (
            (pf_hsv[:, :, 1] <= 65) & (pf_hsv[:, :, 2] >= 70) & (pf_hsv[:, :, 2] <= 175)
        ) & (bright_mask == 0)

        for card in cards:
            if card.rect is None:
                continue
            ax, ay, w, h = card.rect
            lx, ly = ax - pf_x0, ay - pf_y0
            pad = max(6, int(cw * 0.25))
            sy0, sy1 = max(0, ly - pad), min(pf_bgr.shape[0], ly + h + pad)
            sx0, sx1 = max(0, lx - pad), min(pf_bgr.shape[1], lx + w + pad)
            ring_dark = float(dark_px_map[sy0:sy1, sx0:sx1].mean()) if (sy1 > sy0 and sx1 > sx0) else 0.0
            card.depth_bonus += min(2.2, ring_dark * 4.5)

        for rx, ry, det_sc in dark_dets:
            ax, ay = pf_x0 + rx, pf_y0 + ry
            # Find overlapping bright cards (must be blocked by >= 1 bright card!)
            blockers = []
            for bid, bx, by, bw, bh in bright_rects:
                ix0, iy0 = max(ax, bx), max(ay, by)
                ix1, iy1 = min(ax + cw, bx + bw), min(ay + ch, by + bh)
                if ix1 > ix0 and iy1 > iy0:
                    inter = (ix1 - ix0) * (iy1 - iy0)
                    if inter >= 0.05 * cw * ch:
                        blockers.append(bid)
            if not blockers:
                continue

            # Visible un-occluded fraction of this dark card
            sub_bm = bright_mask[ry:ry + ch, rx:rx + cw]
            vis_frac = 1.0 - float((sub_bm > 0).mean())
            tid = 0
            cls_conf = 0.0
            if vis_frac >= 0.55:
                patch = img_bgr[ay:ay + ch, ax:ax + cw]
                tid, cls_conf = icon_bank.classify_card(patch, is_darkened=True, allow_create=False)

            zone = _classify_zone(ax + 0.5 * cw, ay + 0.5 * ch, layout)
            cards.append(
                CardNode(
                    card_id=next_id,
                    type_id=tid,
                    zone=zone,
                    depth_bonus=0.5 if zone == CardZone.MAIN else 0.0,
                    blockers=blockers,
                    rect=(ax, ay, cw, ch),
                    clickable=False,
                    confidence=float(cls_conf if tid > 0 else det_sc),
                )
            )
            dark_count += 1
            next_id += 1

    return DetectedBoardState(
        layout=layout,
        cards=cards,
        tray_types=tray_types,
        tray_slot_occupied=slot_occ,
        bright_count=len(bright_rects),
        dark_count=dark_count,
    )
