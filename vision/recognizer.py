"""
Scale-invariant empty/occupied classifier and 1..9 digit recognizer for
WeChat Mini-Game '合了个十' / '干了个饭' (16x10 baozi grid).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from .detector import BoardGrid, COLS, ROWS

CANON_W = 24
CANON_H = 32
WORK_SIZE = 64

DEFAULT_TEMPLATE_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "assets",
    "digit_templates.npz",
)


@dataclass
class RecognitionResult:
    grid: np.ndarray          # shape (16, 10), dtype int32, values 0 (empty) or 1..9
    confidences: np.ndarray   # shape (16, 10), dtype float32 in [0, 1]
    occupied: np.ndarray      # shape (16, 10), dtype bool
    low_conf_cells: list      # list of (r, c, digit, conf) where occupied and conf < 0.78


def _extract_cell_glyph(cell_bgr: np.ndarray) -> Tuple[bool, Optional[np.ndarray], Optional[np.ndarray], float, Tuple[int, float]]:
    """
    Analyze a single cell image (BGR).

    Returns:
        (is_occupied, norm_gray_24x32, norm_bin_24x32, aspect_ratio, (num_holes, hole_y_mean))
    """
    ch, cw = cell_bgr.shape[:2]
    if ch < 8 or cw < 8:
        return False, None, None, 0.0, (0, 0.5)

    # 1. Check for bright white baozi interior inside inner region
    y0, y1 = int(round(0.18 * ch)), int(round(0.84 * ch))
    x0, x1 = int(round(0.16 * cw)), int(round(0.84 * cw))
    inner = cell_bgr[y0:y1, x0:x1]
    if inner.size == 0:
        return False, None, None, 0.0, (0, 0.5)

    hsv = cv2.cvtColor(inner, cv2.COLOR_BGR2HSV)
    # Bright near-white pixels (baozi body, tolerant to warm/cool screen tint)
    white_mask = (hsv[:, :, 1] <= 62) & (hsv[:, :, 2] >= 170)
    white_ratio = float(white_mask.mean())
    if white_ratio < 0.22:
        # Empty wooden cell (or occluded/blank)
        return False, None, None, 0.0, (0, 0.5)

    # 2. Upscale grayscale inner crop to WORK_SIZE x WORK_SIZE for crisp sub-pixel thresholding
    gray = cv2.cvtColor(inner, cv2.COLOR_BGR2GRAY)
    gray_up = cv2.resize(gray, (WORK_SIZE, WORK_SIZE), interpolation=cv2.INTER_CUBIC)

    bg_val = float(np.percentile(gray_up, 90))
    fg_val = float(np.percentile(gray_up, 3))
    contrast = bg_val - fg_val
    if contrast < 42.0 or bg_val < 155.0:
        return False, None, None, 0.0, (0, 0.5)

    # Adaptive midpoint threshold between white baozi and black ink
    thresh = fg_val + 0.52 * contrast
    ink = (gray_up < thresh).astype(np.uint8)

    # Remove any border-touching shading (baozi rim occasionally grazes crop border)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(ink)
    kept_mask = np.zeros_like(ink)
    h_u, w_u = ink.shape
    min_area = max(12, int(0.012 * h_u * w_u))

    for i in range(1, num_labels):
        lx, ly, lw, lh, area = stats[i]
        cx, cy = centroids[i]
        if area < min_area:
            continue
        # Reject components touching the outer crop edge unless centered strongly
        touches_edge = (lx <= 1 or ly <= 1 or (lx + lw) >= w_u - 1 or (ly + lh) >= h_u - 1)
        if touches_edge and not (0.30 * w_u <= cx <= 0.70 * w_u and 0.28 * h_u <= cy <= 0.72 * h_u):
            continue
        # Must sit near the center of the baozi
        if 0.20 * w_u <= cx <= 0.80 * w_u and 0.18 * h_u <= cy <= 0.84 * h_u:
            kept_mask[labels == i] = 1

    ys, xs = np.where(kept_mask > 0)
    if len(xs) < min_area:
        return False, None, None, 0.0, (0, 0.5)

    gx0, gx1 = int(xs.min()), int(xs.max()) + 1
    gy0, gy1 = int(ys.min()), int(ys.max()) + 1
    gw, gh = gx1 - gx0, gy1 - gy0
    if gh < 6 or gw < 3:
        return False, None, None, 0.0, (0, 0.5)

    aspect = gw / float(gh)

    # Tight normalized grayscale (inverted: ink=1.0, white=0.0) and binary mask
    pad = 1
    px0, py0 = max(0, gx0 - pad), max(0, gy0 - pad)
    px1, py1 = min(w_u, gx1 + pad), min(h_u, gy1 + pad)
    glyph_gray = (bg_val - gray_up[py0:py1, px0:px1].astype(np.float32)) / max(1.0, contrast)
    glyph_gray = np.clip(glyph_gray, 0.0, 1.0)
    glyph_bin = kept_mask[gy0:gy1, gx0:gx1].astype(np.float32)

    norm_gray = cv2.resize(glyph_gray, (CANON_W, CANON_H), interpolation=cv2.INTER_AREA)
    norm_bin = (cv2.resize(glyph_bin, (CANON_W, CANON_H), interpolation=cv2.INTER_AREA) >= 0.45).astype(np.float32)

    # Topological hole feature on tight binary glyph (padded with 1px white border)
    padded_bin = np.pad((norm_bin > 0.5).astype(np.uint8), 1, mode="constant", constant_values=0)
    inv_bin = 1 - padded_bin
    nh, h_labels, h_stats, h_centroids = cv2.connectedComponentsWithStats(inv_bin, connectivity=4)
    outer_label = h_labels[0, 0]
    hole_ys = []
    for lbl in range(1, nh):
        if lbl == outer_label:
            continue
        if h_stats[lbl, cv2.CC_STAT_AREA] >= 5:
            hole_ys.append((h_centroids[lbl][1] - 1.0) / float(CANON_H))
    num_holes = len(hole_ys)
    hole_y_mean = float(np.mean(hole_ys)) if hole_ys else 0.5

    return True, norm_gray, norm_bin, aspect, (num_holes, hole_y_mean)


def is_cell_occupied_fast(img_bgr: np.ndarray, grid: BoardGrid, r: int, c: int) -> bool:
    """
    Ultra-fast empty-vs-occupied check for live auto-advance monitoring (<0.2ms per board).
    """
    H, W = img_bgr.shape[:2]
    x, y, cw, ch = grid.cell_rect(r, c)
    x0 = max(0, int(round(x + 0.22 * cw)))
    x1 = min(W, int(round(x + 0.78 * cw)))
    y0 = max(0, int(round(y + 0.22 * ch)))
    y1 = min(H, int(round(y + 0.78 * ch)))
    if x1 <= x0 + 2 or y1 <= y0 + 2:
        return False
    roi = img_bgr[y0:y1, x0:x1]
    # White baozi has high min(B,G,R) and small channel spread (low saturation)
    b = roi[:, :, 0].astype(np.int16)
    g = roi[:, :, 1].astype(np.int16)
    r_ch = roi[:, :, 2].astype(np.int16)
    mx = np.maximum(np.maximum(b, g), r_ch)
    mn = np.minimum(np.minimum(b, g), r_ch)
    white = (mx >= 175) & ((mx - mn) <= 55)
    return float(white.mean()) >= 0.22


def get_occupancy_mask_fast(img_bgr: np.ndarray, grid: BoardGrid) -> np.ndarray:
    """Fast 16x10 boolean occupancy matrix for live board tracking."""
    occ = np.zeros((ROWS, COLS), dtype=bool)
    for r in range(ROWS):
        for c in range(COLS):
            occ[r, c] = is_cell_occupied_fast(img_bgr, grid, r, c)
    return occ


def build_templates_from_image(
    img_bgr: np.ndarray,
    grid: BoardGrid,
    ground_truth: np.ndarray,
    save_path: str = DEFAULT_TEMPLATE_PATH,
) -> dict:
    """
    Extract averaged canonical templates for digits 1..9 from a labeled board image.
    """
    H, W = img_bgr.shape[:2]
    grays = {d: [] for d in range(1, 10)}
    bins = {d: [] for d in range(1, 10)}
    aspects = {d: [] for d in range(1, 10)}
    holes = {d: [] for d in range(1, 10)}

    for r in range(ROWS):
        for c in range(COLS):
            d = int(ground_truth[r, c])
            if d < 1 or d > 9:
                continue
            x, y, cw, ch = grid.cell_rect(r, c)
            ix0, iy0 = max(0, int(round(x))), max(0, int(round(y)))
            ix1, iy1 = min(W, int(round(x + cw))), min(H, int(round(y + ch)))
            occ, ng, nb, ar, hole_info = _extract_cell_glyph(img_bgr[iy0:iy1, ix0:ix1])
            if occ and ng is not None:
                grays[d].append(ng)
                bins[d].append(nb)
                aspects[d].append(ar)
                holes[d].append(hole_info)

    tmpl_gray = np.zeros((9, CANON_H, CANON_W), dtype=np.float32)
    tmpl_bin = np.zeros((9, CANON_H, CANON_W), dtype=np.float32)
    tmpl_dist = np.zeros((9, CANON_H, CANON_W), dtype=np.float32)
    tmpl_aspect = np.zeros(9, dtype=np.float32)
    tmpl_holes = np.zeros((9, 2), dtype=np.float32)

    for d in range(1, 10):
        assert len(grays[d]) > 0, f"Missing samples for digit {d}"
        mean_g = np.mean(grays[d], axis=0).astype(np.float32)
        mean_b = (np.mean(bins[d], axis=0) >= 0.45).astype(np.float32)
        # Distance transform (distance to nearest foreground stroke pixel)
        dt = cv2.distanceTransform((1 - mean_b).astype(np.uint8), cv2.DIST_L2, 3)
        tmpl_gray[d - 1] = mean_g
        tmpl_bin[d - 1] = mean_b
        tmpl_dist[d - 1] = dt
        tmpl_aspect[d - 1] = float(np.median(aspects[d]))
        h_counts = [h[0] for h in holes[d]]
        h_ys = [h[1] for h in holes[d]]
        tmpl_holes[d - 1] = [float(np.median(h_counts)), float(np.median(h_ys))]

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    np.savez_compressed(
        save_path,
        tmpl_gray=tmpl_gray,
        tmpl_bin=tmpl_bin,
        tmpl_dist=tmpl_dist,
        tmpl_aspect=tmpl_aspect,
        tmpl_holes=tmpl_holes,
    )
    return {
        "tmpl_gray": tmpl_gray,
        "tmpl_bin": tmpl_bin,
        "tmpl_dist": tmpl_dist,
        "tmpl_aspect": tmpl_aspect,
        "tmpl_holes": tmpl_holes,
    }


class DigitRecognizer:
    """High-accuracy multi-cue recognizer for digits 1..9 on the 16x10 baozi grid."""

    def __init__(self, template_path: str = DEFAULT_TEMPLATE_PATH):
        if not os.path.exists(template_path):
            raise FileNotFoundError(
                f"Digit templates not found at {template_path}. Run template builder first."
            )
        data = np.load(template_path)
        self.tmpl_gray: np.ndarray = data["tmpl_gray"].astype(np.float32)      # (9, H, W)
        self.tmpl_bin: np.ndarray = data["tmpl_bin"].astype(np.float32)        # (9, H, W)
        self.tmpl_dist: np.ndarray = data["tmpl_dist"].astype(np.float32)      # (9, H, W)
        self.tmpl_aspect: np.ndarray = data["tmpl_aspect"].astype(np.float32)  # (9,)
        self.tmpl_holes: np.ndarray = data["tmpl_holes"].astype(np.float32)    # (9, 2)

        # Precompute zero-mean unit-norm flattened grayscale templates for ultra-fast NCC
        flat = self.tmpl_gray.reshape(9, -1)
        flat_zm = flat - flat.mean(axis=1, keepdims=True)
        norms = np.linalg.norm(flat_zm, axis=1, keepdims=True) + 1e-6
        self._tmpl_ncc = flat_zm / norms

    def _classify_glyph(
        self,
        norm_gray: np.ndarray,
        norm_bin: np.ndarray,
        aspect: float,
        hole_info: Tuple[int, float],
    ) -> Tuple[int, float]:
        # 1. Normalized Cross-Correlation (NCC) in [-1, 1] -> mapped to [0, 1]
        g_flat = norm_gray.reshape(-1)
        g_zm = g_flat - g_flat.mean()
        g_norm = float(np.linalg.norm(g_zm)) + 1e-6
        ncc = (self._tmpl_ncc @ (g_zm / g_norm))  # (9,)
        ncc_score = np.clip(ncc, 0.0, 1.0)

        # 2. Binary Dice coefficient (robust to contrast changes)
        inter = (self.tmpl_bin * norm_bin[None, :, :]).sum(axis=(1, 2))
        denom = self.tmpl_bin.sum(axis=(1, 2)) + float(norm_bin.sum()) + 1e-6
        dice_score = (2.0 * inter) / denom

        # 3. Symmetric Chamfer similarity (robust to stroke thickness at low resolution!)
        q_dist = cv2.distanceTransform((1 - norm_bin).astype(np.uint8), cv2.DIST_L2, 3)
        q_sum = float(norm_bin.sum()) + 1e-6
        t_sums = self.tmpl_bin.sum(axis=(1, 2)) + 1e-6
        d_q2t = (self.tmpl_dist * norm_bin[None, :, :]).sum(axis=(1, 2)) / q_sum
        d_t2q = (self.tmpl_bin * q_dist[None, :, :]).sum(axis=(1, 2)) / t_sums
        chamfer = 0.5 * (d_q2t + d_t2q)
        chamfer_score = np.exp(-chamfer / 2.2)

        # 4. Aspect ratio compatibility
        ar_diff = np.abs(self.tmpl_aspect - aspect)
        ar_score = np.exp(-((ar_diff / 0.24) ** 2))

        # 5. Soft topological hole compatibility (gentle tie-breaker for 6/8/9/3/5)
        q_nh, q_hy = hole_info
        hole_bonus = np.zeros(9, dtype=np.float32)
        for i in range(9):
            t_nh, t_hy = self.tmpl_holes[i]
            if int(round(t_nh)) == q_nh:
                if q_nh == 0:
                    hole_bonus[i] = 0.03
                else:
                    # Matching hole position (e.g., 6 bottom vs 9 top)
                    hole_bonus[i] = 0.04 * float(np.exp(-((q_hy - t_hy) / 0.22) ** 2))
            else:
                hole_bonus[i] = -0.02

        total = (
            0.46 * ncc_score
            + 0.22 * dice_score
            + 0.22 * chamfer_score
            + 0.10 * ar_score
            + hole_bonus
        )

        order = np.argsort(total)[::-1]
        best_idx = int(order[0])
        second_idx = int(order[1])
        best_val = float(total[best_idx])
        margin = float(total[best_idx] - total[second_idx])

        # Calibrated confidence combining absolute similarity and separation margin
        conf = float(np.clip(0.55 * best_val + 0.45 * min(1.0, margin / 0.16), 0.0, 1.0))
        return best_idx + 1, conf

    def recognize_board(self, img_bgr: np.ndarray, grid: BoardGrid) -> RecognitionResult:
        H, W = img_bgr.shape[:2]
        out_grid = np.zeros((ROWS, COLS), dtype=np.int32)
        out_conf = np.zeros((ROWS, COLS), dtype=np.float32)
        out_occ = np.zeros((ROWS, COLS), dtype=bool)
        low_conf = []

        for r in range(ROWS):
            for c in range(COLS):
                x, y, cw, ch = grid.cell_rect(r, c)
                ix0 = max(0, int(round(x)))
                iy0 = max(0, int(round(y)))
                ix1 = min(W, int(round(x + cw)))
                iy1 = min(H, int(round(y + ch)))
                cell = img_bgr[iy0:iy1, ix0:ix1]

                occ, ng, nb, ar, hole_info = _extract_cell_glyph(cell)
                if not occ or ng is None:
                    out_grid[r, c] = 0
                    out_conf[r, c] = 1.0
                    out_occ[r, c] = False
                    continue

                digit, conf = self._classify_glyph(ng, nb, ar, hole_info)
                out_grid[r, c] = digit
                out_conf[r, c] = conf
                out_occ[r, c] = True
                if conf < 0.78:
                    low_conf.append((r, c, digit, conf))

        return RecognitionResult(
            grid=out_grid,
            confidences=out_conf,
            occupied=out_occ,
            low_conf_cells=low_conf,
        )
