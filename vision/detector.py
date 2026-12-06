"""
Board detector for WeChat Mini-Game '合了个十' / '干了个饭' (16 rows x 10 cols).

Supports:
1. Full-screen / window automatic detection of the wooden 16x10 board rectangle
   (immune to the bomb fuse bar above the board and arbitrary PC desktop clutter).
2. Sub-pixel grid refinement inside any rough bounding box (auto-detected or manually snipped),
   snapping accurately onto the 16x10 baozi grid even when many cells are already cleared.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

ROWS = 16
COLS = 10


@dataclass
class BoardGrid:
    """Exact inner 16x10 grid geometry in image pixel coordinates."""
    x0: float
    y0: float
    x1: float
    y1: float
    outer_box: Tuple[int, int, int, int]  # (x, y, w, h)
    confidence: float = 1.0

    @property
    def width(self) -> float:
        return self.x1 - self.x0

    @property
    def height(self) -> float:
        return self.y1 - self.y0

    @property
    def cell_w(self) -> float:
        return self.width / COLS

    @property
    def cell_h(self) -> float:
        return self.height / ROWS

    def cell_rect(self, r: int, c: int) -> Tuple[float, float, float, float]:
        cw = self.cell_w
        ch = self.cell_h
        return (self.x0 + c * cw, self.y0 + r * ch, cw, ch)

    def move_rect(self, r1: int, c1: int, r2: int, c2: int) -> Tuple[float, float, float, float]:
        cw = self.cell_w
        ch = self.cell_h
        return (
            self.x0 + c1 * cw,
            self.y0 + r1 * ch,
            (c2 - c1 + 1) * cw,
            (r2 - r1 + 1) * ch,
        )


def _longest_true_run(mask_1d: np.ndarray) -> Optional[Tuple[int, int]]:
    """Return (start, end_exclusive) of the longest contiguous True run."""
    if not np.any(mask_1d):
        return None
    padded = np.concatenate(([False], mask_1d, [False]))
    diff = np.diff(padded.astype(np.int8))
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]
    lengths = ends - starts
    best = int(np.argmax(lengths))
    return int(starts[best]), int(ends[best])


def _tighten_outer_board_box(
    hsv: np.ndarray,
    box: Tuple[int, int, int, int],
) -> Optional[Tuple[int, int, int, int]]:
    """
    Trim off any merged external protrusions (such as the bomb fuse bar above the board)
    by finding the largest solid rectangular core of board pixels (wood + white baozi + dark ink/border).
    """
    H, W = hsv.shape[:2]
    x, y, w, h = box
    x = max(0, x)
    y = max(0, y)
    w = min(W - x, w)
    h = min(H - y, h)
    roi_hsv = hsv[y:y+h, x:x+w]

    # Pixels belonging to the board: warm wood OR white baozi OR dark brown/black border & digit ink
    wood = (
        (roi_hsv[:, :, 0] >= 7) & (roi_hsv[:, :, 0] <= 34)
        & (roi_hsv[:, :, 1] >= 40) & (roi_hsv[:, :, 2] >= 45)
    )
    white = (roi_hsv[:, :, 1] <= 55) & (roi_hsv[:, :, 2] >= 175)
    dark = roi_hsv[:, :, 2] <= 110
    board_px = wood | white | dark

    # Exclude sage-green background explicitly
    green = (
        (roi_hsv[:, :, 0] >= 48) & (roi_hsv[:, :, 0] <= 98)
        & (roi_hsv[:, :, 1] >= 35) & (roi_hsv[:, :, 2] >= 100)
    )
    solid = board_px & (~green)

    # First tighten vertically using interior column span
    row_cov = solid.mean(axis=1)
    y_run = _longest_true_run(row_cov >= 0.78)
    if y_run is None:
        return None
    ry0, ry1 = y_run
    # Now tighten horizontally inside [ry0:ry1]
    col_cov = solid[ry0:ry1, :].mean(axis=0)
    x_run = _longest_true_run(col_cov >= 0.78)
    if x_run is None:
        return None
    rx0, rx1 = x_run

    # One more pass vertically inside tightened columns for exact pixel boundary
    row_cov2 = solid[:, rx0:rx1].mean(axis=1)
    y_run2 = _longest_true_run(row_cov2 >= 0.82)
    if y_run2 is not None:
        ry0, ry1 = y_run2

    nw, nh = rx1 - rx0, ry1 - ry0
    if nw < 80 or nh < 120:
        return None
    return (x + rx0, y + ry0, nw, nh)


def _find_wood_candidates(img_bgr: np.ndarray):
    """
    Find candidate rectangular regions matching the wooden 16x10 board.
    Works both on standalone phone screenshots AND on full PC desktop screens
    containing a PC WeChat Mini-Game window.
    """
    H, W = img_bgr.shape[:2]
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

    # Downsample very large images for fast, scale-consistent contour search
    max_dim = max(H, W)
    ds = 1.0
    if max_dim > 1200:
        ds = 1200.0 / max_dim
        hsv_s = cv2.resize(hsv, (int(round(W * ds)), int(round(H * ds))), interpolation=cv2.INTER_AREA)
    else:
        hsv_s = hsv
    Hs, Ws = hsv_s.shape[:2]

    # Warm wooden tan/brown mask (board interior grid lines + outer wooden frame)
    wood_s = (
        (hsv_s[:, :, 0] >= 8) & (hsv_s[:, :, 0] <= 32)
        & (hsv_s[:, :, 1] >= 48) & (hsv_s[:, :, 1] <= 235)
        & (hsv_s[:, :, 2] >= 55) & (hsv_s[:, :, 2] <= 245)
    ).astype(np.uint8) * 255

    # Small open removes stray desktop wood pixels; moderate close connects wooden lattice
    # WITHOUT bridging the gap to the bomb fuse bar!
    k_open = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    wood_clean = cv2.morphologyEx(wood_s, cv2.MORPH_OPEN, k_open)
    wood_filled = cv2.morphologyEx(wood_clean, cv2.MORPH_CLOSE, k_close)

    # Fill interior holes of the wooden lattice by drawing external contours filled
    contours, _ = cv2.findContours(wood_filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    candidates = []
    min_w = max(100, int(min(W, H) * 0.10))
    min_h = max(160, int(min(W, H) * 0.15))

    wood_full = (
        (hsv[:, :, 0] >= 8) & (hsv[:, :, 0] <= 32)
        & (hsv[:, :, 1] >= 45) & (hsv[:, :, 2] >= 50)
    )
    white_full = (hsv[:, :, 1] <= 55) & (hsv[:, :, 2] >= 185)

    for cnt in contours:
        xs, ys, ws, hs = cv2.boundingRect(cnt)
        # Map back to full-res coordinates with slight padding for tightening
        x = int(round(xs / ds))
        y = int(round(ys / ds))
        w = int(round(ws / ds))
        h = int(round(hs / ds))
        if w < min_w or h < min_h:
            continue

        tight = _tighten_outer_board_box(hsv, (x, y, w, h))
        if tight is None:
            continue
        tx, ty, tw, th = tight
        if tw < min_w or th < min_h:
            continue

        aspect = tw / float(th)
        if not (0.52 <= aspect <= 0.76):
            continue

        roi_wood = float(wood_full[ty:ty+th, tx:tx+tw].mean())
        roi_white = float(white_full[ty:ty+th, tx:tx+tw].mean())
        if roi_wood < 0.16:
            continue

        # Bonus for sage-green background right above/below the board
        pad = max(6, int(tw * 0.03))
        green_hits = 0
        for sy, sx in [
            (max(0, ty - pad), tx + tw // 2),
            (min(H - 1, ty + th + pad), tx + tw // 2),
            (max(0, ty - pad), tx + tw // 4),
            (min(H - 1, ty + th + pad), tx + 3 * tw // 4),
        ]:
            hv, sv, vv = hsv[sy, sx]
            if 50 <= hv <= 95 and 35 <= sv <= 200 and 100 <= vv <= 235:
                green_hits += 1
        green_bonus = 1.0 + 0.35 * (green_hits / 4.0)

        aspect_score = max(0.1, 1.0 - abs(aspect - 0.641) * 4.0)
        baozi_bonus = 1.15 if roi_white > 0.04 else 0.95
        score = aspect_score * green_bonus * baozi_bonus * (np.log1p(tw * th) / 15.0)
        candidates.append((score, (tx, ty, tw, th)))

    candidates.sort(key=lambda t: t[0], reverse=True)
    return candidates


def _detect_baozi_centers(roi_bgr: np.ndarray, est_cw: float, est_ch: float) -> np.ndarray:
    """
    Find centers of white baozi blobs WITHOUT dilating/merging neighbors.
    Uses external contours of white regions (automatically enclosing black digits!).
    """
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    white = ((hsv[:, :, 1] <= 55) & (hsv[:, :, 2] >= 185)).astype(np.uint8) * 255

    # Only external contours: enclosed digits inside white baozi are automatically filled
    # without ANY outward dilation that could merge neighboring baozi!
    contours, _ = cv2.findContours(white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    centers = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if not (0.40 * est_cw <= w <= 1.15 * est_cw and 0.40 * est_ch <= h <= 1.15 * est_ch):
            continue
        area = cv2.contourArea(cnt)
        if area < 0.22 * est_cw * est_ch:
            continue
        # Center of bounding box is super clean and symmetric for the baozi shape
        centers.append((x + 0.5 * w, y + 0.5 * h))
    if not centers:
        return np.empty((0, 2), dtype=np.float64)
    return np.array(centers, dtype=np.float64)


def _refine_inner_grid_from_box(
    img_bgr: np.ndarray,
    box: Tuple[int, int, int, int],
    is_tight_manual: bool = False,
) -> BoardGrid:
    """
    Refine exact sub-pixel 16x10 inner grid bounds inside `box`.
    """
    H, W = img_bgr.shape[:2]
    bx, by, bw, bh = box
    bx = max(0, min(W - 2, int(bx)))
    by = max(0, min(H - 2, int(by)))
    bw = max(2, min(W - bx, int(bw)))
    bh = max(2, min(H - by, int(bh)))

    roi = img_bgr[by:by+bh, bx:bx+bw]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    # Check whether outer dark wooden border is present inside `box`
    col_dark = (gray < 105).mean(axis=0)
    row_dark = (gray < 105).mean(axis=1)
    has_outer_frame = (
        col_dark[: max(3, int(bw * 0.05))].max() > 0.40
        and col_dark[-max(3, int(bw * 0.05)) :].max() > 0.40
        and row_dark[: max(3, int(bh * 0.04))].max() > 0.40
        and row_dark[-max(3, int(bh * 0.04)) :].max() > 0.40
    )

    if is_tight_manual and not has_outer_frame:
        gx0_def, gx1_def = 0.0, float(bw)
        gy0_def, gy1_def = 0.0, float(bh)
    else:
        # Calibrated from real wooden board geometry:
        # inner grid spans [0.0313..0.9685] horizontally and [0.0203..0.9823] vertically
        gx0_def, gx1_def = 0.0313 * bw, 0.9685 * bw
        gy0_def, gy1_def = 0.0203 * bh, 0.9823 * bh

    cw_init = (gx1_def - gx0_def) / COLS
    ch_init = (gy1_def - gy0_def) / ROWS

    pts = _detect_baozi_centers(roi, cw_init, ch_init)

    if len(pts) >= 12:
        gx0_cur, gy0_cur = gx0_def, gy0_def
        cw_cur, ch_cur = cw_init, ch_init

        for _ in range(5):
            cols_idx = np.rint((pts[:, 0] - gx0_cur) / cw_cur - 0.5).astype(int)
            rows_idx = np.rint((pts[:, 1] - gy0_cur) / ch_cur - 0.5).astype(int)
            valid = (
                (cols_idx >= 0) & (cols_idx < COLS)
                & (rows_idx >= 0) & (rows_idx < ROWS)
            )
            if valid.sum() < 8:
                break
            vc, vr = cols_idx[valid], rows_idx[valid]
            vx, vy = pts[valid, 0], pts[valid, 1]

            rx = np.abs(vx - (gx0_cur + (vc + 0.5) * cw_cur))
            ry = np.abs(vy - (gy0_cur + (vr + 0.5) * ch_cur))
            inliers = (rx < 0.30 * cw_cur) & (ry < 0.30 * ch_cur)
            if inliers.sum() < 8:
                break
            vc, vr, vx, vy = vc[inliers], vr[inliers], vx[inliers], vy[inliers]

            if len(np.unique(vc)) >= 3:
                A_x = np.column_stack([np.ones_like(vc, dtype=np.float64), vc + 0.5])
                gx0_new, cw_new = np.linalg.lstsq(A_x, vx, rcond=None)[0]
                if 0.82 * cw_init <= cw_new <= 1.18 * cw_init:
                    gx0_cur, cw_cur = float(gx0_new), float(cw_new)
            if len(np.unique(vr)) >= 3:
                A_y = np.column_stack([np.ones_like(vr, dtype=np.float64), vr + 0.5])
                gy0_new, ch_new = np.linalg.lstsq(A_y, vy, rcond=None)[0]
                if 0.82 * ch_init <= ch_new <= 1.18 * ch_init:
                    gy0_cur, ch_cur = float(gy0_new), float(ch_new)

        ratio = cw_cur / max(1e-6, ch_cur)
        if 0.88 <= ratio <= 1.14:
            gx0 = bx + gx0_cur
            gy0 = by + gy0_cur
            gx1 = gx0 + COLS * cw_cur
            gy1 = gy0 + ROWS * ch_cur
            conf = min(1.0, 0.75 + 0.25 * min(1.0, len(pts) / 140.0))
            return BoardGrid(
                x0=gx0, y0=gy0, x1=gx1, y1=gy1,
                outer_box=(bx, by, bw, bh),
                confidence=conf,
            )

    return BoardGrid(
        x0=bx + gx0_def,
        y0=by + gy0_def,
        x1=bx + gx1_def,
        y1=by + gy1_def,
        outer_box=(bx, by, bw, bh),
        confidence=0.65,
    )


def detect_board(
    img_bgr: np.ndarray,
    manual_box: Optional[Tuple[int, int, int, int]] = None,
) -> Optional[BoardGrid]:
    """
    Detect the 16x10 board in `img_bgr`.
    If `manual_box` (x, y, w, h) is provided, refines the exact 16x10 grid inside it.
    Otherwise automatically searches `img_bgr` for the wooden game board.
    """
    if img_bgr is None or img_bgr.size == 0:
        return None
    if manual_box is not None:
        return _refine_inner_grid_from_box(img_bgr, manual_box, is_tight_manual=True)

    candidates = _find_wood_candidates(img_bgr)
    if not candidates:
        return None
    _, best_box = candidates[0]
    return _refine_inner_grid_from_box(img_bgr, best_box, is_tight_manual=False)
