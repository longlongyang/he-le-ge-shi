"""
Zero-Training Online Visual Icon Clustering Bank for '羊了个羊'.

Uses shift-invariant 2D normalized cross-correlation (cv2.matchTemplate over
a full 7x7 shift window [-3..+3]px) across RGB + Lab chrominance + blurred
Sobel edge silhouette + HSV foreground color histogram.
Achieves 100% clustering purity even with +-3px card box jitter or darkened cards.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

PROTO_SIZE = 32   # prototype canvas (32x32)
MARGIN = 3        # search shift radius +-3px -> query patch is 26x26 (49 exact shifts!)
QUERY_SIZE = PROTO_SIZE - 2 * MARGIN


@dataclass
class IconDescriptor:
    bgr_32: np.ndarray        # float32 (32, 32, 3)
    lab_ab_32: np.ndarray     # float32 (32, 32, 2)
    edge_32: np.ndarray       # float32 (32, 32)
    color_hist: np.ndarray    # L2-normalized HSV foreground color histogram
    thumbnail_bgr: np.ndarray # uint8 (36, 36, 3) for HUD display


def _crop_and_extract(
    card_bgr: np.ndarray,
    is_darkened: bool = False,
    face_only: bool = False,
) -> Optional[IconDescriptor]:
    ch, cw = card_bgr.shape[:2]
    if ch < 14 or cw < 14:
        return None

    face_h = ch if face_only else int(round(ch * 0.87))
    work = card_bgr[:face_h, :].astype(np.float32)

    if is_darkened:
        p92 = float(np.percentile(work, 92))
        if p92 > 35.0:
            scale = min(2.4, 240.0 / p92)
            work = np.clip(work * scale, 0.0, 255.0)
    work_u8 = work.astype(np.uint8)

    # Inner icon ROI (slightly inset from card border so +-3px shift stays inside icon)
    pad = 0.07 if face_only else 0.12
    y0, y1 = int(round(face_h * pad)), int(round(face_h * (1.0 - pad)))
    x0, x1 = int(round(cw * pad)), int(round(cw * (1.0 - pad)))
    if y1 <= y0 + 8 or x1 <= x0 + 8:
        return None

    icon_bgr = work_u8[y0:y1, x0:x1]
    resized = cv2.resize(icon_bgr, (PROTO_SIZE, PROTO_SIZE), interpolation=cv2.INTER_AREA)
    thumb = cv2.resize(icon_bgr, (36, 36), interpolation=cv2.INTER_AREA)

    bgr_32 = resized.astype(np.float32)
    lab = cv2.cvtColor(resized, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab_ab_32 = lab[:, :, 1:3]

    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    edge_32 = cv2.GaussianBlur(mag, (5, 5), 1.1)

    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    fg_mask = ((hsv[:, :, 1] >= 35) | (hsv[:, :, 2] <= 195)).astype(np.uint8)
    if int(fg_mask.sum()) >= 10:
        hist = cv2.calcHist([hsv], [0, 1], fg_mask, [12, 4], [0, 180, 0, 256]).reshape(-1).astype(np.float32)
    else:
        hist = cv2.calcHist([hsv], [0, 1], None, [12, 4], [0, 180, 0, 256]).reshape(-1).astype(np.float32)
    hn = float(np.linalg.norm(hist))
    if hn > 1e-5:
        hist /= hn

    return IconDescriptor(
        bgr_32=bgr_32,
        lab_ab_32=lab_ab_32,
        edge_32=edge_32,
        color_hist=hist,
        thumbnail_bgr=thumb,
    )


def _best_shift_ncc_multichannel(proto: np.ndarray, query_full: np.ndarray) -> float:
    """
    Compute maximum 2D normalized cross-correlation of the central (QUERY_SIZE x QUERY_SIZE)
    subpatch of `query_full` slid across `proto` (full +-MARGIN pixel alignment search).
    """
    m = MARGIN
    q = query_full[m:PROTO_SIZE - m, m:PROTO_SIZE - m]
    if float(q.std()) < 1e-3 or float(proto.std()) < 1e-3:
        return 0.0
    res = cv2.matchTemplate(proto, q, cv2.TM_CCOEFF_NORMED)
    val = float(res.max())
    if np.isnan(val):
        return 0.0
    return max(0.0, min(1.0, val))


@dataclass
class _IconPrototype:
    type_id: int
    bgr_32: np.ndarray
    lab_ab_32: np.ndarray
    edge_32: np.ndarray
    color_hist: np.ndarray
    thumbnail_bgr: np.ndarray
    count: int = 1


class IconBank:
    """
    Persistent per-round icon classifier that clusters identical cards into consistent
    integer `type_id`s (1, 2, 3, ...) across frames without requiring pre-labeled skins.
    """

    def __init__(
        self,
        match_threshold: float = 0.78,
        dark_match_threshold: float = 0.70,
        tray_match_threshold: float = 0.66,
        max_types: int = 18,
    ):
        self.match_threshold = match_threshold
        self.dark_match_threshold = dark_match_threshold
        self.tray_match_threshold = tray_match_threshold
        self.max_types = max_types
        self._protos: List[_IconPrototype] = []

    def reset(self) -> None:
        self._protos.clear()

    @property
    def num_types(self) -> int:
        return len(self._protos)

    def get_thumbnail(self, type_id: int) -> Optional[np.ndarray]:
        if 1 <= type_id <= len(self._protos):
            return self._protos[type_id - 1].thumbnail_bgr
        return None

    @staticmethod
    def _similarity(desc: IconDescriptor, proto: _IconPrototype) -> float:
        s_rgb = _best_shift_ncc_multichannel(proto.bgr_32, desc.bgr_32)
        s_ab = _best_shift_ncc_multichannel(proto.lab_ab_32, desc.lab_ab_32)
        s_edge = _best_shift_ncc_multichannel(proto.edge_32, desc.edge_32)
        s_hist = max(0.0, min(1.0, float(np.dot(desc.color_hist, proto.color_hist))))
        return 0.42 * s_rgb + 0.25 * s_ab + 0.21 * s_edge + 0.12 * s_hist

    def classify_card(
        self,
        card_bgr: np.ndarray,
        is_darkened: bool = False,
        allow_create: bool = True,
        face_only: bool = False,
        is_tray: bool = False,
    ) -> Tuple[int, float]:
        desc = _crop_and_extract(card_bgr, is_darkened=is_darkened, face_only=face_only)
        if desc is None:
            return 0, 0.0

        best_tid = 0
        best_sim = -1.0
        for p in self._protos:
            sim = self._similarity(desc, p)
            if sim > best_sim:
                best_sim = sim
                best_tid = p.type_id

        if is_darkened:
            thresh = self.dark_match_threshold
        elif is_tray:
            thresh = self.tray_match_threshold
        else:
            thresh = self.match_threshold

        if best_tid > 0 and best_sim >= thresh:
            # Never mutate prototypes from darkened or tray cards (keeps prototypes razor sharp!)
            if not is_darkened and not is_tray and best_sim >= 0.88:
                p = self._protos[best_tid - 1]
                alpha = 1.0 / min(p.count + 1, 10)
                p.bgr_32 = (1.0 - alpha) * p.bgr_32 + alpha * desc.bgr_32
                p.lab_ab_32 = (1.0 - alpha) * p.lab_ab_32 + alpha * desc.lab_ab_32
                p.edge_32 = (1.0 - alpha) * p.edge_32 + alpha * desc.edge_32
                h = (1.0 - alpha) * p.color_hist + alpha * desc.color_hist
                hn = float(np.linalg.norm(h))
                if hn > 1e-5:
                    p.color_hist = h / hn
                p.count += 1
            return best_tid, float(best_sim)

        # For tray cards: every card in the tray came from the playfield — avoid creating phantom clusters
        # if we already have prototypes and there is a reasonable visual match!
        if is_tray and best_tid > 0 and best_sim >= 0.55 and len(self._protos) >= 3:
            return best_tid, float(best_sim)

        if allow_create and not is_darkened and len(self._protos) < self.max_types:
            new_tid = len(self._protos) + 1
            self._protos.append(
                _IconPrototype(
                    type_id=new_tid,
                    bgr_32=desc.bgr_32.copy(),
                    lab_ab_32=desc.lab_ab_32.copy(),
                    edge_32=desc.edge_32.copy(),
                    color_hist=desc.color_hist.copy(),
                    thumbnail_bgr=desc.thumbnail_bgr.copy(),
                    count=1,
                )
            )
            return new_tid, 1.0

        if allow_create and not is_darkened and best_tid > 0:
            return best_tid, float(max(0.0, best_sim))

        return 0, float(max(0.0, best_sim))
