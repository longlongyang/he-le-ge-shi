"""Read brick faces from one screenshot. No saved artwork or trained templates."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import cv2
import numpy as np

from .solver import COLS, ROWS, SIZE

Rect = tuple[int, int, int, int]
_SIDE = 32
_Y, _X = np.indices((_SIDE, _SIDE))
_RADIUS = np.maximum(abs(_Y - 15.5), abs(_X - 15.5))
_RING = (_RADIUS >= 11) & (_RADIUS < 14)


@dataclass
class Reading:
    # Each nonzero ID is the first matching face's one-based index in this frame.
    board: bytes
    faces: np.ndarray
    features: np.ndarray

    def matches(self, expected: bytes, reference: Reading) -> bool:
        """Check occupancy AND icon identity, even if a push changed the first instance."""
        ids = np.frombuffer(expected, np.uint8)
        occupied = ids != 0
        if not np.array_equal(occupied, np.frombuffer(self.board, np.uint8) != 0):
            return False
        want = reference.features[ids[occupied] - 1]
        got = self.features[occupied]
        distance = np.sqrt(np.mean((got - want) ** 2, axis=1))
        return bool(np.all(distance <= _threshold(want)))


def _threshold(features: np.ndarray) -> np.ndarray:
    # Pale icons have less contrast and need a tighter bound than saturated icons.
    contrast = np.sqrt(np.mean((features - 235) ** 2, axis=1))
    return np.minimum(16, 2 + 0.20 * contrast)


def _icon_feature(face: np.ndarray) -> np.ndarray:
    # Centre on the ink, not the cell. A one-pixel rounding error in the wooden
    # frame otherwise separates copies of a small icon on opposite board edges.
    diff = face[3:-3, 3:-3].astype(np.float32) - np.array([202, 250, 250], np.float32)
    ink = np.clip(np.sqrt((diff * diff).sum(2)) - 25, 0, 160)
    m = cv2.moments(ink)
    if m["m00"] < 1000 or np.std(ink) < 6:
        raise ValueError("格子内没有清晰图案，请核对框选范围")
    center = (3 + m["m10"] / m["m00"], 3 + m["m01"] / m["m00"])
    icon = cv2.getRectSubPix(face, (26, 26), center)
    small = cv2.resize(icon, (13, 13), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(small.astype(np.float32), (5, 5), 0.72).ravel()


def read_board(crop: np.ndarray) -> Reading:
    """Read an inner grid (excluding wood). Reject unpaired or unstable observations."""
    h, w = crop.shape[:2]
    if w < 16 * COLS or h < 16 * ROWS or not 0.65 <= w / h <= 0.78:
        raise ValueError("请框住 14 行 × 10 列的格子，不含木框")
    pixels = cv2.resize(crop, (COLS * _SIDE, ROWS * _SIDE), interpolation=cv2.INTER_AREA)
    faces = pixels.reshape(ROWS, _SIDE, COLS, _SIDE, 3).transpose(0, 2, 1, 3, 4)
    faces = faces.reshape(SIZE, _SIDE, _SIDE, 3)
    # Empty cells show a darkened illustration, not a uniform background.
    b, g, r = np.moveaxis(faces[:, _RING], -1, 0)
    light = ((b > 135) & (g > 187) & (r > 183) & (g.astype(int) + 10 >= b)).mean(1)
    active = np.flatnonzero(light >= 0.60)
    if len(active) < 2:
        raise ValueError("未找到可配对的砖块")
    if len(active) % 2 or np.any((light > 0.24) & (light < 0.60)):
        raise ValueError("棋盘有遮挡或正在变化，请稍后重新识别")

    features = np.zeros((SIZE, 13 * 13 * 3), np.float32)
    for i in active:
        features[i] = _icon_feature(faces[i])

    # Conservative complete-link grouping: a new icon must match every group member.
    # Never force an odd singleton into its nearest visually different group.
    x = features[active]
    norms = (x * x).sum(1)
    dot = cv2.gemm(x, x, 1, None, 0, flags=cv2.GEMM_2_T)
    squared = (norms[:, None] + norms - 2 * dot) / x.shape[1]
    limits = _threshold(x)
    same = squared <= np.minimum(limits[:, None], limits) ** 2
    labels = np.zeros(SIZE, np.uint8)
    for k, i in enumerate(active):
        if labels[i]:
            continue
        group = np.flatnonzero(same[k])
        if not same[group][:, group].all() or labels[active[group]].any():
            raise ValueError("有相似图案无法区分，请放大窗口后重试")
        labels[active[group]] = i + 1
    if any(n % 2 for n in Counter(labels[active]).values()):
        raise ValueError("图案未成对，请检查框选范围或等待动画结束")
    return Reading(labels.tobytes(), faces, features)


def locate(image: np.ndarray) -> tuple[Rect, Reading]:
    """Find a portrait wooden frame, validate its contents, or accept a tight crop."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    wood = cv2.inRange(hsv, (5, 90, 90), (32, 255, 255))
    contours, _ = cv2.findContours(wood, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w >= 160 and 0.67 <= w / h <= 0.74 and cv2.contourArea(contour) > 0.91 * w * h:
            # Top/side trim is about 1/5 of a tile. Allow for the bottom bevel.
            pad = round(0.019 * w)
            boxes.append((x + pad, y + pad, w - 2 * pad, h - pad - round(0.039 * w)))
    boxes.sort(key=lambda box: -box[2])
    h, w = image.shape[:2]
    if 0.68 <= w / h <= 0.74:
        boxes.append((0, 0, w, h))
    problem = "找不到搬了个砖棋盘，请用 F6 框选格子区域"
    for x, y, w, h in boxes:
        try:
            return (x, y, w, h), read_board(image[y : y + h, x : x + w])
        except ValueError as exc:
            problem = str(exc)
    raise ValueError(problem)
