"""
Python wrapper for the C++17 '羊了个羊' Match-3 Strategic Lookahead & Endgame Solver.
"""
from __future__ import annotations

import ctypes
import os
import platform
import time
from dataclasses import dataclass, field
from enum import IntEnum
from typing import List, Optional, Sequence

import numpy as np

TRAY_CAP = 7
MAX_PLAN = 16


class CardZone(IntEnum):
    MAIN = 0         # 待消区 (active deep tower(s) to dig down first!)
    BUFFER = 1       # 移出暂存资源区
    BLIND_LEFT = 2   # 左盲盒资源区
    BLIND_RIGHT = 3  # 右盲盒资源区
    SHALLOW_RES = 4  # 动态浅层资源区 (flat/shallow cards kept as virtual extra tray slots!)

    @property
    def is_resource(self) -> bool:
        return self != CardZone.MAIN


class SolverActionKind(IntEnum):
    CLICK_CARD = 0
    PROP_MOVE_OUT = -1
    PROP_SHUFFLE = -2
    PROP_UNDO = -3
    DEAD_END = -99


PROP_MOVE_OUT_BIT = 1 << 0
PROP_UNDO_BIT = 1 << 1
PROP_SHUFFLE_BIT = 1 << 2


@dataclass
class CardNode:
    """A detected or simulated card on the playfield."""
    card_id: int
    type_id: int                           # 1..63 for known icon, 0 for unknown peeking/buried card
    zone: CardZone = CardZone.MAIN
    depth_bonus: float = 0.0               # higher = deeper central stack / covers hidden cards
    blockers: List[int] = field(default_factory=list)  # list of card_id values overlapping this card
    # Optional screen pixel box (x, y, w, h) for live overlay & auto-clicking
    rect: Optional[tuple] = None
    clickable: bool = True
    confidence: float = 1.0


@dataclass
class PropAvailability:
    move_out: bool = True
    undo: bool = True
    shuffle: bool = True

    def to_mask(self) -> int:
        m = 0
        if self.move_out:
            m |= PROP_MOVE_OUT_BIT
        if self.undo:
            m |= PROP_UNDO_BIT
        if self.shuffle:
            m |= PROP_SHUFFLE_BIT
        return m


@dataclass
class Match3Decision:
    action_kind: SolverActionKind
    target_card_id: Optional[int]          # card_id (matching CardNode.card_id) if CLICK_CARD
    plan_card_ids: List[int]               # multi-step planned card_id sequence (for ①②③ overlay!)
    score: float
    can_clear_all: bool
    elapsed_ms: float
    used_native: bool
    reason: str = ""


def _load_native_lib() -> Optional[ctypes.CDLL]:
    here = os.path.dirname(os.path.abspath(__file__))
    filename = "match3_solver.dll" if platform.system() == "Windows" else "libmatch3_solver.so"
    path = os.path.join(here, filename)
    if not os.path.exists(path):
        return None
    try:
        lib = ctypes.CDLL(path)
        lib.solve_match3.argtypes = [
            ctypes.c_int,                     # num_cards
            ctypes.POINTER(ctypes.c_int),     # card_types
            ctypes.POINTER(ctypes.c_int),     # card_zones
            ctypes.POINTER(ctypes.c_float),   # card_depth_bonus
            ctypes.POINTER(ctypes.c_int),     # blocker_offsets
            ctypes.POINTER(ctypes.c_int),     # blocker_ids
            ctypes.c_int,                     # tray_len
            ctypes.POINTER(ctypes.c_int),     # tray_types
            ctypes.c_int,                     # props_mask
            ctypes.c_int,                     # max_depth
            ctypes.c_int,                     # beam_width
            ctypes.c_int,                     # time_limit_ms
            ctypes.POINTER(ctypes.c_int),     # out_plan_cards
            ctypes.POINTER(ctypes.c_int),     # out_plan_len
            ctypes.POINTER(ctypes.c_float),   # out_score
            ctypes.POINTER(ctypes.c_int),     # out_can_clear_all
        ]
        lib.solve_match3.restype = ctypes.c_int
        return lib
    except OSError:
        return None


_NATIVE_LIB = _load_native_lib()


def _fallback_solve(
    cards: Sequence[CardNode],
    tray_types: Sequence[int],
    props: PropAvailability,
) -> Match3Decision:
    """Lightweight Python fallback if native library isn't present."""
    t0 = time.perf_counter()
    tray_cnt = {}
    for t in tray_types:
        if t > 0:
            tray_cnt[t] = tray_cnt.get(t, 0) + 1
    tray_size = len(tray_types)

    clickable = [c for c in cards if c.clickable and c.type_id > 0]
    if not clickable or tray_size >= TRAY_CAP:
        if props.move_out and tray_size >= 3:
            return Match3Decision(SolverActionKind.PROP_MOVE_OUT, None, [], -200.0, False, 0.1, False, "卡槽紧急，使用移出")
        if props.shuffle:
            return Match3Decision(SolverActionKind.PROP_SHUFFLE, None, [], -250.0, False, 0.1, False, "无路可走，使用洗牌")
        return Match3Decision(SolverActionKind.DEAD_END, None, [], -1e9, False, 0.1, False, "死局")

    # 1. Instant 3-match
    for c in clickable:
        if tray_cnt.get(c.type_id, 0) == 2:
            return Match3Decision(
                SolverActionKind.CLICK_CARD, c.card_id, [c.card_id], 500.0, False,
                (time.perf_counter() - t0) * 1000.0, False, "立即三连消除",
            )
    if tray_size >= TRAY_CAP - 1:
        if props.move_out:
            return Match3Decision(SolverActionKind.PROP_MOVE_OUT, None, [], -200.0, False, 0.1, False, "卡槽 6/7 无三连，触发移出")
        if props.shuffle:
            return Match3Decision(SolverActionKind.PROP_SHUFFLE, None, [], -250.0, False, 0.1, False, "卡槽 6/7 无三连，触发洗牌")
        if props.undo:
            return Match3Decision(SolverActionKind.PROP_UNDO, None, [], -300.0, False, 0.1, False, "卡槽 6/7，触发撤回")
        return Match3Decision(SolverActionKind.DEAD_END, None, [], -1e9, False, 0.1, False, "死局")

    # 2. Best heuristic click
    best = max(
        clickable,
        key=lambda c: (
            tray_cnt.get(c.type_id, 0) * 50.0
            + c.depth_bonus * 20.0
            - (15.0 if c.zone in (CardZone.BLIND_LEFT, CardZone.BLIND_RIGHT) else 0.0)
        ),
    )
    return Match3Decision(
        SolverActionKind.CLICK_CARD, best.card_id, [best.card_id], 0.0, False,
        (time.perf_counter() - t0) * 1000.0, False, "启发式选牌",
    )


def decide_next_action(
    cards: Sequence[CardNode],
    tray_types: Sequence[int],
    props: Optional[PropAvailability] = None,
    max_depth: int = 10,
    beam_width: int = 450,
    time_limit_ms: int = 35,
) -> Match3Decision:
    """
    Choose the optimal next action (card click or power-up) for the current
    visible state of '羊了个羊'.
    """
    if props is None:
        props = PropAvailability()

    if len(cards) == 0:
        return Match3Decision(
            SolverActionKind.DEAD_END, None, [], 0.0, True, 0.0, _NATIVE_LIB is not None, "牌面已清空"
        )

    if _NATIVE_LIB is None:
        return _fallback_solve(cards, tray_types, props)

    t0 = time.perf_counter()

    # Map arbitrary card_id -> compact index 0..N-1 (cap 256 by prioritizing clickable + top layers)
    ordered = list(cards)
    if len(ordered) > 256:
        ordered.sort(key=lambda c: (not c.clickable, -c.depth_bonus))
        ordered = ordered[:256]

    n = len(ordered)
    id_to_idx = {c.card_id: idx for idx, c in enumerate(ordered)}

    # Compress type_ids into 1..63 (preserving 0 = unknown)
    c_types = np.zeros(n, dtype=np.int32)
    c_zones = np.zeros(n, dtype=np.int32)
    c_depth = np.zeros(n, dtype=np.float32)

    type_map = {}
    next_tid = 1
    for t in tray_types:
        if t > 0 and t not in type_map and next_tid < 64:
            type_map[t] = next_tid
            next_tid += 1
    for i, c in enumerate(ordered):
        if c.type_id > 0:
            if c.type_id not in type_map and next_tid < 64:
                type_map[c.type_id] = next_tid
                next_tid += 1
            c_types[i] = type_map.get(c.type_id, 0)
        else:
            c_types[i] = 0
        c_zones[i] = int(c.zone)
        c_depth[i] = float(c.depth_bonus)

    # Build CSR blocker list
    offsets = np.zeros(n + 1, dtype=np.int32)
    b_list: List[int] = []
    for i, c in enumerate(ordered):
        for bid in c.blockers:
            bidx = id_to_idx.get(bid)
            if bidx is not None and bidx != i:
                b_list.append(bidx)
        offsets[i + 1] = len(b_list)
    b_arr = np.array(b_list, dtype=np.int32) if b_list else np.zeros(1, dtype=np.int32)

    tray_arr = np.array([type_map.get(t, 0) for t in tray_types[:TRAY_CAP]], dtype=np.int32)
    if tray_arr.size == 0:
        tray_arr = np.zeros(1, dtype=np.int32)

    out_plan = (ctypes.c_int * MAX_PLAN)()
    out_plan_len = ctypes.c_int(0)
    out_score = ctypes.c_float(0.0)
    out_clear_all = ctypes.c_int(0)

    act = _NATIVE_LIB.solve_match3(
        n,
        c_types.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        c_zones.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        c_depth.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        b_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        min(len(tray_types), TRAY_CAP),
        tray_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        props.to_mask(),
        int(max_depth),
        int(beam_width),
        int(time_limit_ms),
        out_plan,
        ctypes.byref(out_plan_len),
        ctypes.byref(out_score),
        ctypes.byref(out_clear_all),
    )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    can_clear = bool(out_clear_all.value)
    score = float(out_score.value)

    if act >= 0 and act < n:
        plan_ids = [ordered[int(out_plan[k])].card_id for k in range(out_plan_len.value) if 0 <= out_plan[k] < n]
        target_id = ordered[act].card_id
        if not plan_ids:
            plan_ids = [target_id]
        reason = "已锁定必胜清场序列!" if can_clear else f"前瞻 {len(plan_ids)} 步最优解"
        return Match3Decision(
            action_kind=SolverActionKind.CLICK_CARD,
            target_card_id=target_id,
            plan_card_ids=plan_ids,
            score=score,
            can_clear_all=can_clear,
            elapsed_ms=elapsed_ms,
            used_native=True,
            reason=reason,
        )

    if act == int(SolverActionKind.PROP_MOVE_OUT):
        return Match3Decision(
            SolverActionKind.PROP_MOVE_OUT, None, [], score, False, elapsed_ms, True,
            "卡槽告急无三连 → 策略触发【移出 3 张】",
        )
    if act == int(SolverActionKind.PROP_SHUFFLE):
        return Match3Decision(
            SolverActionKind.PROP_SHUFFLE, None, [], score, False, elapsed_ms, True,
            "盘面僵局 → 策略触发【洗牌打乱】",
        )
    if act == int(SolverActionKind.PROP_UNDO):
        return Match3Decision(
            SolverActionKind.PROP_UNDO, None, [], score, False, elapsed_ms, True,
            "险境保命 → 策略触发【撤回】",
        )

    return Match3Decision(
        SolverActionKind.DEAD_END, None, [], score, False, elapsed_ms, True, "当前无合法解"
    )
