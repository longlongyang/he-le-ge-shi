"""
Faithful multi-layer '羊了个羊' Match-3 simulator, strict fog-of-war observer,
and realistic frame renderer for offline benchmarking & CV testing.

Game mechanics modeled accurately:
  - Overlapping layered main pile (half-cell staggered pyramid layers)
  - Left & right blind reserve stacks (stacked sequentially, only top card clickable)
  - 7-slot bottom tray (3 identical icons auto-eliminate; 7/7 = loss)
  - 3 classic power-ups (1 use each per round):
      * Move Out (移出): moves leftmost 3 tray cards to clickable buffer shelf
      * Undo (撤回): returns last clicked card back to its original board position
      * Shuffle (洗牌): randomly permutes icons of all remaining board cards
  - Victory: ALL cards eliminated (0 on board, 0 in tray)!
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .solver import (
    CardNode,
    CardZone,
    PropAvailability,
    SolverActionKind,
    TRAY_CAP,
)

# 14 distinct classic '羊了个羊' icon styles (name, primary BGR, secondary BGR, shape)
ICON_PALETTE = [
    ("胡萝卜", (30, 125, 245), (50, 185, 65), "carrot"),
    ("玉米", (35, 215, 245), (70, 170, 55), "corn"),
    ("青草", (55, 175, 65), (90, 215, 95), "grass"),
    ("毛线球", (180, 90, 235), (225, 165, 250), "yarn"),
    ("火焰", (35, 70, 235), (45, 190, 250), "fire"),
    ("水桶", (225, 155, 50), (180, 110, 30), "bucket"),
    ("铃铛", (40, 195, 235), (30, 130, 180), "bell"),
    ("树桩", (55, 95, 150), (95, 145, 195), "stump"),
    ("白菜", (120, 205, 115), (210, 240, 200), "cabbage"),
    ("奶瓶", (240, 220, 185), (215, 145, 65), "milk"),
    ("手套", (110, 110, 230), (190, 190, 245), "glove"),
    ("刷子", (65, 165, 225), (145, 90, 60), "brush"),
    ("剪刀", (150, 140, 145), (55, 70, 220), "scissors"),
    ("毛球", (220, 220, 235), (120, 125, 145), "wool"),
]


@dataclass
class SimCard:
    card_id: int
    type_id: int          # 1..num_types
    x: float              # grid units (card width = 1.0, card height = 1.0)
    y: float
    layer: int            # z-order (higher = on top)
    zone: CardZone
    alive: bool = True


class YangLeGeYangGame:
    """Exact '羊了个羊' multi-layer 3-match puzzle instance."""

    def __init__(self, cards: List[SimCard], seed: int = 42):
        self.cards: List[SimCard] = cards
        self.id_map: Dict[int, SimCard] = {c.card_id: c for c in cards}
        self.tray: List[Tuple[int, int]] = []  # list of (card_id, type_id) in arrival order
        self.props = PropAvailability(move_out=True, undo=True, shuffle=True)
        self.history: List[Tuple[int, int]] = []  # stack of (card_id, type_id) for Undo
        self.rng = random.Random(seed)
        self.clicks = 0
        self.props_used = 0
        self.buffer_stack_count = 0

    @classmethod
    def generate(
        cls,
        difficulty: str = "level2_hard",
        seed: int = 42,
    ) -> "YangLeGeYangGame":
        """
        Generate a solvable-parity layered '羊了个羊' board (count of every icon type divisible by 3).

        Difficulties:
          - 'level1':      18 cards, 3 types, 2 layers (tutorial)
          - 'medium':      90 cards, 10 types, 5 layers + 2 blind stacks of 6
          - 'level2_hard': 144 cards, 12 types, 7 overlapping pyramid layers + 2 blind stacks of 10
          - 'hell':        180 cards, 14 types, 9 overlapping pyramid layers + 2 blind stacks of 12
          - 'level2_villa': 186 cards, 14 types, 11-layer deep central villa + 2x14 blind stacks + 18 shallow bottom resource cards (true daily Level 2!)
        """
        rng = random.Random(seed)
        positions: List[Tuple[float, float, int, CardZone]] = []

        if difficulty == "level1":
            num_types = 3
            for layer in range(2):
                for r in range(3):
                    for c in range(3):
                        positions.append((2.0 + c * 1.08, 1.8 + r * 1.08, layer, CardZone.MAIN))
        elif difficulty == "level2_villa":
            # Authentic daily Level 2 ("大别墅"):
            #   - 2 tall side blind stacks (12 cards each = 24) -> initial Resource Zone, dynamically promoted mid-late game
            #   - 12 flat non-overlapping outer/bottom shallow resource cards -> initial Resource Zone (virtual extra tray!)
            #   - 150-card 8-layer staggered central overlapping villa -> initial Clear Zone (待消区)
            num_types = 14
            # 1) Left & right tall blind stacks (12 cards each = 24)
            for k in range(12):
                positions.append((0.25 + k * 0.04, 6.40, k, CardZone.BLIND_LEFT))
                positions.append((5.75 - k * 0.04, 6.40, k, CardZone.BLIND_RIGHT))
            # 2) Shallow flat resource ring (12 non-overlapping layer-0 cards sitting on open grass -> SHALLOW_RES!)
            for c_i in range(4):
                positions.append((1.48 + c_i * 1.00, 6.40, 0, CardZone.MAIN))
                positions.append((1.48 + c_i * 1.00, 5.42, 0, CardZone.MAIN))
            for r_i in range(2):
                positions.append((0.25, 5.20 - r_i * 1.02, 0, CardZone.MAIN))
                positions.append((5.75, 5.20 - r_i * 1.02, 0, CardZone.MAIN))
            # 3) Deep 8-layer staggered central villa (150 cards, spacing >= 0.96 -> ~18-22 clickable MAIN cards!)
            target_total = 186
            layer_idx = 0
            while len(positions) < target_total:
                offset = 0.5 if (layer_idx % 2 == 1) else 0.0
                cand = []
                for r in range(5):
                    for c in range(5):
                        gx = 1.18 + c * 0.95 + offset * 0.48
                        gy = 0.25 + r * 0.95 + offset * 0.48
                        if gx <= 4.78 and gy <= 4.45:
                            cand.append((gx, gy))
                rng.shuffle(cand)
                cap = 22 if layer_idx < 4 else (18 if layer_idx < 7 else 14)
                take = min(len(cand), target_total - len(positions), cap)
                for gx, gy in cand[:take]:
                    positions.append((gx, gy, layer_idx, CardZone.MAIN))
                layer_idx += 1
        else:
            if difficulty == "medium":
                num_types, n_layers, blind_each, target_total = 10, 5, 6, 90
            elif difficulty == "hell":
                num_types, n_layers, blind_each, target_total = 14, 9, 12, 180
            else:
                num_types, n_layers, blind_each, target_total = 12, 7, 10, 144

            # Left and right blind reserve stacks (slightly staggered so stack height is visible)
            for k in range(blind_each):
                positions.append((0.35 + k * 0.06, 6.25, k, CardZone.BLIND_LEFT))
                positions.append((5.65 - k * 0.06, 6.25, k, CardZone.BLIND_RIGHT))

            main_need = target_total - len(positions)
            # Layered staggered pyramid in center (x in [0.5..5.5], y in [0.4..5.4])
            layer_idx = 0
            while len(positions) < target_total:
                offset = 0.5 if (layer_idx % 2 == 1) else 0.0
                # Shrink slightly on upper layers to create classic pyramid stacks
                shrink = 1 if (layer_idx >= n_layers - 2) else 0
                cand = []
                for r in range(shrink, 5 - shrink):
                    for c in range(shrink, 6 - shrink):
                        gx = 0.55 + c * 1.0 + offset * 0.55
                        gy = 0.45 + r * 1.0 + offset * 0.45
                        if gx <= 5.65 and gy <= 5.25:
                            cand.append((gx, gy))
                rng.shuffle(cand)
                take = min(len(cand), target_total - len(positions), max(10, main_need // max(1, n_layers) + 3))
                for gx, gy in cand[:take]:
                    positions.append((gx, gy, layer_idx, CardZone.MAIN))
                layer_idx += 1

        # Ensure total count is a multiple of 3
        rem = len(positions) % 3
        if rem:
            positions = positions[:-rem]
        total = len(positions)
        triples = total // 3

        # Build balanced type pool (every type appears a multiple of 3 times!)
        types_pool: List[int] = []
        for i in range(triples):
            t = (i % num_types) + 1
            types_pool.extend([t, t, t])
        rng.shuffle(types_pool)

        cards = [
            SimCard(
                card_id=idx,
                type_id=types_pool[idx],
                x=pos[0],
                y=pos[1],
                layer=pos[2],
                zone=pos[3],
                alive=True,
            )
            for idx, pos in enumerate(positions)
        ]
        return cls(cards, seed=seed + 10007)

    @staticmethod
    def _overlaps(a: SimCard, b: SimCard) -> bool:
        """Two cards overlap if their bounding boxes intersect by > 12% on both axes."""
        if a.zone != b.zone and not (a.zone == CardZone.MAIN and b.zone == CardZone.MAIN):
            return False
        return abs(a.x - b.x) < 0.88 and abs(a.y - b.y) < 0.88

    def get_blockers_map(self) -> Dict[int, List[int]]:
        alive = [c for c in self.cards if c.alive]
        blockers: Dict[int, List[int]] = {c.card_id: [] for c in alive}
        for i, upper in enumerate(alive):
            for j, lower in enumerate(alive):
                if i == j:
                    continue
                if upper.layer > lower.layer and self._overlaps(upper, lower):
                    blockers[lower.card_id].append(upper.card_id)
                elif upper.layer == lower.layer and upper.card_id > lower.card_id and self._overlaps(upper, lower):
                    blockers[lower.card_id].append(upper.card_id)
        return blockers

    def is_won(self) -> bool:
        return all(not c.alive for c in self.cards) and len(self.tray) == 0

    def is_lost(self) -> bool:
        return len(self.tray) >= TRAY_CAP

    def remaining_count(self) -> int:
        return sum(1 for c in self.cards if c.alive)

    def click_card(self, card_id: int) -> bool:
        if self.is_lost() or self.is_won():
            return False
        card = self.id_map.get(card_id)
        if card is None or not card.alive:
            return False
        bmap = self.get_blockers_map()
        if bmap.get(card_id):
            return False  # blocked!

        card.alive = False
        self.clicks += 1

        # Insert grouped next to existing matching cards (authentic '羊了个羊' tray behavior)
        insert_pos = len(self.tray)
        for idx, (_cid, tid) in enumerate(self.tray):
            if tid == card.type_id:
                insert_pos = idx + 1
        self.tray.insert(insert_pos, (card.card_id, card.type_id))
        self.history.append((card.card_id, card.type_id))

        # Check 3-match clear
        matching_idxs = [i for i, (_cid, tid) in enumerate(self.tray) if tid == card.type_id]
        if len(matching_idxs) >= 3:
            # Remove those 3 from tray (cannot undo a completed 3-match!)
            removed_ids = {self.tray[i][0] for i in matching_idxs[:3]}
            self.tray = [item for i, item in enumerate(self.tray) if i not in set(matching_idxs[:3])]
            self.history = [h for h in self.history if h[0] not in removed_ids]
        return True

    def use_move_out(self) -> bool:
        if not self.props.move_out or len(self.tray) == 0:
            return False
        self.props.move_out = False
        self.props_used += 1
        take = min(3, len(self.tray))
        moved = self.tray[:take]
        self.tray = self.tray[take:]
        moved_ids = {cid for cid, _ in moved}
        self.history = [h for h in self.history if h[0] not in moved_ids]

        self.buffer_stack_count += 1
        for slot_i, (cid, _tid) in enumerate(moved):
            card = self.id_map[cid]
            card.alive = True
            card.zone = CardZone.BUFFER
            card.x = 1.9 + slot_i * 1.15
            card.y = 6.25
            card.layer = 100 + self.buffer_stack_count
        return True

    def use_undo(self) -> bool:
        if not self.props.undo or not self.history:
            return False
        # Can only undo the most recent card if it's still in tray
        last_cid, _ = self.history.pop()
        tray_idx = next((i for i, (cid, _) in enumerate(self.tray) if cid == last_cid), None)
        if tray_idx is None:
            return False
        self.props.undo = False
        self.props_used += 1
        self.tray.pop(tray_idx)
        self.id_map[last_cid].alive = True
        return True

    def use_shuffle(self) -> bool:
        if not self.props.shuffle:
            return False
        alive = [c for c in self.cards if c.alive]
        if len(alive) < 2:
            return False
        self.props.shuffle = False
        self.props_used += 1
        types = [c.type_id for c in alive]
        self.rng.shuffle(types)
        for c, t in zip(alive, types):
            c.type_id = t
        return True

    def observe_fog_of_war(self, allow_peek_next_layer: bool = True) -> Tuple[List[CardNode], List[int]]:
        """
        Strict partial-information observation matching what a pure visual screen-reader sees:
          - Every clickable (bright) card: exact type_id known!
          - Blocked cards directly underneath bright cards (depth 1):
              * If >= 45% visible area (not fully eclipsed): type_id visible (peek!), else type_id = 0 (unknown)!
          - Deeply buried cards (blocked by blocked cards): COMPLETELY HIDDEN!
        """
        bmap = self.get_blockers_map()
        alive = [c for c in self.cards if c.alive]
        clickable_ids = {c.card_id for c in alive if len(bmap[c.card_id]) == 0}

        # Count how many hidden/alive cards sit directly beneath each clickable card (observable stack height!)
        under_count: Dict[int, int] = {c.card_id: 0 for c in alive}
        for c in alive:
            for bid in bmap[c.card_id]:
                under_count[bid] = under_count.get(bid, 0) + 1

        # Observable stack height of left/right blind stacks (players can see the card-edge stripes!)
        blind_l_rem = sum(1 for c in alive if c.zone == CardZone.BLIND_LEFT)
        blind_r_rem = sum(1 for c in alive if c.zone == CardZone.BLIND_RIGHT)
        main_clickable = [c for c in alive if c.card_id in clickable_ids and c.zone == CardZone.MAIN]
        deep_main_clickable = [c for c in main_clickable if under_count.get(c.card_id, 0) > 0 or c.layer >= 2]
        max_main_layer = max((c.layer for c in main_clickable), default=0)

        # Dynamic Role Switching ("待消区 vs 资源区" 动态变换!):
        # - Early game (deep central towers tall): blind stacks & flat layer-0 cards stay in 资源区 (conserved!).
        # - Mid-late game (central tower shrinks down while a blind stack is still tall):
        #   dynamically PROMOTE tall blind stack(s) into 待消区 (MAIN) so they chip down in parallel
        #   (preventing a fatal endgame where only two narrow blind chimneys remain!),
        #   while flattened main cards dynamically DEMOTE to 资源区 (SHALLOW_RES)!
        promote_blind_l = (
            blind_l_rem >= 4
            and (
                max_main_layer <= 2
                or len(deep_main_clickable) <= 5
                or (max_main_layer <= 4 and blind_l_rem >= max_main_layer + 5)
            )
        )
        promote_blind_r = (
            blind_r_rem >= 4
            and (
                max_main_layer <= 2
                or len(deep_main_clickable) <= 5
                or (max_main_layer <= 4 and blind_r_rem >= max_main_layer + 5)
            )
        )

        nodes: List[CardNode] = []
        included_ids = set()

        # 1. All clickable bright cards with dynamic Clear-Zone vs Resource-Zone assignment
        for c in alive:
            if c.card_id in clickable_ids:
                included_ids.add(c.card_id)
                uc = under_count.get(c.card_id, 0)

                if c.zone == CardZone.BUFFER:
                    eff_zone = CardZone.BUFFER
                    depth_b = 0.0
                elif c.zone == CardZone.BLIND_LEFT:
                    eff_zone = CardZone.MAIN if promote_blind_l else CardZone.BLIND_LEFT
                    depth_b = min(3.2, 1.0 + 0.18 * blind_l_rem) if promote_blind_l else 0.0
                elif c.zone == CardZone.BLIND_RIGHT:
                    eff_zone = CardZone.MAIN if promote_blind_r else CardZone.BLIND_RIGHT
                    depth_b = min(3.2, 1.0 + 0.18 * blind_r_rem) if promote_blind_r else 0.0
                else:
                    # MAIN card: if sitting completely flat (layer == 0 & uc == 0) while deep towers exist -> SHALLOW_RES!
                    if uc == 0 and c.layer == 0 and (max_main_layer >= 2 or promote_blind_l or promote_blind_r):
                        eff_zone = CardZone.SHALLOW_RES
                        depth_b = 0.0
                    elif uc == 0 and c.layer <= 1 and max_main_layer >= 4:
                        eff_zone = CardZone.SHALLOW_RES
                        depth_b = 0.0
                    else:
                        eff_zone = CardZone.MAIN
                        center_dist = math.hypot(c.x - 3.0, c.y - 2.6)
                        depth_b = min(3.8, max(0.0, 1.6 - 0.25 * center_dist) + 0.70 * min(3, uc) + 0.18 * c.layer)

                nodes.append(
                    CardNode(
                        card_id=c.card_id,
                        type_id=c.type_id,
                        zone=eff_zone,
                        depth_bonus=depth_b,
                        blockers=[],
                        clickable=True,
                    )
                )

        # 2. 1-layer-down blocked cards (blocked ONLY by clickable bright cards)
        for c in alive:
            if c.card_id in included_ids:
                continue
            blks = bmap[c.card_id]
            if blks and all(b in clickable_ids for b in blks):
                # Estimate visible un-occluded fraction on a 5x5 sub-grid
                vis_pts = 0
                for dy in (0.15, 0.35, 0.50, 0.65, 0.85):
                    for dx in (0.15, 0.35, 0.50, 0.65, 0.85):
                        px, py = c.x + dx, c.y + dy
                        covered = False
                        for b in blks:
                            bc = self.id_map[b]
                            if bc.x <= px <= bc.x + 1.0 and bc.y <= py <= bc.y + 1.0:
                                covered = True
                                break
                        if not covered:
                            vis_pts += 1
                vis_frac = vis_pts / 25.0
                # Center icon is visible iff enough area is uncovered and card is NOT in blind stack
                known_type = (
                    c.type_id
                    if (allow_peek_next_layer and c.zone == CardZone.MAIN and vis_frac >= 0.44)
                    else 0
                )
                included_ids.add(c.card_id)
                nodes.append(
                    CardNode(
                        card_id=c.card_id,
                        type_id=known_type,
                        zone=c.zone,
                        depth_bonus=0.6 if c.zone == CardZone.MAIN else 0.0,
                        blockers=list(blks),
                        clickable=False,
                    )
                )

        tray_types = [tid for _, tid in self.tray]
        return nodes, tray_types

    def render_frame(self, width: int = 450, height: int = 860) -> Tuple[np.ndarray, dict]:
        """
        Render a realistic PC WeChat '羊了个羊' BGR frame for visual inspection & CV verification.
        Returns (img_bgr, ground_truth_metadata).
        """
        # Grassy light-green background (#C3FE8B -> BGR ~ (139, 245, 190))
        img = np.full((height, width, 3), (138, 232, 182), dtype=np.uint8)
        rng_bg = np.random.default_rng(123)
        for _ in range(45):
            gx = int(rng_bg.integers(15, width - 15))
            gy = int(rng_bg.integers(50, height - 180))
            cv2.line(img, (gx, gy), (gx - 4, gy - 9), (92, 198, 128), 2)
            cv2.line(img, (gx, gy), (gx + 4, gy - 8), (92, 198, 128), 2)

        # Layout constants matching PC WeChat portrait proportions
        tray_w = int(width * 0.88)
        tray_x = (width - tray_w) // 2
        card_w = int(tray_w / 7.25)
        card_h = int(round(card_w * 1.12))
        tray_h = int(card_h * 1.24)
        tray_y = int(height * 0.745)

        # Draw wooden 7-slot tray
        cv2.rectangle(img, (tray_x - 6, tray_y - 6), (tray_x + tray_w + 6, tray_y + tray_h + 6), (48, 86, 138), -1)
        cv2.rectangle(img, (tray_x, tray_y), (tray_x + tray_w, tray_y + tray_h), (72, 118, 178), -1)
        cv2.rectangle(img, (tray_x - 6, tray_y - 6), (tray_x + tray_w + 6, tray_y + tray_h + 6), (34, 58, 95), 3)

        # Draw 3 blue power-up buttons below tray
        prop_y = tray_y + tray_h + int(height * 0.048)
        prop_w = int(width * 0.22)
        prop_h = int(height * 0.068)
        prop_centers = {}
        prop_defs = [
            ("move_out", int(width * 0.20), self.props.move_out),
            ("undo", int(width * 0.50), self.props.undo),
            ("shuffle", int(width * 0.80), self.props.shuffle),
        ]
        for pname, cx, avail in prop_defs:
            prop_centers[pname] = (cx, prop_y + prop_h // 2)
            col = (235, 165, 45) if avail else (140, 145, 150)
            cv2.rectangle(
                img,
                (cx - prop_w // 2, prop_y),
                (cx + prop_w // 2, prop_y + prop_h),
                col,
                -1,
            )
            cv2.rectangle(
                img,
                (cx - prop_w // 2, prop_y),
                (cx + prop_w // 2, prop_y + prop_h),
                (165, 105, 25) if avail else (95, 95, 100),
                2,
            )

        # Map grid coords (x in [0..6.7], y in [0..7.3]) to playfield pixels
        origin_x = int(width * 0.065)
        origin_y = int(height * 0.11)
        step_x = card_w * 1.03
        step_y = card_h * 0.98

        bmap = self.get_blockers_map()
        alive_sorted = sorted([c for c in self.cards if c.alive], key=lambda c: (c.layer, c.card_id))

        gt_cards = []
        for c in alive_sorted:
            px = int(round(origin_x + c.x * step_x))
            py = int(round(origin_y + c.y * step_y))
            is_bright = len(bmap[c.card_id]) == 0
            self._draw_card(img, px, py, card_w, card_h, c.type_id, bright=is_bright)
            gt_cards.append({
                "card_id": c.card_id,
                "type_id": c.type_id,
                "rect": (px, py, card_w, card_h),
                "clickable": is_bright,
                "zone": c.zone,
            })

        # Draw cards currently sitting in 7-slot tray
        slot_step = tray_w / 7.0
        for s_idx, (_cid, tid) in enumerate(self.tray[:TRAY_CAP]):
            sx = int(round(tray_x + s_idx * slot_step + (slot_step - card_w) * 0.5))
            sy = int(round(tray_y + (tray_h - card_h) * 0.5))
            self._draw_card(img, sx, sy, card_w, card_h, tid, bright=True)

        meta = {
            "tray_rect": (tray_x, tray_y, tray_w, tray_h),
            "card_size": (card_w, card_h),
            "prop_centers": prop_centers,
            "cards": gt_cards,
            "tray_types": [tid for _, tid in self.tray],
        }
        return img, meta

    @staticmethod
    def _draw_card(img: np.ndarray, x: int, y: int, w: int, h: int, type_id: int, bright: bool) -> None:
        H, W = img.shape[:2]
        if x < 0 or y < 0 or x + w >= W or y + h >= H:
            return
        lip_h = max(4, int(h * 0.12))
        face_h = h - lip_h

        # Create local card patch so darkening multiplies cleanly
        patch = np.zeros((h, w, 3), dtype=np.uint8)
        # Green 3D bottom lip
        patch[:, :] = (56, 152, 74)
        # Cream-white card face
        patch[:face_h, :] = (232, 248, 242)
        # Crisp dark border
        cv2.rectangle(patch, (0, 0), (w - 1, h - 1), (45, 80, 42), 2)
        cv2.line(patch, (1, face_h), (w - 2, face_h), (68, 128, 62), 1)

        # Draw distinct centered colorful icon strictly inside inner 60% of face
        _name, col1, col2, shape = ICON_PALETTE[(type_id - 1) % len(ICON_PALETTE)]
        cx = w // 2
        cy = face_h // 2
        r = max(6, int(min(w, face_h) * 0.27))

        if shape == "carrot":
            pts = np.array([[cx, cy + r], [int(cx - r * 0.65), int(cy - r * 0.5)], [int(cx + r * 0.65), int(cy - r * 0.5)]], np.int32)
            cv2.fillPoly(patch, [pts], col1)
            cv2.line(patch, (cx, int(cy - r * 0.5)), (cx - 4, cy - r), col2, 3)
            cv2.line(patch, (cx, int(cy - r * 0.5)), (cx + 4, cy - r), col2, 3)
        elif shape == "corn":
            cv2.ellipse(patch, (cx, cy), (int(r * 0.55), r), 0, 0, 360, col1, -1)
            cv2.ellipse(patch, (cx - int(r * 0.4), cy + int(r * 0.3)), (int(r * 0.35), int(r * 0.6)), -25, 0, 360, col2, -1)
        elif shape == "grass":
            for dx, dy in [(-r * 0.55, -r * 0.7), (0, -r), (r * 0.55, -r * 0.7)]:
                pts = np.array([[cx, int(cy + r * 0.6)], [int(cx + dx - 3), int(cy + dy)], [int(cx + dx + 3), int(cy + dy)]], np.int32)
                cv2.fillPoly(patch, [pts], col1)
            cv2.circle(patch, (cx, cy + int(r * 0.5)), int(r * 0.45), col2, -1)
        elif shape == "yarn":
            cv2.circle(patch, (cx, cy), r, col1, -1)
            cv2.line(patch, (cx - r + 2, cy - 3), (cx + r - 2, cy + 5), col2, 2)
            cv2.line(patch, (cx - r + 3, cy + 5), (cx + r - 3, cy - 4), col2, 2)
        elif shape == "fire":
            pts = np.array([[cx, cy - r], [int(cx + r * 0.8), int(cy + r * 0.4)], [cx, cy + r], [int(cx - r * 0.8), int(cy + r * 0.4)]], np.int32)
            cv2.fillPoly(patch, [pts], col1)
            cv2.circle(patch, (cx, cy + int(r * 0.25)), int(r * 0.45), col2, -1)
        elif shape == "bucket":
            pts = np.array([[int(cx - r * 0.75), int(cy - r * 0.55)], [int(cx + r * 0.75), int(cy - r * 0.55)],
                            [int(cx + r * 0.55), int(cy + r * 0.85)], [int(cx - r * 0.55), int(cy + r * 0.85)]], np.int32)
            cv2.fillPoly(patch, [pts], col1)
            cv2.ellipse(patch, (cx, cy - int(r * 0.55)), (int(r * 0.75), int(r * 0.25)), 0, 0, 360, col2, 2)
        elif shape == "bell":
            cv2.ellipse(patch, (cx, cy + int(r * 0.2)), (int(r * 0.8), r), 0, 180, 360, col1, -1)
            cv2.rectangle(patch, (cx - int(r * 0.85), cy + int(r * 0.15)), (cx + int(r * 0.85), cy + int(r * 0.55)), col1, -1)
            cv2.circle(patch, (cx, cy + int(r * 0.75)), max(3, r // 3), col2, -1)
        elif shape == "stump":
            cv2.rectangle(patch, (cx - int(r * 0.7), cy - int(r * 0.45)), (cx + int(r * 0.7), cy + int(r * 0.8)), col1, -1)
            cv2.ellipse(patch, (cx, cy - int(r * 0.45)), (int(r * 0.7), int(r * 0.35)), 0, 0, 360, col2, -1)
        elif shape == "cabbage":
            cv2.circle(patch, (cx, cy), r, col1, -1)
            cv2.circle(patch, (cx, cy), int(r * 0.55), col2, -1)
            cv2.line(patch, (cx, cy - int(r * 0.5)), (cx, cy + r), (240, 250, 235), 2)
        elif shape == "milk":
            cv2.rectangle(patch, (cx - int(r * 0.55), cy - int(r * 0.2)), (cx + int(r * 0.55), cy + r), col1, -1)
            cv2.rectangle(patch, (cx - int(r * 0.55), cy - int(r * 0.2)), (cx + int(r * 0.55), cy + r), (160, 160, 170), 2)
            cv2.rectangle(patch, (cx - int(r * 0.35), cy - int(r * 0.85)), (cx + int(r * 0.35), cy - int(r * 0.2)), col2, -1)
        elif shape == "glove":
            cv2.circle(patch, (cx, cy + int(r * 0.1)), int(r * 0.78), col1, -1)
            cv2.circle(patch, (cx - int(r * 0.7), cy - int(r * 0.2)), int(r * 0.38), col1, -1)
            cv2.rectangle(patch, (cx - int(r * 0.65), cy + int(r * 0.5)), (cx + int(r * 0.65), cy + int(r * 0.9)), col2, -1)
        elif shape == "brush":
            cv2.rectangle(patch, (cx - int(r * 0.85), cy - int(r * 0.3)), (cx + int(r * 0.85), cy + int(r * 0.25)), col2, -1)
            cv2.rectangle(patch, (cx - int(r * 0.8), cy + int(r * 0.25)), (cx + int(r * 0.8), cy + int(r * 0.85)), col1, -1)
            cv2.rectangle(patch, (cx - int(r * 0.2), cy - r), (cx + int(r * 0.2), cy - int(r * 0.3)), col2, -1)
        elif shape == "scissors":
            cv2.line(patch, (cx - int(r * 0.7), cy - int(r * 0.8)), (cx + int(r * 0.6), cy + int(r * 0.7)), col1, 3)
            cv2.line(patch, (cx + int(r * 0.7), cy - int(r * 0.8)), (cx - int(r * 0.6), cy + int(r * 0.7)), col1, 3)
            cv2.circle(patch, (cx - int(r * 0.55), cy + int(r * 0.65)), int(r * 0.32), col2, 2)
            cv2.circle(patch, (cx + int(r * 0.55), cy + int(r * 0.65)), int(r * 0.32), col2, 2)
        else:  # wool cloud
            for ox, oy in [(-r * 0.4, 0), (r * 0.4, 0), (0, -r * 0.35), (0, r * 0.35)]:
                cv2.circle(patch, (int(cx + ox), int(cy + oy)), int(r * 0.52), col1, -1)
            cv2.circle(patch, (cx, cy), int(r * 0.45), col2, 2)

        if not bright:
            patch = np.clip(patch.astype(np.float32) * 0.54, 0, 255).astype(np.uint8)

        img[y:y+h, x:x+w] = patch
