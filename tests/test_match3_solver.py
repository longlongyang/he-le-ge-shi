"""
Strict Fog-of-War benchmark for the '羊了个羊' C++17 Match-3 Solver.
Compares Naive Greedy vs C++17 Strategic Lookahead Solver (with auto power-ups)
across Level 1, Medium, Level 2 Hard, and Hell multi-layer puzzles.
"""
import os
import sys
import time
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from ylgy_match3.simulator import YangLeGeYangGame
from ylgy_match3.solver import CardNode, CardZone, PropAvailability, SolverActionKind, decide_next_action


def play_greedy(game: YangLeGeYangGame, use_props: bool = True) -> tuple:
    """Baseline human/greedy player: take immediate 3-match, else pair, else first clickable."""
    while not game.is_won() and not game.is_lost():
        nodes, tray = game.observe_fog_of_war()
        clickable = [n for n in nodes if n.clickable and n.type_id > 0]
        if not clickable:
            break
        tc = {}
        for t in tray:
            tc[t] = tc.get(t, 0) + 1
        # 1) instant triple
        pick = next((c for c in clickable if tc.get(c.type_id, 0) == 2), None)
        if pick is None and len(tray) >= 6 and use_props:
            if game.props.move_out:
                game.use_move_out()
                continue
            if game.props.shuffle:
                game.use_shuffle()
                continue
        if pick is None:
            # 2) instant triple among clickable
            cc = {}
            for c in clickable:
                cc[c.type_id] = cc.get(c.type_id, 0) + 1
            pick = next((c for c in clickable if cc.get(c.type_id, 0) + tc.get(c.type_id, 0) >= 3), None)
        if pick is None:
            pick = next((c for c in clickable if tc.get(c.type_id, 0) == 1), clickable[0])
        if not game.click_card(pick.card_id):
            break
    total = len(game.cards)
    cleared = total - game.remaining_count() - len(game.tray)
    return game.is_won(), cleared / float(total)


def play_ai(game: YangLeGeYangGame, use_props: bool = True) -> tuple:
    """Run our C++17 solver step-by-step under strict fog-of-war."""
    step_times = []
    max_steps = len(game.cards) + 30
    for _ in range(max_steps):
        if game.is_won() or game.is_lost():
            break
        nodes, tray = game.observe_fog_of_war()
        props = game.props if use_props else PropAvailability(False, False, False)
        dec = decide_next_action(nodes, tray, props=props, max_depth=10, beam_width=320, time_limit_ms=35)
        step_times.append(dec.elapsed_ms)

        if dec.action_kind == SolverActionKind.CLICK_CARD and dec.target_card_id is not None:
            if not game.click_card(dec.target_card_id):
                break
        elif dec.action_kind == SolverActionKind.PROP_MOVE_OUT:
            if not game.use_move_out():
                break
        elif dec.action_kind == SolverActionKind.PROP_SHUFFLE:
            if not game.use_shuffle():
                break
        elif dec.action_kind == SolverActionKind.PROP_UNDO:
            if not game.use_undo():
                break
        else:
            break

    total = len(game.cards)
    cleared = total - game.remaining_count() - len(game.tray)
    avg_ms = float(np.mean(step_times)) if step_times else 0.0
    return game.is_won(), cleared / float(total), game.props_used, avg_ms


def bench_level(difficulty: str, n_games: int):
    g_wins, g_pcts = 0, []
    ai_wins, ai_pcts, ai_props, ai_ms = 0, [], [], []

    for i in range(n_games):
        seed = 202600 + i * 17
        gw, gp = play_greedy(YangLeGeYangGame.generate(difficulty, seed=seed), use_props=True)
        g_wins += int(gw)
        g_pcts.append(gp)

        aw, ap, pr, ms = play_ai(YangLeGeYangGame.generate(difficulty, seed=seed), use_props=True)
        ai_wins += int(aw)
        ai_pcts.append(ap)
        ai_props.append(pr)
        ai_ms.append(ms)

    print(
        f"[{difficulty:11s} x{n_games:2d}] "
        f"Greedy: win={g_wins:2d}/{n_games} ({100*g_wins/n_games:5.1f}%) avg_clear={100*np.mean(g_pcts):5.1f}% | "
        f"C++ AI: win={ai_wins:2d}/{n_games} ({100*ai_wins/n_games:5.1f}%) avg_clear={100*np.mean(ai_pcts):5.1f}% "
        f"(avg_props={np.mean(ai_props):.2f}, {np.mean(ai_ms):.2f}ms/step)",
        flush=True,
    )


def test_dynamic_clear_vs_resource_conservation():
    """Verify the 4 core laws of Dynamic '待消区 vs 资源区' strategy."""
    # Law 1: When tray is healthy, strictly prefer pure 待消区 (MAIN) triple over 资源区 triple!
    cards_1 = [
        CardNode(0, 1, CardZone.SHALLOW_RES, 0.0, [], clickable=True),
        CardNode(1, 1, CardZone.SHALLOW_RES, 0.0, [], clickable=True),
        CardNode(2, 1, CardZone.BLIND_LEFT, 0.0, [], clickable=True),
        CardNode(3, 2, CardZone.MAIN, 2.5, [], clickable=True),
        CardNode(4, 2, CardZone.MAIN, 2.5, [], clickable=True),
        CardNode(5, 2, CardZone.MAIN, 2.5, [], clickable=True),
        CardNode(6, 0, CardZone.MAIN, 0.5, [3], clickable=False),  # hidden card underneath MAIN
    ]
    dec1 = decide_next_action(cards_1, [], PropAvailability(), max_depth=6, beam_width=120, time_limit_ms=20)
    assert dec1.action_kind == SolverActionKind.CLICK_CARD
    assert dec1.target_card_id in {3, 4, 5}, f"Expected MAIN card, got {dec1.target_card_id}"

    # Law 2: When completing a tray pair, strictly pick the 待消区 copy over the 资源区 copy!
    cards_2 = [
        CardNode(10, 3, CardZone.SHALLOW_RES, 0.0, [], clickable=True),
        CardNode(11, 3, CardZone.MAIN, 2.2, [], clickable=True),
        CardNode(12, 4, CardZone.MAIN, 1.5, [], clickable=True),
        CardNode(13, 0, CardZone.MAIN, 0.5, [11], clickable=False),
    ]
    dec2 = decide_next_action(cards_2, [3, 3], PropAvailability(), max_depth=6, beam_width=120, time_limit_ms=20)
    assert dec2.action_kind == SolverActionKind.CLICK_CARD
    assert dec2.target_card_id == 11, f"Expected MAIN card 11, got {dec2.target_card_id}"

    # Law 3: Emergency ("万不得已") at 6/7 tray — immediately unlock Resource Zone to survive!
    cards_3 = [
        CardNode(20, 5, CardZone.BLIND_LEFT, 0.0, [], clickable=True),
        CardNode(21, 9, CardZone.MAIN, 3.0, [], clickable=True),
        CardNode(22, 0, CardZone.MAIN, 0.5, [21], clickable=False),
    ]
    dec3 = decide_next_action(
        cards_3, [5, 5, 6, 7, 8, 9], PropAvailability(False, False, False),
        max_depth=6, beam_width=120, time_limit_ms=20,
    )
    assert dec3.action_kind == SolverActionKind.CLICK_CARD
    assert dec3.target_card_id == 20, f"Expected emergency BLIND_LEFT rescue card 20, got {dec3.target_card_id}"

    # Law 4: Endgame (no MAIN cards left) — freely clear remaining Resource cards via Exact Clear-All DFS!
    cards_4 = [
        CardNode(30, 7, CardZone.SHALLOW_RES, 0.0, [], clickable=True),
        CardNode(31, 7, CardZone.BUFFER, 0.0, [], clickable=True),
        CardNode(32, 7, CardZone.BLIND_RIGHT, 0.0, [], clickable=True),
    ]
    dec4 = decide_next_action(cards_4, [], PropAvailability(False, False, False), max_depth=6, beam_width=120, time_limit_ms=20)
    assert dec4.action_kind == SolverActionKind.CLICK_CARD
    assert dec4.can_clear_all is True
    assert set(dec4.plan_card_ids) == {30, 31, 32}
    print("[PASS] Dynamic '待消区 vs 资源区' 4-Law Unit Tests passed!", flush=True)


def main():
    print("=== 《羊了个羊》 Fog-of-War AI Solver Benchmark (match3_solver.dll) ===", flush=True)
    test_dynamic_clear_vs_resource_conservation()
    bench_level("level1", 10)
    bench_level("medium", 20)
    bench_level("level2_hard", 20)
    bench_level("hell", 15)
    bench_level("level2_villa", 20)


if __name__ == "__main__":
    main()
