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
from ylgy_match3.solver import PropAvailability, SolverActionKind, decide_next_action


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
        dec = decide_next_action(nodes, tray, props=props, max_depth=8, beam_width=240, time_limit_ms=12)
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


def main():
    print("=== 《羊了个羊》 Fog-of-War AI Solver Benchmark (match3_solver.dll) ===", flush=True)
    bench_level("level1", 10)
    bench_level("medium", 20)
    bench_level("level2_hard", 20)
    bench_level("hell", 15)


if __name__ == "__main__":
    main()
