"""Optimal 101 Okey Playbook Extractor powered by PlannerAgent v2 CRN EV calculations.

Runs N headless rounds with 4 PlannerAgent v2 bots recording every non-trivial
decision and prints a quantitative 101 Okey Optimal Strategy Report.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import time
from typing import Any

from agents.planner_agent import PlannerAgent
from engine import GameConfig, NUM_PLAYERS, Okey101Engine, OpenType


def analyze_strategy(
    num_rounds: int = 150,
    num_scenarios: int = 48,
    katlamali: bool = False,
    team_mode: bool = False,
    seed: int = 100,
) -> None:
    t0 = time.perf_counter()
    config = GameConfig(
        katlamali=katlamali,
        team_mode=team_mode,
    )

    # Aggregators
    discard_rank_unopened: dict[int, int] = defaultdict(int)
    discard_rank_opened: dict[int, int] = defaultdict(int)
    discard_rank_evs: dict[int, list[float]] = defaultdict(list)
    iso_high_ev_costs: list[float] = []
    iso_low_ev_costs: list[float] = []

    pairs_decisions: list[dict[str, Any]] = []
    chase_150_decisions: list[dict[str, Any]] = []
    open_series_immediate = 0
    open_pairs_immediate = 0
    open_pairs_delayed = 0

    draw_take_unopened: list[float] = []
    draw_take_opened: list[float] = []
    draw_declined = 0

    # Round stats
    all_round_scores: list[int] = []
    all_team_scores: list[int] = []
    open_count = 0
    bonus_150_events = 0
    partner_wipe_events = 0
    partner_wipe_saved_pts: list[int] = []
    winner_rounds = 0

    # Joker counterfactual tracking (same hand: spend Joker & open now vs hold & wait 1 turn)
    joker_cf_open_evs: list[float] = []
    joker_cf_wait_evs: list[float] = []

    for r in range(num_rounds):
        agents = [
            PlannerAgent(
                num_scenarios=num_scenarios,
                top_k=10,
                version=2,
                record_decisions=True,
                seed=seed + r * 37 + s,
            )
            for s in range(NUM_PLAYERS)
        ]
        engine = Okey101Engine(config=config)
        engine.reset(seed=seed + r, starting_player=r % NUM_PLAYERS)

        while not engine.done:
            p = engine.current_player
            obs = engine.get_observation(p)
            legal = engine.get_legal_actions()
            act = agents[p].select_action(obs, legal)
            res = engine.step(act)
            if "opening_150_bonus" in res.info:
                bonus_150_events += 1

        assert engine.round_scores is not None
        all_round_scores.extend(engine.round_scores)
        if engine.team_scores is not None:
            all_team_scores.extend(engine.team_scores)
        open_count += sum(1 for ot in engine.open_types if ot != OpenType.NONE)

        if engine.winner is not None:
            winner_rounds += 1
            if team_mode:
                partner = (engine.winner + 2) % NUM_PLAYERS
                saved = engine._base_hand_penalty(partner) * engine.win_flags.win_multiplier
                partner_wipe_events += 1
                partner_wipe_saved_pts.append(saved)

        # Harvest decision logs
        for ag in agents:
            for d in ag.decision_log:
                kind = d["kind"]
                if kind == "discard":
                    rk = d["rank"]
                    if rk >= 1:
                        if d["open_type"] == "none":
                            discard_rank_unopened[rk] += 1
                        else:
                            discard_rank_opened[rk] += 1
                    cands = d.get("all_cands", [])
                    best_ev = d["ev_best"]
                    for c in cands:
                        if c["rank"] >= 1:
                            discard_rank_evs[c["rank"]].append(c["ev"] - best_ev)
                        if c["isolated"] and c["rank"] >= 10:
                            if d["open_type"] != "none" and c["ev"] > best_ev:
                                iso_high_ev_costs.append(c["ev"] - best_ev)
                        elif c["isolated"] and 1 <= c["rank"] <= 4:
                            if d["open_type"] != "none" and c["ev"] > best_ev:
                                iso_low_ev_costs.append(c["ev"] - best_ev)

                elif kind == "pairs_vs_wait":
                    pairs_decisions.append(d)
                    if d["chosen"] == "open_pairs":
                        open_pairs_immediate += 1
                    else:
                        open_pairs_delayed += 1

                elif kind == "chase_150":
                    chase_150_decisions.append(d)

                elif kind == "open_choice":
                    if d["chosen"] == "open_series":
                        open_series_immediate += 1
                        if "joker_cf_ev_open" in d:
                            joker_cf_open_evs.append(d["joker_cf_ev_open"])
                            joker_cf_wait_evs.append(d["joker_cf_ev_wait"])
                    elif d["chosen"] == "open_pairs":
                        open_pairs_immediate += 1

                elif kind == "draw":
                    if d["chosen"] == "take_discard":
                        gain = d["ev_draw"] - d["ev_take"]
                        if d["open_type"] == "none":
                            draw_take_unopened.append(gain)
                        else:
                            draw_take_opened.append(gain)
                    else:
                        draw_declined += 1

    elapsed = time.perf_counter() - t0
    mode_tag = "TAKIMLI (EŞLİ)" if team_mode else "TEKLİ (SOLO)"
    kat_tag = "KATLAMALI" if katlamali else "DÜZ"
    rule_label = f"{mode_tag} {kat_tag} + 150=(-202)"
    print()
    print("=" * 88)
    print(
        f"  101 OKEY OPTIMAL STRATEGY REPORT — {rule_label}\n"
        f"  ({num_rounds} rounds / {num_rounds * 4} player-hands, "
        f"avg_score={sum(all_round_scores)/max(1,len(all_round_scores)):.2f}, "
        f"open_rate={100.0*open_count/(num_rounds*4):.1f}%, "
        f"win_finish={100.0*winner_rounds/max(1,num_rounds):.1f}%, {elapsed:.1f}s)"
    )
    print("=" * 88)

    # 1. Discard Priority by Rank
    print("\n1. DISCARD PRIORITY BY RANK (1-13)")
    print("-" * 84)
    tot_u = max(1, sum(discard_rank_unopened.values()))
    tot_o = max(1, sum(discard_rank_opened.values()))
    print(f"{'Rank':>4} | {'Unopened %':>11} | {'Opened %':>10} | {'Avg ΔEV':>9} | {'Strategy Pattern'}")
    print("-" * 88)
    for rk in range(1, 14):
        pu = 100.0 * discard_rank_unopened[rk] / tot_u
        po = 100.0 * discard_rank_opened[rk] / tot_o
        evs = discard_rank_evs[rk]
        avg_dev = sum(evs) / max(1, len(evs))
        if rk <= 4:
            note = "Dump early when unopened (low 101 contribution); keep low when opened"
        elif rk >= 10:
            note = "Protect early if connected (reaches 101); shed aggressively once opened"
        else:
            note = "High centrality (5-9): dangerous to feed next player"
        print(f"{rk:>4} | {pu:>10.2f}% | {po:>9.2f}% | {avg_dev:>+8.2f} | {note}")
    avg_hi = sum(iso_high_ev_costs) / max(1, len(iso_high_ev_costs))
    avg_lo = sum(iso_low_ev_costs) / max(1, len(iso_low_ev_costs))
    print(
        f"  -> Avg EV penalty of keeping isolated high (10-13) vs low (1-4) when opened: "
        f"+{avg_hi:.2f} pts vs +{avg_lo:.2f} pts"
    )

    # 2. Series vs Pairs Pivot
    print("\n2. SERIES vs PAIRS PIVOT")
    print("-" * 84)
    chose_pairs = [d for d in pairs_decisions if d["chosen"] == "open_pairs"]
    chose_wait = [d for d in pairs_decisions if d["chosen"] == "wait"]
    print(f"  Total Open-Pairs Opportunities Evaluated : {len(pairs_decisions)}")
    print(f"    -> Opened Pairs immediately            : {len(chose_pairs)}")
    print(f"    -> Waited for Series                   : {len(chose_wait)}")
    if chose_pairs:
        avg_dp_p = sum(d["draw_pile_size"] for d in chose_pairs) / len(chose_pairs)
        avg_pc_p = sum(d["pair_count"] for d in chose_pairs) / len(chose_pairs)
        avg_sp_p = sum(d["best_series_pts"] for d in chose_pairs) / len(chose_pairs)
        print(
            f"    [OPEN_PAIRS profile] avg pairs={avg_pc_p:.2f}, "
            f"avg draw_pile={avg_dp_p:.1f}, avg series_pts={avg_sp_p:.1f}"
        )
    if chose_wait:
        avg_dp_w = sum(d["draw_pile_size"] for d in chose_wait) / len(chose_wait)
        avg_pc_w = sum(d["pair_count"] for d in chose_wait) / len(chose_wait)
        avg_sp_w = sum(d["best_series_pts"] for d in chose_wait) / len(chose_wait)
        print(
            f"    [WAIT profile]       avg pairs={avg_pc_w:.2f}, "
            f"avg draw_pile={avg_dp_w:.1f}, avg series_pts={avg_sp_w:.1f}"
        )

    # 3. 150+ Opening Bonus (-202) & Chase-150 Analysis
    print("\n3. 150+ OPENING BONUS (-202) & CHASE-150 ANALYSIS")
    print("-" * 88)
    print(
        f"  150+ Openings Achieved : {bonus_150_events} / {num_rounds * 4} player-hands "
        f"({100.0 * bonus_150_events / max(1, num_rounds * 4):.2f}%)"
    )
    ch_wait = [d for d in chase_150_decisions if d["chosen"] == "wait_for_150"]
    ch_open = [d for d in chase_150_decisions if d["chosen"] == "open_now"]
    print(
        f"  118-149 pt Hands Evaluated (n={len(chase_150_decisions)}): "
        f"Wait for 150 = {len(ch_wait)} ({100.0*len(ch_wait)/max(1,len(chase_150_decisions)):.1f}%) | "
        f"Open Now = {len(ch_open)}"
    )
    if ch_wait:
        avg_pts_w = sum(d["series_pts"] for d in ch_wait) / len(ch_wait)
        avg_dp_w = sum(d["draw_pile_size"] for d in ch_wait) / len(ch_wait)
        avg_gain_w = sum(d["ev_open"] - d["ev_wait"] for d in ch_wait) / len(ch_wait)
        print(
            f"    [WAIT-FOR-150 profile] avg_pts={avg_pts_w:.1f}, avg_draw_pile={avg_dp_w:.1f}, "
            f"avg EV gain=+{avg_gain_w:.2f} pts"
        )
    if ch_open:
        avg_pts_o = sum(d["series_pts"] for d in ch_open) / len(ch_open)
        avg_dp_o = sum(d["draw_pile_size"] for d in ch_open) / len(ch_open)
        print(f"    [OPEN-NOW profile]     avg_pts={avg_pts_o:.1f}, avg_draw_pile={avg_dp_o:.1f}")
    print(
        f"  Immediate Series Opens : {open_series_immediate} | "
        f"Immediate Pairs: {open_pairs_immediate} | Delayed Pairs: {open_pairs_delayed}"
    )

    # 4. Counterfactual Joker (Okey) Test
    print("\n4. COUNTERFACTUAL JOKER TEST (AYNI ELDE: HARCA VE ŞİMDİ AÇ vs SAKLA VE BEKLE)")
    print("-" * 88)
    n_cf = len(joker_cf_open_evs)
    avg_cf_open = sum(joker_cf_open_evs) / max(1, n_cf)
    avg_cf_wait = sum(joker_cf_wait_evs) / max(1, n_cf)
    open_better_pct = 100.0 * sum(
        1 for o, w in zip(joker_cf_open_evs, joker_cf_wait_evs) if o < w
    ) / max(1, n_cf)
    print(f"  Counterfactual Joker-Opening Hands (n={n_cf}):")
    print(f"    -> Action A (Spend Joker & Open Now)  : avg CRN EV = {avg_cf_open:+.2f} pts")
    print(f"    -> Action B (Hold Joker & Wait 1 Turn): avg CRN EV = {avg_cf_wait:+.2f} pts")
    print(
        f"    -> Net EV Advantage of Opening Now    : {avg_cf_wait - avg_cf_open:+.2f} pts "
        f"(better in {open_better_pct:.1f}% of hands)"
    )

    # 5. Take Discard vs Draw Deck & Team Metrics
    print("\n5. TAKE DISCARD vs DRAW DECK & TEAM METRICS")
    print("-" * 88)
    avg_gain_u = sum(draw_take_unopened) / max(1, len(draw_take_unopened))
    avg_gain_o = sum(draw_take_opened) / max(1, len(draw_take_opened))
    print(
        f"  Unopened Take-to-Open (n={len(draw_take_unopened)}): "
        f"avg EV gain = +{avg_gain_u:.2f} pts saved vs blind draw"
    )
    print(
        f"  Opened Take-to-Meld/LayOff (n={len(draw_take_opened)}): "
        f"avg EV gain = +{avg_gain_o:.2f} pts saved vs blind draw"
    )
    print(f"  Declined Legal Takes (mostly risky early pairs): {draw_declined}")
    if team_mode:
        avg_team = sum(all_team_scores) / max(1, len(all_team_scores))
        avg_wipe = sum(partner_wipe_saved_pts) / max(1, len(partner_wipe_saved_pts))
        print(
            f"  Team Avg Score / Round : {avg_team:+.2f} pts (2 players combined)"
        )
        print(
            f"  Partner Hand-Wipes     : {partner_wipe_events} / {num_rounds} rounds "
            f"(avg {avg_wipe:.1f} pts wiped from winning partner's hand!)"
        )
    print("=" * 88)
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract 101 Okey Optimal Strategy Report.")
    parser.add_argument("--rounds", type=int, default=150, help="Number of rounds to simulate.")
    parser.add_argument("--scenarios", type=int, default=48, help="CRN scenarios per decision.")
    parser.add_argument("--katlamali", action="store_true", help="Enable katlamali rules.")
    parser.add_argument("--team-mode", action="store_true", help="Enable Team (Eşli) 101 rules.")
    parser.add_argument("--seed", type=int, default=100, help="Base RNG seed.")
    args = parser.parse_args()
    analyze_strategy(
        num_rounds=args.rounds,
        num_scenarios=args.scenarios,
        katlamali=args.katlamali,
        team_mode=args.team_mode,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()

