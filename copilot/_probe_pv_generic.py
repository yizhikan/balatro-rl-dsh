"""Probe 2: rich state -> player_view -> from_player_view -> obs compare.

Also prints what `ability` looks like for enhanced cards / jokers, and whether
from_player_view recomputes a zeroed ability from the card's center.
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jackdaw.core import Game, GameBuilder, Legality  # noqa: E402
from prnt.env import FastBalatroVecEnv  # noqa: E402
from prnt.live_steam import sync_shadow_env  # noqa: E402


def cmp_obs(env, g1, g2, label):
    o1, o2 = sync_shadow_env(env, g1), sync_shadow_env(env, g2)
    bad = []
    for k in sorted(o1):
        a, b = np.asarray(o1[k], np.float64), np.asarray(o2[k], np.float64)
        if a.shape != b.shape:
            bad.append((k, f"shape {a.shape}!={b.shape}"))
            continue
        d = np.abs(a - b).reshape(-1)
        nz = int((d > 1e-6).sum())
        if nz:
            bad.append((k, f"{nz}/{d.size} max={float(d.max()):.4g} idx={np.nonzero(d > 1e-6)[0][:12].tolist()}"))
    print(f"[{label}] obs diffs:", bad if bad else "NONE")


def main() -> None:
    g = (
        GameBuilder("b_red", stake=2, seed="DEMO0001")
        .boss("bl_hook")
        .select_blind()
        .joker("j_blueprint")
        .joker("j_invisible")
        .joker("j_joker", edition="polychrome")
        .card("H_A", enhancement="m_glass", seal="Red")
        .card("S_7", enhancement="m_bonus")
        .money(50)
        .build()
    )
    pv = g.player_view(0)
    (ROOT / "logs" / "pv_rich.json").write_text(json.dumps(pv, ensure_ascii=False, indent=1), encoding="utf-8")
    print("phase", g.phase, "| hand", [c["front"] for c in pv["hand"]])
    for c in pv["jokers"]:
        print("  joker", c["key"], "ability=", json.dumps(c["ability"], ensure_ascii=False))
    for c in pv["hand"]:
        if c["key"] != "c_base" or c["ability"]["bonus"] or c["seal"]:
            print("  handcard", c["key"], c["front"], "ability=", json.dumps(c["ability"], ensure_ascii=False), "seal", c["seal"])

    env = FastBalatroVecEnv(num_envs=1, back_keys=["b_red"], stakes=[2], num_threads=1, auto_reset=False)

    g2 = Game.from_player_view(pv)
    print("rebuild ok. actions:", len(g.legal_actions(Legality.BALATROBOT)), len(g2.legal_actions(Legality.BALATROBOT)))
    a1 = {str(a) for a in g.legal_actions(Legality.BALATROBOT)}
    a2 = {str(a) for a in g2.legal_actions(Legality.BALATROBOT)}
    print("  only orig:", sorted(a1 - a2)[:6], "only rebuilt:", sorted(a2 - a1)[:6])
    pv2 = g2.player_view(0)
    for c in pv2["jokers"]:
        print("  rebuilt joker", c["key"], "ability=", json.dumps(c["ability"], ensure_ascii=False))
    cmp_obs(env, g, g2, "rich round-trip")

    # Now zero every ability and see whether the engine recomputes it.
    pvz = copy.deepcopy(pv)
    zero = dict(pv["hand"][0]["ability"])
    for k in zero:
        zero[k] = 0.0 if isinstance(zero[k], (int, float)) and not isinstance(zero[k], bool) else zero[k]
    zero["x_mult"] = 1.0
    for grp in ("hand", "jokers", "consumables", "deck"):
        for c in pvz.get(grp) or []:
            if isinstance(c, dict) and "ability" in c:
                c["ability"] = dict(zero)
    try:
        g3 = Game.from_player_view(pvz)
        pv3 = g3.player_view(0)
        print("zeroed-ability rebuild ok; rebuilt ability sample:")
        for c in pv3["hand"][:3]:
            print("   ", c["key"], c["front"], json.dumps(c["ability"], ensure_ascii=False))
        for c in pv3["jokers"]:
            print("   joker", c["key"], json.dumps(c["ability"], ensure_ascii=False))
        cmp_obs(env, g, g3, "zeroed ability")
    except Exception as exc:  # noqa: BLE001
        print("zeroed-ability rebuild failed:", type(exc).__name__, exc)


if __name__ == "__main__":
    main()
