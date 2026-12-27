"""Probe: does Game.from_player_view(pv) give the same actions + observation as the original game?"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jackdaw.core import Game, Legality  # noqa: E402
from prnt.live_steam import sync_shadow_env  # noqa: E402
from prnt.env import FastBalatroVecEnv  # noqa: E402


def flat_obs(env, g):
    d = sync_shadow_env(env, g)
    return d


def main() -> None:
    pv = json.loads((ROOT / "logs" / "pv_sample.json").read_text(encoding="utf-8"))
    g = Game.new("b_red", 1, "7AMAID6H", None)
    g.step(g.legal_actions(Legality.BALATROBOT)[0])

    g2 = Game.from_player_view(pv)
    print("rebuilt ok; phase", g2.phase, "| orig", g.phase)

    a1 = {str(a) for a in g.legal_actions(Legality.BALATROBOT)}
    a2 = {str(a) for a in g2.legal_actions(Legality.BALATROBOT)}
    print("actions:", len(a1), len(a2), "| only orig:", sorted(a1 - a2)[:6], "| only rebuilt:", sorted(a2 - a1)[:6])

    env = FastBalatroVecEnv(num_envs=1, back_keys=["b_red"], stakes=[1], num_threads=1, auto_reset=False)
    o1 = flat_obs(env, g)
    o2 = flat_obs(env, g2)
    for k in sorted(o1):
        a, b = np.asarray(o1[k]), np.asarray(o2[k])
        if a.shape != b.shape:
            print(f"  {k}: SHAPE {a.shape} vs {b.shape}")
            continue
        d = np.abs(a.astype(np.float64) - b.astype(np.float64)).reshape(-1)
        nz = int((d > 1e-6).sum())
        print(f"  {k}: size={d.size} maxdiff={float(d.max()):.4g} nonzero={nz}")
        if nz and k == "action_mask":
            i1 = np.nonzero(np.asarray(o1[k]).reshape(-1))[0]
            i2 = np.nonzero(np.asarray(o2[k]).reshape(-1))[0]
            print("    mask orig:", i1[:20].tolist(), "rebuilt:", i2[:20].tolist())

    pv1, pv2 = g.player_view(0), g2.player_view(0)
    for k in sorted(set(pv1) | set(pv2)):
        if k in ("hand", "jokers", "consumables", "deck", "play"):
            continue
        s1 = json.dumps(pv1.get(k), sort_keys=True, ensure_ascii=False, default=str)
        s2 = json.dumps(pv2.get(k), sort_keys=True, ensure_ascii=False, default=str)
        if s1 != s2:
            print("  pv differs:", k, "|", s1[:160], "VS", s2[:160])


if __name__ == "__main__":
    main()
