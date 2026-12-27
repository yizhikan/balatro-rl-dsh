"""验证转换器：一局 sim 里每步比较「真 player_view」和「bot_view 转换出来的 player_view」，
并把转换结果喂给 `Game.from_player_view` 重建一局，比较 legal actions / 动作 mask / 观测。

用法： python copilot\\_probe_convert.py [--steps 200] [--seed DEMO0001] [--no-rebuild]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jackdaw.core import Game, Legality  # noqa: E402
from jackdaw.bridge.viewdiff import diff_views  # noqa: E402

from copilot.live_view import (  # noqa: E402
    TRANSIENT_STATES,
    AbilityTable,
    ViewBook,
    convert,
)
from prnt.env import FastBalatroVecEnv  # noqa: E402
from prnt.live_steam import sync_shadow_env  # noqa: E402

# 观测里跟隐藏信息有关的维度（替身/随机）：比较时忽略
HIDDEN_GLOBAL_DIMS = set(range(226, 231))


def flat_obs(env, g) -> dict[str, np.ndarray]:
    return sync_shadow_env(env, g)


def pick_checkpoint() -> str:
    for rel in ("models/v4_stages/stageC_best_ema.pt", "models/v32_stages/stage7_best_ema.pt", "models/v32_stages/stage6_best_ema.pt"):
        p = ROOT / rel
        if p.is_file():
            return str(p)
    raise SystemExit("找不到本地权重")


def make_model(ckpt: str):
    import torch

    from copilot.advisor import load_policy

    model, meta = load_policy(ckpt, device=torch.device("cpu"), use_ema=True)
    return model, meta, torch.device("cpu")


def model_pick(g: Game, model, env, device, *, tries: int = 8):
    """让模型挑一步（和助手自动接管同一套）。"""
    from copilot.advisor import select_action
    from prnt.live_steam import action_id_to_jackdaw_action

    obs = flat_obs(env, g)
    mask = np.asarray(obs["action_mask"]).astype(bool).copy()
    for _ in range(tries):
        if not mask.any():
            return None
        chosen, _top = select_action(model, obs, mask, device=device, greedy=True, top_k=1)
        try:
            act = action_id_to_jackdaw_action(int(chosen))
        except Exception:  # noqa: BLE001
            mask[int(chosen)] = False
            continue
        try:
            probe = g.clone()
            probe.step(act)
        except Exception:  # noqa: BLE001
            mask[int(chosen)] = False
            continue
        return act
    return None


def compare_views(true_view: dict[str, Any], conv: dict[str, Any]) -> list[str]:
    """真 player_view vs 转换出来的：返回差异路径（忽略卡 id）。"""
    d = diff_views(true_view, conv)
    paths = []
    for f in d.diffs:
        p = str(f.path)
        if p.endswith(".id") or p == "id":
            continue
        if p.endswith("played_this_ante") or p in ("discard_size", "deck_size"):
            paths.append(f"{p}: 真={f.sim} 我={f.live}")
            continue
        paths.append(p)
    return paths


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--seed", default="DEMO0001")
    ap.add_argument("--no-rebuild", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--dump", action="store_true")
    args = ap.parse_args()

    ckpt = pick_checkpoint()
    model, meta, device = make_model(ckpt)
    print(f"模型：{Path(ckpt).name} step={meta.get('global_step')}")

    g = Game.new("b_red", 1, args.seed, None)
    env = FastBalatroVecEnv(num_envs=1, back_keys=["b_red"], stakes=[1], num_threads=1, auto_reset=False)

    book = ViewBook()
    ability = AbilityTable()
    from jackdaw.core import ViewTracker

    tracker = ViewTracker()

    stat = {"steps": 0, "transient": 0, "no_view": 0, "clean": 0, "dirty": 0, "rebuild_fail": 0, "mask_bad": 0}
    dumped: set[str] = set()
    worst: dict[str, int] = {}
    failures: list[str] = []

    for step in range(args.steps):
        bv = g.bot_view()
        state = str(bv.get("state") or "")
        pv_true = g.player_view(0)
        stat["steps"] += 1

        if args.dump and state not in dumped:
            dumped.add(state)
            import json as _json

            (ROOT / "logs" / f"pvtrue_{state}.json").write_text(
                _json.dumps(pv_true, ensure_ascii=False, indent=1), encoding="utf-8"
            )
            (ROOT / "logs" / f"bvtrue_{state}.json").write_text(
                _json.dumps(bv, ensure_ascii=False, indent=1), encoding="utf-8"
            )
        if state in TRANSIENT_STATES:
            stat["transient"] += 1
        else:
            conv = convert(bv, book, ability)
            if conv is None:
                stat["no_view"] += 1
                print(f"[{step}] 转换失败：state={state}")
            else:
                paths = compare_views(pv_true, conv)
                if paths:
                    stat["dirty"] += 1
                    for p in paths:
                        worst[p] = worst.get(p, 0) + 1
                    if args.verbose or stat["dirty"] <= 12:
                        print(f"[{step}] {state} 差异 {len(paths)} 处：{paths[:8]}")
                else:
                    stat["clean"] += 1

                if not args.no_rebuild:
                    try:
                        rebuilt = tracker.update(conv)
                    except Exception as exc:  # noqa: BLE001
                        stat["rebuild_fail"] += 1
                        msg = f"[{step}] {state} 重建失败：{type(exc).__name__}: {exc}"
                        print(msg)
                        failures.append(msg)
                        conv = None
                    if conv is not None:
                        a_true = {str(a) for a in g.legal_actions(Legality.BALATROBOT)}
                        a_new = {str(a) for a in rebuilt.legal_actions(Legality.BALATROBOT)}
                        if a_true != a_new:
                            stat["mask_bad"] += 1
                            print(f"[{step}] {state} 合法动作不一致：真={len(a_true)} 重建={len(a_new)} "
                                  f"只真={sorted(a_true - a_new)[:4]} 只重建={sorted(a_new - a_true)[:4]}")
                        o1, o2 = flat_obs(env, g), flat_obs(env, rebuilt)
                        bad = []
                        for k in sorted(o1):
                            a, b = np.asarray(o1[k], np.float64), np.asarray(o2[k], np.float64)
                            if a.shape != b.shape:
                                bad.append(f"{k}:shape")
                                continue
                            d = np.abs(a - b).reshape(-1)
                            idx = np.nonzero(d > 1e-6)[0]
                            if k == "global_feats":
                                idx = np.array([i for i in idx if int(i) not in HIDDEN_GLOBAL_DIMS])
                            if k == "priv_feats":
                                idx = idx[:0]  # 策略头不吃 priv
                            if len(idx) and not (k == "action_mask" and False):
                                pairs = ", ".join(
                                    f"{int(i)}:{a.reshape(-1)[i]:.3g}->{b.reshape(-1)[i]:.3g}"
                                    for i in idx[:6]
                                )
                                bad.append(f"{k}:{len(idx)}@{idx[:8].tolist()}[{pairs}]")
                        if bad:
                            print(f"[{step}] {state} 观测不一致：{bad}")

        act = model_pick(g, model, env, device)
        if act is None:
            print(f"[{step}] 模型挑不出动作（state={state}），停")
            break
        try:
            g.step(act)
        except Exception as exc:  # noqa: BLE001
            print(f"[{step}] 动作 {type(act).__name__} 失败：{type(exc).__name__}: {exc}")
            break

    print("\n统计:", stat)
    print("最常出问题的差异路径:", sorted(worst.items(), key=lambda kv: -kv[1])[:15])
    if failures:
        print("重建失败样例:", failures[:5])
    print("最终 phase:", g.phase, "ante", g.ante, "round", g.round)
    return 0 if (stat["rebuild_fail"] == 0 and stat["mask_bad"] == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
