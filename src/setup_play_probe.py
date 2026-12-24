"""[诊断] 策略会不会「故意出低价值牌来叠小丑」——用数据回答，不靠猜。

三个具体问题（用户 2026-12-19 提的）：
  1. **能一手过关却先留手叠 buff**：从 preview 里直接读出「有没有候选能一手清盲注」，
     再看它到底选了清盲注还是选了弱牌。
  2. **弃牌是为了凑牌型（早用）还是快死了才用**：统计弃牌发生在「还有几手」时。
  3. **触发型小丑（DNA 首手单张复制 / Square 4 张叠筹码）有没有被利用**：
     按持有的小丑过滤，看对应形状的出牌占比。

用法:
    python src\\setup_play_probe.py --ckpt runs/v2/b_red/stage6/best.pt --seeds 200 --stake 8
结果写 logs/setup_probe_<tag>.json
"""

from __future__ import annotations

import collections
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PRNT_SRC = ROOT / "external" / "PRNT" / "src"
if str(PRNT_SRC) not in sys.path:
    sys.path.insert(0, str(PRNT_SRC))

_VENV_PY = ROOT / "external" / "PRNT" / ".venv" / "Scripts" / "python.exe"
if _VENV_PY.exists() and Path(sys.executable).resolve() != _VENV_PY.resolve():
    raise SystemExit(subprocess.call([str(_VENV_PY), str(Path(__file__).resolve()), *sys.argv[1:]]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from prnt.env import FastBalatroVecEnv, NUM_SUBSETS  # noqa: E402
from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat  # noqa: E402
from prnt.seeds import SPLIT_MAP  # noqa: E402

CENTER_SRC = ROOT / "external" / "jackdaw-v0.3.2" / "crates" / "jackdaw-data" / "src" / "generated.rs"
def _d_preview() -> int:
    """v3 把 preview 从 16 维加到 18 维（row16/17 = 成长），别写死。"""
    try:
        from prnt import _fast  # noqa: PLC0415

        return int(_fast.D_PREVIEW)
    except Exception:  # noqa: BLE001
        return 16


D_PREVIEW = _d_preview()
ACT_DISCARD_START = NUM_SUBSETS          # 637
ACT_META_START = 2 * NUM_SUBSETS         # 1274
TOK_JOKER_START = 16
MAX_JOKER_TOKENS = 12


def _parse_centers() -> dict[int, str]:
    s = CENTER_SRC.read_text(encoding="utf-8")
    seg = s[s.find("pub static CENTERS"):]
    out: dict[int, str] = {}
    idx = 0
    for m in re.finditer(r"Center \{(.*?)\n    \}", seg, re.S):
        key = re.search(r'key: "([^"]+)"', m.group(1))
        if key:
            out[idx] = key.group(1)
        idx += 1
    return out


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=ROOT / "runs" / "v2" / "b_red" / "stage6" / "best.pt")
    ap.add_argument("--tag", default="v2")
    ap.add_argument("--seeds", type=int, default=200)
    ap.add_argument("--stake", type=int, default=8)
    ap.add_argument("--back", default="b_red")
    ap.add_argument("--batch-envs", type=int, default=48)
    ap.add_argument("--num-threads", type=int, default=6)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    centers = _parse_centers()
    key_to_id = {v: k for k, v in centers.items()}
    j_dna = key_to_id.get("j_dna")
    j_square = key_to_id.get("j_square")
    j_hologram = key_to_id.get("j_hologram")
    j_steel = key_to_id.get("j_steel_joker")
    print(f"centers={len(centers)} dna={j_dna} square={j_square} hologram={j_hologram} steel_joker={j_steel}",
          flush=True)

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = BalatroEntityNet(ModelConfig(**ck["model_config"]))
    load_state_dict_compat(model, {k.removeprefix("_orig_mod."): v for k, v in ck["model"].items()})
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    seeds = list(SPLIT_MAP["FINAL-3000"])[: args.seeds]
    st = collections.defaultdict(float)
    holds: list[dict] = []            # 「能一手清却留手」的样例行（最多留 400 条）
    disc_by_hands = collections.Counter()
    play_by_size = collections.Counter()
    play_by_size_when_clear = collections.Counter()
    play_size_square = collections.Counter()      # 持有 Square Joker 时
    play_size_no_square = collections.Counter()   # 不持有时
    dna_first = collections.Counter()
    square_hands = collections.Counter()
    disc_can_clear_x_flush = collections.Counter()  # 能清却弃牌 × 手牌能否成同花
    n_games = 0
    n_wins = 0

    for off in range(0, len(seeds), args.batch_envs):
        chunk = seeds[off : off + args.batch_envs]
        k = len(chunk)
        env = FastBalatroVecEnv(
            num_envs=k, back_keys=[args.back], stakes=[args.stake],
            num_threads=args.num_threads, auto_reset=False,
        )
        batch = env.reset(seeds=chunk)
        fin = np.zeros(k, dtype=np.bool_)
        while not bool(fin.all()):
            act = np.flatnonzero(~fin)
            with torch.inference_mode():
                logits = model(
                    torch.from_numpy(batch.global_feats[act]).to(device),
                    torch.from_numpy(batch.tok_valid[act]).to(device),
                    torch.from_numpy(batch.tok_kind[act]).to(device),
                    torch.from_numpy(batch.tok_center[act]).to(device),
                    torch.from_numpy(batch.tok_slot[act]).to(device),
                    torch.from_numpy(batch.tok_feats[act]).to(device),
                    torch.from_numpy(batch.play_previews[act]).to(device),
                    torch.from_numpy(batch.action_mask[act]).to(device),
                    None,
                )[0]
            acts = np.zeros(k, dtype=np.int64)
            acts[act] = logits.argmax(dim=-1).cpu().numpy()

            g = batch.global_feats
            tactical = g[:, 7] > 0.5
            hands_left = np.rint(g[:, 18] * 6.0).astype(int)
            hands_played = np.rint(g[:, 20] * 6.0).astype(int)
            joker_centers = batch.tok_center[:, TOK_JOKER_START:TOK_JOKER_START + MAX_JOKER_TOKENS]
            joker_valid = batch.tok_valid[:, TOK_JOKER_START:TOK_JOKER_START + MAX_JOKER_TOKENS]

            for e in np.flatnonzero(tactical):
                a = int(acts[e])
                prev = batch.play_previews[e].reshape(NUM_SUBSETS, D_PREVIEW)
                legal_play = batch.action_mask[e, :ACT_DISCARD_START]
                ratios = np.where(legal_play, prev[:, 2], -1.0)
                clears = (ratios >= 1.0) & legal_play
                best_ratio = float(ratios.max()) if legal_play.any() else 0.0
                any_clear = bool(clears.any())
                clear_size = int((prev[clears, 11].max() * 5.0)) if any_clear else 0
                st["steps"] += 1
                has_clear = any_clear and hands_left[e] >= 1
                if any_clear:
                    st["clear_steps"] += 1
                if has_clear:
                    st["clear_with_hands_left"] += 1
                owns = {
                    "dna": bool((joker_valid[e] & (joker_centers[e] == (j_dna or -99) + 1)).any()),
                    "square": bool((joker_valid[e] & (joker_centers[e] == (j_square or -99) + 1)).any()),
                }
                st["dna_owned_steps"] += int(owns["dna"])
                st["square_owned_steps"] += int(owns["square"])
                if a < ACT_DISCARD_START:
                    size = int(round(float(prev[a, 11]) * 5.0))
                    ratio = float(prev[a, 2])
                    clear_choice = bool(prev[a, 3] >= 1.0 or ratio >= 1.0)
                    play_by_size[size] += 1
                    (play_size_square if owns["square"] else play_size_no_square)[size] += 1
                    st["plays"] += 1
                    if owns["square"]:
                        square_hands[size] += 1
                    if has_clear:
                        st["plays_when_clear"] += 1
                        if clear_choice:
                            st["took_clear"] += 1
                        else:
                            st["held_back"] += 1
                            play_by_size_when_clear[size] += 1
                            if len(holds) < 400:
                                holds.append(dict(
                                    hands_left=int(hands_left[e]), hands_played=int(hands_played[e]),
                                    best_ratio=round(best_ratio, 2), clear_size=clear_size,
                                    chosen_size=size, chosen_ratio=round(ratio, 2),
                                    best_ratio_gap=round(best_ratio - ratio, 2),
                                ))
                    else:
                        st["plays_not_clear"] += 1
                        if ratio >= best_ratio - 1e-6:
                            st["picked_max_ratio"] += 1
                    # DNA：本轮第一手出单张 = 触发复制
                    if owns["dna"] and hands_played[e] == 0:
                        dna_first["first_hand_plays"] += 1
                        if size == 1:
                            dna_first["single_card"] += 1
                elif a < ACT_META_START:
                    st["discards"] += 1
                    disc_by_hands[int(hands_left[e])] += 1
                    can_flush = bool(g[e, 288] > 0.5)
                    if has_clear:
                        st["discard_when_can_clear"] += 1
                        disc_can_clear_x_flush["flush" if can_flush else "no_flush"] += 1
                    if best_ratio < 0.35:
                        st["discard_when_far"] += 1
                    st["dna_owned_steps"] += int(owns["dna"])
                    st["square_owned_steps"] += int(owns["square"])

            batch = env.step(acts)
            newly = (~fin) & (batch.terminated | batch.truncated)
            n_games += int(newly.sum())
            n_wins += int((batch.ep_won & newly).sum()) if hasattr(batch, "ep_won") else 0
            fin |= newly

    tot = max(1.0, st["clear_with_hands_left"])
    plays = max(1.0, st["plays"])
    disc = max(1.0, st["discards"])
    n_ps = max(1, sum(play_size_square.values()))
    n_pn = max(1, sum(play_size_no_square.values()))

    def _pct(c: collections.Counter, size: int) -> float:
        return round(100.0 * c.get(size, 0) / max(1, sum(c.values())), 1)

    res = {
        "ckpt": str(args.ckpt), "seeds": args.seeds, "stake": args.stake,
        "games": n_games, "wins": n_wins,
        "selecting_hand_steps": int(st["steps"]),
        "steps_with_clear_available": int(st["clear_steps"]),
        "steps_with_clear_and_hands_left": int(st["clear_with_hands_left"]),
        "plays": int(st["plays"]),
        "plays_when_can_clear": int(st["plays_when_clear"]),
        "took_clear": int(st["took_clear"]),
        "held_back_for_setup": int(st["held_back"]),
        "hold_back_rate": round(st["held_back"] / tot, 4),
        "plays_not_clear": int(st["plays_not_clear"]),
        "picked_max_ratio_rate": round(st["picked_max_ratio"] / max(1.0, st["plays_not_clear"]), 4),
        "play_size_dist": {str(k): int(v) for k, v in sorted(play_by_size.items())},
        "play_size_when_can_clear": {str(k): int(v) for k, v in sorted(play_by_size_when_clear.items())},
        "play_size_square_pct": {str(s): _pct(play_size_square, s) for s in range(1, 6)},
        "play_size_nosquare_pct": {str(s): _pct(play_size_no_square, s) for s in range(1, 6)},
        "n_plays_square": n_ps, "n_plays_nosquare": n_pn,
        "discards": int(st["discards"]),
        "discard_when_can_clear_rate": round(st["discard_when_can_clear"] / disc, 4),
        "discard_when_far_rate": round(st["discard_when_far"] / disc, 4),
        "discard_can_clear_x_flush": dict(disc_can_clear_x_flush),
        "discard_hands_left_dist": {str(k): int(v) for k, v in sorted(disc_by_hands.items())},
        "dna_owned_steps": int(st["dna_owned_steps"]),
        "square_owned_steps": int(st["square_owned_steps"]),
        "dna_first_hand": dict(dna_first),
        "square_joker_play_sizes": {str(k): int(v) for k, v in sorted(square_hands.items())},
        "holds_sample": holds[:40],
    }
    out = args.out or (ROOT / "logs" / f"setup_probe_{args.tag}.json")
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n=== {args.tag}: {n_games} 局金注, 赢 {n_wins} ===")
    print(f"SelectingHand 步数            : {int(st['steps']):,}")
    print(f"  其中「有候选能一手清」       : {int(st['clear_steps']):,}"
          f"（{100 * st['clear_steps'] / max(1.0, st['steps']):.1f}%）")
    print(f"  其中「能一手清且还有余手」   : {int(st['clear_with_hands_left']):,}")
    print(f"出牌总数                      : {int(st['plays']):,}"
          f"（其中能清时出牌 {int(st['plays_when_clear']):,}）")
    print(f"  直接清 → 过关                : {int(st['took_clear']):,}"
          f"（{100 * st['took_clear'] / tot:.1f}%）")
    print(f"  能清却留手（叠 buff）        : {int(st['held_back']):,}"
          f"（{100 * st['held_back'] / tot:.1f}%）")
    print(f"不能清时是否总挑最优一手       : {100 * st['picked_max_ratio'] / max(1.0, st['plays_not_clear']):.1f}%"
          f"  (n={int(st['plays_not_clear']):,})")
    print(f"出牌张数分布（全部）          : {dict(sorted(play_by_size.items()))}")
    print(f"  持 Square Joker 时          : {res['play_size_square_pct']} (n={n_ps})")
    print(f"  不持有时                    : {res['play_size_nosquare_pct']} (n={n_pn})")
    print(f"弃牌总数                      : {int(st['discards']):,}")
    print(f"  能一手清却先弃牌            : {100 * st['discard_when_can_clear'] / disc:.1f}%"
          f"  ({dict(disc_can_clear_x_flush)})")
    print(f"  离过关还很远（best<0.35）就弃 : {100 * st['discard_when_far'] / disc:.1f}%")
    print(f"弃牌时剩余手数分布            : {dict(sorted(disc_by_hands.items()))}")
    print(f"持有 DNA / Square 的战术步数   : {int(st['dna_owned_steps'])} / {int(st['square_owned_steps'])}")
    print(f"DNA 首手（出单张=触发复制）    : {dict(dna_first)}")
    print(f"\n写入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
