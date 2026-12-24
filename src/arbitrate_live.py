"""Phase 0 真游戏仲裁：真实 Balatro（BalatroBot API） vs jackdaw 1.3.0。

同一个种子、同一串动作，逐步比对状态。
用法:  <jackdaw venv python> src/arbitrate_live.py [种子] [端口]
"""

from __future__ import annotations

import json
import sys
import time
import urllib.request

from jackdaw.core import Game
from jackdaw.engine.actions import PlayHand, SelectBlind

SUIT_FULL = {"C": "Clubs", "D": "Diamonds", "H": "Hearts", "S": "Spades"}
RANK_NOMINAL = {
    "2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8, "9": 9,
    "T": 10, "J": 10, "Q": 10, "K": 10, "A": 11,
}


def rpc(method: str, params=None, port: int = 12346, timeout: int = 30):
    body = {"jsonrpc": "2.0", "method": method, "id": 1}
    if params is not None:
        body["params"] = params
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def rpc_ok(method: str, params=None, port: int = 12346):
    r = rpc(method, params, port)
    if "error" in r:
        raise RuntimeError(f"{method} 失败: {r['error'].get('message')}")
    return r.get("result")


def wait_state(pred, port: int, timeout: float = 20.0):
    """等真实游戏进入某个状态（动画/状态机切换）。"""
    t0 = time.perf_counter()
    while True:
        gs = rpc_ok("gamestate", port=port)
        if pred(gs):
            return gs
        if time.perf_counter() - t0 > timeout:
            raise TimeoutError(f"等待状态超时，当前 state={gs.get('state')}")
        time.sleep(0.15)


# ---------- 归一化 ----------

def api_sig(cards):
    out = []
    for c in cards:
        key = c.get("key", "")
        if "_" not in key:
            continue
        suit, rank = key.split("_", 1)
        out.append((RANK_NOMINAL[rank], SUIT_FULL[suit]))
    return sorted(out)


def jd_sig(cards):
    return sorted((int(c["base"]["nominal"]), c["base"]["suit"]) for c in cards)


def api_blinds(gs):
    b = gs.get("blinds", {})
    return {n: b[n].get("score") for n in ("small", "big", "boss")
            if isinstance(b.get(n), dict)}


def api_state(gs):
    return {
        "money": gs.get("money"),
        "ante": gs.get("ante_num"),
        # 真实游戏用大写枚举（BLIND_SELECT），jackdaw 用小写（blind_select）——同一语义，统一成小写
        "state": str(gs.get("state", "")).lower(),
        "hands_left": gs.get("round", {}).get("hands_left"),
        "discards_left": gs.get("round", {}).get("discards_left"),
        "round_chips": gs.get("round", {}).get("chips"),
        "hand": api_sig(gs.get("hand", {}).get("cards", [])),
        "deck": api_sig(gs.get("cards", {}).get("cards", [])),
    }


def jd_state(g: Game):
    d = g.to_dict()
    return {
        "money": d["game"]["dollars"],
        "ante": g.ante,
        "state": d["phase"],
        "hands_left": d["current_round"]["hands_left"],
        "discards_left": d["current_round"]["discards_left"],
        "round_chips": d["game"].get("chips"),
        "hand": jd_sig(d["areas"]["hand"]),
        "deck": jd_sig(d["areas"]["deck"]),
    }


def compare(label: str, a: dict, b: dict) -> bool:
    print(f"\n{label}")
    ok = True
    for k in sorted(a):
        if a[k] != b.get(k):
            ok = False
            sa, sb = str(a[k]), str(b.get(k))
            print(f"  ❌ {k}: 真实={sa[:120]}  jackdaw={sb[:120]}")
        else:
            print(f"  ✅ {k}: {str(a[k])[:80]}")
    return ok


def arbitrate_one(seed: str, port: int) -> bool:
    print("=" * 55)
    print(f"种子 {seed}")

    rpc_ok("menu", port=port)
    gs = rpc_ok("start", {"deck": "RED", "stake": "WHITE", "seed": seed}, port=port)
    g = Game.new(back="b_red", stake=1, seed=seed)

    ok_all = compare("[1] 盲注选择前", api_state(gs), jd_state(g))
    print(f"  真实 blinds: {api_blinds(gs)}")

    rpc_ok("select", port=port)
    gs = wait_state(lambda s: s.get("state") != "BLIND_SELECT", port)
    g.step(SelectBlind())
    ok_all &= compare("[2] 选盲后", api_state(gs), jd_state(g))
    print(f"  真实 blinds: {api_blinds(gs)}  jackdaw blind: {g.blind}")

    rpc_ok("play", {"cards": [0, 1, 2]}, port=port)
    gs = wait_state(lambda s: s.get("round", {}).get("hands_left", 4) < 4, port)
    g.step(PlayHand(card_indices=(0, 1, 2)))
    ok_all &= compare("[3] 打出 0,1,2 后", api_state(gs), jd_state(g))
    print(f"  jackdaw last_score={g.last_score}")

    return ok_all


def main() -> None:
    raw = sys.argv[1] if len(sys.argv) > 1 else "7AMAID6H"
    port = int(sys.argv[2]) if len(sys.argv) > 2 else 12346
    seeds = [s.strip() for s in raw.split(",") if s.strip()]

    results = {}
    for seed in seeds:
        try:
            results[seed] = arbitrate_one(seed, port)
        except Exception as exc:  # noqa: BLE001
            results[seed] = False
            print(f"  ❌ 运行时异常: {type(exc).__name__}: {exc}")

    print("\n" + "=" * 55)
    for seed, ok in results.items():
        print(f"  {seed}: {'✅ 一致' if ok else '❌ 有差异'}")
    print("结论:", "✅ 真实游戏与 jackdaw 1.3.0 完全一致" if all(results.values()) else "❌ 存在差异")
    print("=" * 55)


if __name__ == "__main__":
    main()
