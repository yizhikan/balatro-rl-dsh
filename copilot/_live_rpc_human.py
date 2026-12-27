"""用 BalatroBot 的原始 RPC 演一把「人类操作」，看助手的 console 日志会不会跟丢。

用法： python copilot\\_live_rpc_human.py [--moves 10] [--sleep 3]
每个动作前打一行 gamestate.state / 实时状态，便于对照 console 日志。
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.request

PORT = 12346


def rpc(method: str, params: dict | None = None, port: int = PORT, timeout: float = 20.0):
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


def gamestate(port: int = PORT) -> dict:
    r = rpc("gamestate", {}, port)
    return r.get("result") or {}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--moves", type=int, default=10)
    ap.add_argument("--sleep", type=float, default=3.0)
    ap.add_argument("--port", type=int, default=PORT)
    args = ap.parse_args()

    for i in range(args.moves):
        gs = gamestate(args.port)
        state = str(gs.get("state"))
        hand = (gs.get("hand") or {}).get("cards") or []
        print(
            f"[human {i}] state={state} ante={gs.get('ante_num')} round={gs.get('round_num')} "
            f"money={gs.get('money')} hand={len(hand)} "
            f"chips={(gs.get('round') or {}).get('chips')} hands_left={(gs.get('round') or {}).get('hands_left')}",
            flush=True,
        )
        try:
            if state == "BLIND_SELECT":
                print("   → select", flush=True)
                rpc("select", {}, args.port)
            elif state == "SELECTING_HAND":
                k = min(3, len(hand))
                print(f"   → play 前 {k} 张", flush=True)
                rpc("play", {"cards": list(range(k))}, args.port)
            elif state == "ROUND_EVAL":
                print("   → next_round", flush=True)
                rpc("next_round", {}, args.port)
            elif state == "SHOP":
                print("   → (商店：不动，给助手算建议的时间)", flush=True)
                time.sleep(max(args.sleep, 4.0))
                print("   → next_round（离开商店）", flush=True)
                rpc("next_round", {}, args.port)
            else:
                print("   → (该状态不动)", flush=True)
                time.sleep(args.sleep)
                continue
        except Exception as exc:  # noqa: BLE001
            print(f"   RPC 失败: {type(exc).__name__}: {exc}", flush=True)
        time.sleep(args.sleep)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
