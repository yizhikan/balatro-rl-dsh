"""[只读] barlo-general 的 per-deck metrics（好红牌组 vs 红牌组 对齐比）。"""
from __future__ import annotations

import json
import re
import urllib.request

UA = {"User-Agent": "Mozilla/5.0"}


def get(url: str, timeout: int = 25) -> str | None:
    try:
        req = urllib.request.Request(url, headers=UA)
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read().decode("utf-8", errors="replace")
    except Exception as exc:  # noqa: BLE001
        print(f"  [x] {url} -> {type(exc).__name__}: {exc}")
        return None


def main() -> None:
    for name in ("barlo_general", "barlo_green", "barlo_blue"):
        for url in (
            f"https://cdn.jsdelivr.net/gh/nickzltk/barlo@main/models/{name}/metrics.json",
            f"https://cdn.jsdelivr.net/gh/nickzltk/barlo@main/models/{name}/CARD.md",
        ):
            txt = get(url)
            if not txt or len(txt) < 40:
                continue
            print("=" * 20, url.rsplit("/", 1)[-1], name, f"({len(txt)} chars)")
            if url.endswith(".json"):
                try:
                    data = json.loads(txt)
                except Exception:  # noqa: BLE001
                    print(txt[:800])
                    continue
                # 找 per-deck 表
                stack = [("", data)]
                while stack:
                    path, node = stack.pop()
                    if isinstance(node, dict):
                        for k, v in node.items():
                            stack.append((f"{path}.{k}" if path else k, v))
                    elif isinstance(node, list) and len(node) < 40:
                        for idx, v in enumerate(node):
                            stack.append((f"{path}[{idx}]", v))
                    else:
                        key = path.lower()
                        if any(s in key for s in ("deck", "win", "rate", "episode", "n_", "total", "gold", "red")):
                            s = str(node)
                            if len(s) < 200:
                                print(f"  {path} = {s}")
            else:
                for ln in txt.splitlines():
                    if re.search(r"(win|%|deck|red|gold|panel|seed)", ln, re.I):
                        print("  ", ln.strip()[:200])


if __name__ == "__main__":
    main()
