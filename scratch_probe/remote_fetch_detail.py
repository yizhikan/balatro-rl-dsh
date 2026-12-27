"""[只读] 拉两个「看起来比我们强」的仓库 README，看看它们到底测的是什么（牌组/注级/种子数/是否搜索/是否手写规则）。

用法： python src/_remote_run.py scratch_probe/remote_fetch_detail.py
"""
from __future__ import annotations

import re
import urllib.request

TARGETS = ["aermjue/balatro-gold-stake-ai", "nickzltk/barlo", "njiedev/PRNT"]
MIRRORS = (
    "https://cdn.jsdelivr.net/gh/{repo}@{branch}/README.md",
    "https://ghproxy.net/https://raw.githubusercontent.com/{repo}/{branch}/README.md",
)
KEY = re.compile(
    r"(gold|red deck|red\b|seed|search|lookahead|rollout|solver|heuristic|undo|cheat|"
    r"llm|model|train|win|%|ante)",
    re.I,
)


def fetch(url: str) -> str | None:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.read().decode("utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        return None


def main() -> None:
    for repo in TARGETS:
        txt = None
        for branch in ("main", "master"):
            for pat in MIRRORS:
                txt = fetch(pat.format(repo=repo, branch=branch))
                if txt and len(txt) > 200 and "404" not in txt[:200]:
                    break
            if txt:
                break
        print("=" * 70)
        print("###", repo)
        if not txt:
            print("  拉不到")
            continue
        for i, ln in enumerate(txt.splitlines()):
            s = ln.strip()
            if s and KEY.search(s) and len(s) > 12:
                print(f"  {i+1:>4}: {s[:170]}")
        print()


if __name__ == "__main__":
    main()
