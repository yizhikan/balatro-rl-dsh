"""[只读] 从训练机拉几个 GitHub 仓库的 README，抓「通关率」相关行（看看别人到多少了）。

用法： python src/_remote_run.py scratch_probe/remote_fetch_readme.py
"""
from __future__ import annotations

import re
import urllib.request

REPOS = [
    "njiedev/PRNT",
    "jarmstrong158/Balatron",
    "RayWangyangMa/balatro-gold-stake-bot",
    "aermjue/balatro-gold-stake-ai",
    "namecallfilter/antezero",
    "Forkei/BalatroAI",
    "nickzltk/barlo",
    "MRyrza/PRNT-Balatro-Research",
    "RealMyth21/balatro-bot",
]
BRANCHES = ("main", "master")
MIRRORS = (
    "https://cdn.jsdelivr.net/gh/{repo}@{branch}/README.md",
    "https://ghproxy.net/https://raw.githubusercontent.com/{repo}/{branch}/README.md",
    "https://raw.gitmirror.com/{repo}/{branch}/README.md",
)
KEY = re.compile(
    r"(win|clear|通关|胜率|pass|success)[^\n]{0,80}?\d+(?:\.\d+)?\s*%|"
    r"\d+(?:\.\d+)?\s*%[^\n]{0,60}?(win|clear|通关|胜率|gold|ante\s*8)",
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
    for repo in REPOS:
        got = None
        used = ""
        for branch in BRANCHES:
            for pat in MIRRORS:
                url = pat.format(repo=repo, branch=branch)
                txt = fetch(url)
                if txt and len(txt) > 200 and "404" not in txt[:200]:
                    got, used = txt, url
                    break
            if got:
                break
        if not got:
            print(f"### {repo}: 拉不到（网络/仓库名不对）")
            continue
        lines = got.splitlines()
        hits = [ln.strip() for ln in lines if KEY.search(ln)]
        print(f"### {repo}  ({len(lines)} 行, 来自 {used.split('/')[2]})")
        for ln in hits[:10]:
            print("   " + ln[:170])
        if not hits:
            print("   （没抓到带 % 的数字行）")


if __name__ == "__main__":
    main()
