"""[只读] 看 barlo v2 的「通关率口径 + 打包体积」。

1) 拉 README：抓 v2 那段的胜率口径（是否 stop at the ante-8 win、几个牌组、什么注级、样本）
2) jsDelivr data API：列 nickzltk/barlo 的文件树 + 每个文件大小（权重多大）
3) GitHub API：看有没有 Release / 资产大小（打包后的软件）

用法： python src/_remote_run.py scratch_probe/remote_barlo_size.py
"""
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


def get_json(url: str):
    txt = get(url)
    if not txt:
        return None
    try:
        return json.loads(txt)
    except Exception:  # noqa: BLE001
        return None


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.0f}{unit}" if unit == "B" else f"{n:.1f}{unit}"
        n /= 1024.0
    return f"{n:.1f}TB"


KEY = re.compile(r"(win rate|win-rate|wr\b|ante[- ]?8|greedy|no search|hidden|masked|panel|seeds|gold|stake|deck)", re.I)


def main() -> None:
    print("=" * 30, "1) README")
    readme = None
    for url in (
        "https://cdn.jsdelivr.net/gh/nickzltk/barlo@main/README.md",
        "https://cdn.jsdelivr.net/gh/nickzltk/barlo@master/README.md",
        "https://ghproxy.net/https://raw.githubusercontent.com/nickzltk/barlo/main/README.md",
    ):
        txt = get(url)
        if txt and len(txt) > 200:
            readme = txt
            print("  OK:", url, len(txt), "chars")
            break
    if readme:
        lines = readme.splitlines()
        for i, ln in enumerate(lines):
            if KEY.search(ln):
                print(f"  {i + 1:4d}| {ln.strip()[:220]}")
    print()
    print("=" * 30, "2) jsDelivr data API: 文件树 + 大小")
    pkg = get_json("https://data.jsdelivr.com/v1/packages/gh/nickzltk/barlo")
    ver = None
    if isinstance(pkg, dict):
        versions = [v.get("version") for v in pkg.get("versions") or []]
        print("  versions:", versions[:15])
        if versions:
            ver = versions[0]
    if ver:
        tree = get_json(
            f"https://data.jsdelivr.com/v1/packages/gh/nickzltk/barlo@{ver}?structure=flat"
        )
        files = (tree or {}).get("files") or []
        total = 0
        rows = []
        for f in files:
            size = int(f.get("size") or 0)
            total += size
            rows.append((size, f.get("name") or ""))
        rows.sort(reverse=True)
        print(f"  version={ver}  files={len(rows)}  total={human(total)}")
        print("  --- 最大的 25 个文件 ---")
        for size, name in rows[:25]:
            print(f"  {human(size):>10}  {name}")
        big = [r for r in rows if r[1].lower().endswith((".pt", ".pth", ".bin", ".safetensors", ".onnx", ".ckpt", ".npz", ".pkl", ".gguf"))]
        if big:
            print("  --- 权重/模型类文件 ---")
            for size, name in big[:25]:
                print(f"  {human(size):>10}  {name}")
    print()
    print("=" * 30, "3) GitHub API: releases / 仓库大小")
    repo = get_json("https://api.github.com/repos/nickzltk/barlo")
    if isinstance(repo, dict):
        print("  size(KB):", repo.get("size"), "->", human(float(repo.get("size") or 0) * 1024))
        print("  default_branch:", repo.get("default_branch"), "| pushed:", repo.get("pushed_at"))
        print("  homepage:", repo.get("homepage"), "| topics:", repo.get("topics"))
    rels = get_json("https://api.github.com/repos/nickzltk/barlo/releases")
    if isinstance(rels, list):
        print("  releases:", len(rels))
        for r in rels[:5]:
            print("   *", r.get("tag_name"), "|", r.get("name"), "|", r.get("published_at"))
            for a in r.get("assets") or []:
                print("      -", a.get("name"), human(float(a.get("size") or 0)), a.get("browser_download_url"))
    else:
        print("  releases: 拿不到（API 被墙/限流）")


if __name__ == "__main__":
    main()
