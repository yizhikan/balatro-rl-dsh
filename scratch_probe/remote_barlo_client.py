"""[只读] barlo 的「打包好的软件」到底多大：barlo-client（桌面客户端）的 release 资产，
以及 HuggingFace 上权重文件的大小。

只看数字，不下载任何东西（只读 HEAD/API）。
"""
from __future__ import annotations

import json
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


def show_headers(url: str) -> None:
    try:
        req = urllib.request.Request(url, headers=UA, method="HEAD")
        with urllib.request.urlopen(req, timeout=25) as r:
            print(f"  HEAD {url}\n       -> {r.status} len={human(float(r.headers.get('Content-Length') or 0))}")
    except Exception as exc:  # noqa: BLE001
        print(f"  HEAD {url} -> {type(exc).__name__}: {exc}")


def main() -> None:
    print("=" * 30, "1) barlo-client 仓库")
    repo = get_json("https://api.github.com/repos/nickzltk/barlo-client")
    if isinstance(repo, dict):
        print("  size:", human(float(repo.get("size") or 0) * 1024), "| pushed:", repo.get("pushed_at"))
        print("  desc:", (repo.get("description") or "")[:200])
    rels = get_json("https://api.github.com/repos/nickzltk/barlo-client/releases")
    if isinstance(rels, list):
        print("  releases:", len(rels))
        for r in rels[:6]:
            print("   *", r.get("tag_name"), "|", r.get("name"), "|", r.get("published_at"))
            for a in r.get("assets") or []:
                print(f"      - {a.get('name')}  {human(float(a.get('size') or 0))}")
                print(f"        {a.get('browser_download_url')}")
    print()
    print("=" * 30, "2) barlo-client 代码树（看是不是 Electron/Tauri/PyInstaller）")
    tree = get_json("https://api.github.com/repos/nickzltk/barlo-client/git/trees/main?recursive=1")
    if isinstance(tree, dict):
        rows = [t.get("path") or "" for t in tree.get("tree") or []]
        print("  files:", len(rows))
        for p in rows[:60]:
            print("   ", p)
    print()
    print("=" * 30, "3) HuggingFace nickzltk/barlo 文件大小")
    info = get_json("https://huggingface.co/api/models/nickzltk/barlo?blobs=true")
    if isinstance(info, dict):
        sibs = info.get("siblings") or []
        print("  files:", len(sibs))
        for s in sibs:
            name = s.get("rfilename")
            size = s.get("size") or (s.get("lfs") or {}).get("size")
            print(f"   {human(float(size or 0)):>10}  {name}")
    print()
    print("=" * 30, "4) 顺手：他们在 HF 上有没有别的 balatro 相关 ")
    for q in ("barlo", "antezero"):
        res = get_json(f"https://huggingface.co/api/models?search={q}&limit=10")
        if isinstance(res, list) and res:
            print(f"  search={q}: {len(res)} hits")
            for m in res[:10]:
                print("   *", m.get("modelId"), "| downloads:", m.get("downloads"))


if __name__ == "__main__":
    main()
