"""[只读] barlo 权重文件多大（HF 直连不通 → 走 hf-mirror）+ registry.json 里的清单。"""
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


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.0f}{unit}" if unit == "B" else f"{n:.1f}{unit}"
        n /= 1024.0
    return f"{n:.1f}TB"


def main() -> None:
    print("=" * 30, "1) registry.json")
    for url in (
        "https://cdn.jsdelivr.net/gh/nickzltk/barlo@main/models/registry.json",
        "https://ghproxy.net/https://raw.githubusercontent.com/nickzltk/barlo/main/models/registry.json",
    ):
        txt = get(url)
        if txt and len(txt) > 50:
            print("  src:", url, len(txt), "chars")
            print(txt[:4000])
            break
    print()
    print("=" * 30, "2) HF 文件列表 / 大小（hf-mirror 优先）")
    for base in ("https://hf-mirror.com", "https://huggingface.co"):
        info = None
        txt = get(f"{base}/api/models/nickzltk/barlo?blobs=true")
        if txt:
            try:
                info = json.loads(txt)
            except Exception:  # noqa: BLE001
                info = None
        if isinstance(info, dict):
            print("  OK from", base)
            sibs = info.get("siblings") or []
            tot = 0
            for s in sibs:
                name = s.get("rfilename")
                size = s.get("size") or (s.get("lfs") or {}).get("size") or 0
                tot += float(size or 0)
                print(f"   {human(float(size or 0)):>10}  {name}")
            print("  total:", human(tot))
            break
    print()
    print("=" * 30, "3) mod 协议文件（他们把客户端和 mod 怎么接的）")
    for p in (
        "crates/barlo-core/tests/lua/mod_protocol.lua",
        "README.md",
    ):
        for url in (
            f"https://cdn.jsdelivr.net/gh/nickzltk/barlo-client@main/{p}",
        ):
            txt = get(url)
            if txt and len(txt) > 50:
                print(f"  --- {p} ({len(txt)} chars) ---")
                if p.endswith(".lua"):
                    print(txt[:1500])
                else:
                    for ln in txt.splitlines():
                        if re.search(r"(mod|install|balatro|steam|windows|weight|model|size|download|exe)", ln, re.I):
                            print("   ", ln.strip()[:200])
                break


if __name__ == "__main__":
    main()
