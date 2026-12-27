"""[只读] barlo 的权重怎么发、多大 / 是不是「打包好的软件」。

1) README 全文（看安装方式和权重下载）
2) GitHub tree（看有没有 weights/、安装脚本、打包配置）
3) HuggingFace 上有没有他们的模型仓库（size）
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


def main() -> None:
    print("=" * 30, "README 全文")
    txt = None
    for url in (
        "https://cdn.jsdelivr.net/gh/nickzltk/barlo@main/README.md",
        "https://ghproxy.net/https://raw.githubusercontent.com/nickzltk/barlo/main/README.md",
    ):
        txt = get(url)
        if txt and len(txt) > 200:
            break
    if txt:
        print(txt)
    print("=" * 30, "GitHub tree（文件名 + 大小）")
    tree = get_json("https://api.github.com/repos/nickzltk/barlo/git/trees/main?recursive=1")
    if isinstance(tree, dict):
        rows = [(int(t.get("size") or 0), t.get("path") or "", t.get("type")) for t in tree.get("tree") or []]
        print(f"  entries={len(rows)}  total_blob={sum(r[0] for r in rows) / 1024:.0f} KB")
        for size, path, typ in sorted(rows, reverse=True)[:30]:
            print(f"  {size:>9}  {typ:<4} {path}")
        print("  --- 可能和权重/打包有关的路径 ---")
        import re
        pat = re.compile(r"(weight|model|ckpt|checkpoint|download|install|pyproject|setup|pack|dist|hf|hugging|onnx|exe)", re.I)
        for size, path, typ in rows:
            if pat.search(path):
                print(f"  {size:>9}  {typ:<4} {path}")
    print("=" * 30, "HuggingFace 模型仓库")
    for q in ("barlo", "balatro", "nickzltk"):
        res = get_json(f"https://huggingface.co/api/models?search={q}&limit=10")
        if isinstance(res, list) and res:
            print(f"  search={q}: {len(res)} hits")
            for m in res[:10]:
                print("   *", m.get("modelId"), "| downloads:", m.get("downloads"), "| updated:", m.get("lastModified"))


if __name__ == "__main__":
    main()
