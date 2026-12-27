r"""审计打包产物里有没有密钥/凭据（打包后必查）。

扫 dist\<Name>\ 全部文件（含 .exe/.pyd/.dll 二进制、zip 内容清单），
找：API key、ssh 连接信息、密码、私有密钥、硬编码 token、IP 等。

用法：python scripts/audit_bundle.py            # 默认扫 dist\BalatroAssistant
      python scripts/audit_bundle.py <目录或zip>
"""
from __future__ import annotations

import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

#: 高危：一眼就是真密钥
HIGH = {
    "DeepSeek/OpenAI 风格 key (sk-...)": re.compile(rb"sk-[A-Za-z0-9]{16,}"),
    "GitHub token (ghp_/github_pat_)": re.compile(rb"gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}"),
    "AWS key (AKIA...)": re.compile(rb"AKIA[0-9A-Z]{16}"),
    "Slack token (xox?-...)": re.compile(rb"xox[baprs]-[A-Za-z0-9-]{10,}"),
    "私钥 (PRIVATE KEY)": re.compile(
        rb"-----BEGIN [A-Z ]*PRIVATE KEY-----[ \t\r\n]*[A-Za-z0-9+/=]{40,}"
    ),
    "JWT": re.compile(rb"eyJ[A-Za-z0-9_-]{20,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"),
    "硬编码密码赋值": re.compile(rb"(?i)(password|passwd|pwd)\s*=\s*[\"'][^\"'\s]{6,}[\"']"),
    "ssh 主机写法": re.compile(rb"(?i)\b(ssh|scp|sftp)\s+[A-Za-z0-9_.-]*@|\broot@\d|\bsshpass\b"),
}

#: 本地凭据文件（`.secrets/remote.json`，**不在仓库里**）：里面每个非空字符串值都会拿来当
#: 搜索词扫一遍产物 —— 比认平台名字靠谱，也不用把平台名字写进代码。
SECRETS_FILES = (ROOT / ".secrets" / "remote.json",)


def local_secret_values() -> list[str]:
    """本地凭据文件里所有长度 ≥ 6 的字符串值（host / password / …）。"""
    import json

    vals: list[str] = []
    for p in SECRETS_FILES:
        if not p.is_file():
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue

        def walk(o) -> None:
            if isinstance(o, dict):
                for v in o.values():
                    walk(v)
            elif isinstance(o, list):
                for v in o:
                    walk(v)
            elif isinstance(o, str) and len(o) >= 6:
                vals.append(o)

        walk(data)
        break
    return vals

#: 需要人工看一眼（可能只是名字/注释）
SOFT = {
    "api_key 字样": re.compile(rb"(?i)api[_-]?key"),
    "deepseek 字样": re.compile(rb"(?i)deepseek"),
    "token 字样": re.compile(rb"(?i)\b(access_token|auth_token|secret_key|SECRET)\b"),
    "IPv4": re.compile(rb"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
    "user@host": re.compile(rb"[\w.+-]+@[\w-]+\.[\w.-]+"),
    "secrets 路径": re.compile(rb"(?i)\.secrets|id_rsa|\.pem\b"),
}

#: 这些扩展名/文件名不看（体积大且不可能有凭据）
SKIP_EXT = {".dll", ".pyd", ".so", ".onnx", ".png", ".ico", ".jpg", ".ttf", ".woff", ".woff2"}
#: 但 .exe 一定要看（PyInstaller 把 .pyc 塞在它里面！）


#: main() 里填进来：本地凭据文件里的真值（只用于比对，绝不打印）
_SECRET_VALS: list[str] = []


def scan_bytes(name: str, data: bytes, hits: dict[str, set[str]], soft: dict[str, set[str]]) -> None:
    for i, val in enumerate(_SECRET_VALS):
        if val.encode("utf-8") in data:
            hits.setdefault("本地凭据真值（.secrets）", set()).add(f"{name} :: <凭据#{i}>")
    for label, pat in HIGH.items():
        for m in pat.finditer(data):
            s = m.group(0)[:80].decode("utf-8", "replace")
            hits[label].add(f"{name} :: {s}")
    for label, pat in SOFT.items():
        for m in pat.finditer(data):
            s = m.group(0)[:80].decode("utf-8", "replace")
            soft[label].add(f"{name} :: {s}")


def main() -> int:
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "dist" / "BalatroAssistant"
    if not target.is_absolute():
        target = ROOT / target
    hits: dict[str, set[str]] = {k: set() for k in HIGH}
    soft: dict[str, set[str]] = {k: set() for k in SOFT}

    # 本地凭据真值（host / password …）也当搜索词：比认平台名字靠谱
    global _SECRET_VALS
    secret_vals = local_secret_values()
    _SECRET_VALS = secret_vals
    if secret_vals:
        hits["本地凭据真值（.secrets）"] = set()
        print(f"已载入 {len(secret_vals)} 个凭据字符串当搜索词（不会打印内容）")
    else:
        print("（没有本地凭据文件 .secrets/remote.json，跳过真值比对）")

    files: list[Path] = []
    if target.is_file() and target.suffix.lower() == ".zip":
        with zipfile.ZipFile(target) as z:
            names = z.namelist()
            print(f"zip {target.name}: {len(names)} 个条目")
            for n in names:
                if n.endswith("/"):
                    continue
                info = z.getinfo(n)
                with z.open(n) as f:
                    data = f.read()
                scan_bytes(n, data, hits, soft)
                files.append(Path(n))
    else:
        files = [p for p in target.rglob("*") if p.is_file()]
        print(f"目录 {target}: {len(files)} 个文件")
        for p in files:
            rel = str(p.relative_to(target))
            # 二进制大块也读（.exe 必须读；.onnx/.dll/.pyd 按需跳过以省时间）
            if p.suffix.lower() in SKIP_EXT and p.stat().st_size > 40 * 1024 * 1024:
                continue
            try:
                scan_bytes(rel, p.read_bytes(), hits, soft)
            except OSError as exc:
                print(f"  [!] 读不了 {rel}: {exc}")

    print("\n=== 高危命中（必须为 0）===")
    bad = 0
    for label, vals in hits.items():
        mark = "✅" if not vals else "❌"
        print(f"  {mark} {label}: {len(vals)}")
        for v in sorted(vals)[:8]:
            print(f"       {v}")
            bad += 1
    print("\n=== 需要人工看一眼的字样（可能只是注释/名字）===")
    for label, vals in soft.items():
        print(f"  ℹ️  {label}: {len(vals)}")
        for v in sorted(vals)[:10]:
            print(f"       {v}")

    # 顺带列出「非依赖」的自带文件，方便肉眼确认没夹带东西
    print("\n=== 自带脚本/数据文件（非第三方库）===")
    keep = []
    for rel in sorted(str(f) for f in files):
        low = rel.lower()
        if any(seg in low for seg in ("_internal\\py", "_internal/py", "site-packages")):
            continue
        if low.endswith((".json", ".html", ".txt", ".lua", ".md", ".bat", ".ini", ".yaml", ".yml", ".py", ".cfg", ".toml", ".log")):
            keep.append(rel)
    for rel in keep[:120]:
        print("  ", rel)
    if len(keep) > 120:
        print(f"   ...（还有 {len(keep) - 120} 个）")

    print("\n结论：", "干净 ✅" if bad == 0 else f"发现 {bad} 处高危 ❌")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
