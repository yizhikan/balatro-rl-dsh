"""[一次性] 把「凑组合」BC 标签接进 train.py：label 调用、门控条件、CLI、config。"""
from __future__ import annotations

import io
from pathlib import Path

P = Path(__file__).resolve().parent.parent / "external" / "PRNT" / "src" / "prnt" / "train.py"
s = io.open(P, encoding="utf-8").read()

subs = [
    (
        "                        torch.from_numpy(expert_shop_labels(batch, expert_ids))",
        "                        torch.from_numpy(expert_shop_labels(batch, expert_ids, combo_partner))",
    ),
    (
        "                if expert_ids and global_step < cfg.expert_bc_steps:",
        "                if (expert_ids or combo_partner) and global_step < cfg.expert_bc_steps:",
    ),
    (
        '    p.add_argument("--expert-bc-steps", type=int, default=50_000_000)',
        '    p.add_argument("--expert-bc-steps", type=int, default=50_000_000)\n'
        '    # [v3 · 组合自动发现] 已验证组合文件（凑组合 BC 标签）\n'
        '    p.add_argument("--combo-file", type=str, default="")',
    ),
    (
        "        expert_bc_steps=args.expert_bc_steps,",
        "        expert_bc_steps=args.expert_bc_steps,\n        combo_file=args.combo_file,",
    ),
]

for old, new in subs:
    n = s.count(old)
    if n != 1:
        raise SystemExit(f"anchor count {n} != 1: {old[:70]!r}")
    s = s.replace(old, new)

io.open(P, "w", encoding="utf-8", newline="").write(s)
print("ok: combo BC labels wired")
