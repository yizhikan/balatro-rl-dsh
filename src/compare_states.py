"""Phase 0 差分测试：深度比对 A/B 两侧导出的状态快照。

用法:  <任意 python> src/compare_states.py <A.json> <B.json>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# 允许不同的字段（版本/诊断信息，不属于游戏规则语义）
VOLATILE_KEYS = {"sim", "schema"}

# 语义关键字段：即使整体一致也要单独确认这些
KEY_FIELDS = (
    "phase",
    "rng.hashed_seed",
    "run.seed",
    "game.dollars",
    "current_round.hands_left",
    "current_round.discards_left",
)


def get_path(d: dict, path: str):
    cur = d
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return "<缺失>"
        cur = cur[part]
    return cur


def deep_diff(a, b, path: str):
    if type(a) is not type(b):
        yield f"{path}: 类型不同 ({type(a).__name__} vs {type(b).__name__})"
        return
    if isinstance(a, dict):
        for k in sorted(set(a) | set(b)):
            if k in VOLATILE_KEYS:
                continue
            if k not in a:
                yield f"{path}.{k}: 仅 B 有"
            elif k not in b:
                yield f"{path}.{k}: 仅 A 有"
            else:
                yield from deep_diff(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, list):
        if len(a) != len(b):
            yield f"{path}: 长度不同 ({len(a)} vs {len(b)})"
        for i, (x, y) in enumerate(zip(a, b)):
            yield from deep_diff(x, y, f"{path}[{i}]")
    elif a != b:
        # 浮点允许 1e-12 容差（理论上应为 0）
        if isinstance(a, float) and isinstance(b, float) and abs(a - b) <= 1e-12:
            return
        yield f"{path}: {a!r} vs {b!r}"


def main() -> None:
    a = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    b = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))

    print(f"A 侧: {a['side']}")
    print(f"B 侧: {b['side']}")
    print(f"种子数: {len(a['seeds'])}（两侧一致: {a['seeds'] == b['seeds']}）")
    print()

    total_checked = 0
    total_diffs = 0
    all_diffs: list[str] = []
    for seed in a["seeds"]:
        for stage in ("pre", "post"):
            total_checked += 1
            sa = a["states"][seed][stage]
            sb = b["states"][seed][stage]
            d = list(deep_diff(sa, sb, f"{seed}.{stage}"))
            total_diffs += len(d)
            all_diffs.extend(d)
    print(f"比对状态数: {total_checked}   差异项总数: {total_diffs}")
    if all_diffs:
        print("前 30 条差异:")
        for line in all_diffs[:30]:
            print("  " + line)
    print()

    # 关键字段逐种子核对
    print("关键字段核对（首种子）:")
    seed0 = a["seeds"][0]
    for field in KEY_FIELDS:
        va = get_path(a["states"][seed0]["pre"], field)
        vb = get_path(b["states"][seed0]["pre"], field)
        mark = "OK" if va == vb else "不一致"
        print(f"  {mark:6} {field:32} A={va!r}  B={vb!r}")

    # 手牌对比（选盲后）
    print()
    print("选盲后手牌对比（首种子）:")
    ha = [(c["base"]["value"], c["base"]["suit"]) for c in a["states"][seed0]["post"]["areas"]["hand"]]
    hb = [(c["base"]["value"], c["base"]["suit"]) for c in b["states"][seed0]["post"]["areas"]["hand"]]
    print(f"  A: {ha}")
    print(f"  B: {hb}")
    print(f"  {'一致' if ha == hb else '不一致'}")

    print()
    if total_diffs == 0:
        print("结论: 两侧在这些种子上完全一致（bit-exact）")
    else:
        print("结论: 存在差异，需逐项分析（可能是版本演进或真实分歧）")


if __name__ == "__main__":
    main()
