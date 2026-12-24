"""[v3 · 组合自动发现（宽版）] 不写规则表：把「小丑 × 消耗品」「券 × 小丑」「消耗品 × 券」
「券 × 券」「消耗品 × 消耗品」的组合空间**全量暴力扫**，全部在真实引擎里量交互项。

和 `discover_combos.py`（小丑×小丑靠挖签名筛候选）互补：这边量大到不用筛，直接量。

对每一对 (A, B)，用 `_fast.combo_probe_ext` 跑 4 次真实对局（∅ / A / B / A+B），
交互项 = f(A+B) − f(A) − f(B) + f(∅)。**5 个种子全部同号为正**、且中位相对提升 ≥ 2%
才算「验证通过」——单种子很容易被噪声骗（实测同一对在不同种子下能差 ±50%）。

消耗品分两种语义各测一遍：
  - `used`：一有合法动作就用掉（塔罗/幻灵/星球的主要用法）
  - `held`：全程留在消耗品槽里（Observatory 那种「在手里才生效」的券只有这个语义测得出）
凡是涉及星球的都两种都跑。

局限（写在 `logs/combos_wide.json` 里也有）：
  - 探针里固定一条「每手挑剩分最高子集」的贪心策略，一局通常只打几手就死，所以
    「要打很久才显出来」的协同（成长型）测不到；
  - 塔罗的选牌目标用引擎给的默认合法选择，所以「默认目标恰好没打在关键牌上」时会测出 0；
  - 所以这份名单是**保守的**（漏得多、错得少），不是「全部组合」。

输出：
  - `logs/combos_wide.json`：全量（含没通过的，方便复查）
  - `logs/combos_verified.json`：把通过验证的**按类别限量**并进去（训练侧读的就是它）

用法：
    python src/discover_combos_wide.py                  # 全量扫（默认 16 进程）
    python src/discover_combos_wide.py --only cons_joker
    python src/discover_combos_wide.py --procs 8
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PRNT_SRC = ROOT / "external" / "PRNT" / "src"
if str(PRNT_SRC) not in sys.path:
    sys.path.insert(0, str(PRNT_SRC))
_VENV_PY = ROOT / "external" / "PRNT" / ".venv" / "Scripts" / "python.exe"
if _VENV_PY.exists() and Path(sys.executable).resolve() != _VENV_PY.resolve():
    raise SystemExit(subprocess.call([str(_VENV_PY), str(Path(__file__).resolve()), *sys.argv[1:]]))

SEEDS = tuple(f"SYN{i}" for i in range(1, 6))
HANDS = 40
REL_MIN = 0.02          # 中位相对提升门槛
PER_CAT_CAP = 40        # 每类别进训练标签的最大条数
PLANETS = {
    "c_mercury", "c_venus", "c_earth", "c_mars", "c_jupiter", "c_saturn",
    "c_uranus", "c_neptune", "c_pluto", "c_planet_x", "c_ceres", "c_eris",
}
SLOTS = ("j", "c", "v")  # joker / consumable / voucher

_PROBE = None
_CACHE: dict[tuple, tuple] = {}


def pools() -> tuple[list[str], list[str], list[str]]:
    from prnt import _fast

    keys = _fast.get_center_keys()
    jokers = [k for k in keys if k.startswith("j_")]
    vouchers = [k for k in keys if k.startswith("v_")]
    consumables: list[str] = []
    for k in keys:
        if not k.startswith("c_"):
            continue
        try:  # `c_base` 这种不是消耗品，引擎会拒绝
            _fast.combo_probe_ext([], [k], None, 1, 1, "S", False, True, True)
            consumables.append(k)
        except Exception:
            continue
    return jokers, consumables, vouchers


def probe(j=(), c=(), v=(), use: bool = True, low: bool = False, seed: str = SEEDS[0]) -> tuple:
    global _PROBE
    if _PROBE is None:
        from prnt import _fast

        _PROBE = _fast
    key = (tuple(j), tuple(c), tuple(v), use, low, seed)
    hit = _CACHE.get(key)
    if hit is None:
        hit = _PROBE.combo_probe_ext(
            list(j), list(c) or None, list(v) or None, HANDS, 1, seed, False, use, low
        )
        _CACHE[key] = hit
    return hit


def measure(side_a: dict, side_b: dict, use: bool) -> dict:
    """一对 (A, B) 在 5 个种子上的交互项。"""
    both = {s: tuple(side_a.get(s, ())) + tuple(side_b.get(s, ())) for s in SLOTS}
    per: list[dict] = []
    for seed in SEEDS:
        base = probe(seed=seed, use=use)[0]
        sa = probe(seed=seed, use=use, **side_a)[0]
        sb = probe(seed=seed, use=use, **side_b)[0]
        sab = probe(seed=seed, use=use, **both)[0]
        lift = sab - sa - sb + base
        per.append({
            "score_a": round(sa, 1), "score_b": round(sb, 1), "score_ab": round(sab, 1),
            "lift": round(lift, 1), "rel_lift": round(lift / max(1.0, abs(sab)), 4),
        })
    lifts = sorted(r["lift"] for r in per)
    rels = sorted(r["rel_lift"] for r in per)
    med_lift = lifts[len(lifts) // 2]
    med_rel = rels[len(rels) // 2]
    n_pos = sum(1 for r in per if r["lift"] > 0)
    return {
        "per_seed": per,
        "med_lift": round(med_lift, 1),
        "med_rel": round(med_rel, 4),
        "n_pos": n_pos,
        "ok": bool(n_pos == len(SEEDS) and med_rel >= REL_MIN and med_lift > 0),
    }


def _eval_pair(task: tuple) -> dict:
    cat, ka, a, kb, b = task
    side_a = {ka: (a,)}
    side_b = {kb: (b,)}
    variants = {}
    for use in ((True, False) if (a in PLANETS or b in PLANETS) else (True,)):
        variants["used" if use else "held"] = measure(side_a, side_b, use)
    best_name, best = max(variants.items(), key=lambda kv: (kv[1]["ok"], kv[1]["med_rel"]))
    return {
        "category": cat, "a": a, "b": b,
        "verdict": "ok" if best["ok"] else "no",
        "which": best_name,
        "med_lift": best["med_lift"], "med_rel": best["med_rel"], "n_pos": best["n_pos"],
        "variants": variants,
    }


def build_tasks(only: str | None) -> list[tuple]:
    jokers, consumables, vouchers = pools()
    tasks: list[tuple] = []
    if only in (None, "cons_joker"):
        tasks += [("cons_joker", "c", a, "j", b) for a in consumables for b in jokers]
    if only in (None, "voucher_joker"):
        tasks += [("voucher_joker", "v", a, "j", b) for a in vouchers for b in jokers]
    if only in (None, "cons_voucher"):
        tasks += [("cons_voucher", "c", a, "v", b) for a in consumables for b in vouchers]
    if only in (None, "voucher_voucher"):
        tasks += [("voucher_voucher", "v", a, "v", b) for a, b in itertools.combinations(vouchers, 2)]
    if only in (None, "cons_cons"):
        tasks += [("cons_cons", "c", a, "c", b) for a, b in itertools.combinations(consumables, 2)]
    return tasks


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None,
                    help="cons_joker|voucher_joker|cons_voucher|voucher_voucher|cons_cons")
    ap.add_argument("--procs", type=int, default=min(16, (os.cpu_count() or 4)))
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 对（调试用）")
    args = ap.parse_args()

    tasks = build_tasks(args.only)
    if args.limit:
        tasks = tasks[:args.limit]
    print(f"待扫 {len(tasks)} 对，{len(SEEDS)} 个种子/对，{args.procs} 进程", flush=True)

    t0 = time.time()
    rows: list[dict] = []
    if args.procs > 1 and len(tasks) > 200:
        import multiprocessing as mp

        with mp.Pool(args.procs) as pool:
            for i, row in enumerate(pool.imap_unordered(_eval_pair, tasks, chunksize=64), 1):
                rows.append(row)
                if i % 1000 == 0:
                    print(f"  {i}/{len(tasks)}  {time.time() - t0:.0f}s", flush=True)
    else:
        for i, t in enumerate(tasks, 1):
            rows.append(_eval_pair(t))
            if i % 500 == 0:
                print(f"  {i}/{len(tasks)}  {time.time() - t0:.0f}s", flush=True)

    by_cat = {
        c: {
            "n": sum(1 for r in rows if r["category"] == c),
            "n_ok": sum(1 for r in rows if r["category"] == c and r["verdict"] == "ok"),
        }
        for c in sorted({r["category"] for r in rows})
    }
    print(f"\n扫描完成 {len(rows)} 对，{time.time() - t0:.0f}s；分类通过：",
          {c: f"{v['n_ok']}/{v['n']}" for c, v in by_cat.items()}, flush=True)

    wide_path = ROOT / "logs" / "combos_wide.json"
    wide = {
        "hands": HANDS, "seeds": list(SEEDS), "rel_min": REL_MIN,
        "note": "交互项 = f(A+B)−f(A)−f(B)+f(∅)；5 种子全部同号为正且中位相对提升 ≥2% 才算通过。"
                "保守：漏得多错得少（成长型协同 / 塔罗默认目标没打中关键牌 都会测成 0）。",
        "n_pairs": len(rows), "by_category": by_cat,
        "rows": sorted(rows, key=lambda r: (-r["n_pos"], -r["med_rel"])),
    }
    if args.limit and wide_path.exists():  # 调试跑不覆盖全量结果
        wide_path.write_text(json.dumps(wide, ensure_ascii=False, indent=2), encoding="utf-8")
        print("（--limit 调试跑：只写 wide，不动训练标签）")
        return 0
    wide_path.write_text(json.dumps(wide, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"全量 → {wide_path}")

    # 把通过验证的按类别限量并进训练用的 combos_verified.json
    vpath = ROOT / "logs" / "combos_verified.json"
    merged = json.loads(vpath.read_text(encoding="utf-8")) if vpath.exists() else {"verified": []}
    kept: list[dict] = []
    for r in merged.get("verified", []):
        if r.get("category") in ("cons_joker", "voucher_joker", "cons_voucher",
                                 "voucher_voucher", "cons_cons"):
            continue  # 上一轮的宽扫结果，重扫后重新填
        r.setdefault("category", "joker_joker")
        kept.append(r)
    for cat in sorted(by_cat):
        good = sorted([r for r in rows if r["category"] == cat and r["verdict"] == "ok"],
                      key=lambda r: -r["med_rel"])
        for r in good[:PER_CAT_CAP]:
            kept.append({
                "a": r["a"], "b": r["b"], "kind": cat, "category": cat,
                "via": f"引擎暴力扫（{r['which']}，{r['n_pos']}/{len(SEEDS)} 种子同号）："
                       f"交互项 {r['med_lift']:+.0f}（{100 * r['med_rel']:+.1f}%）",
                "rel_lift": r["med_rel"], "score_lift": r["med_lift"],
            })
        print(f"  {cat}: 通过 {len(good)} 对 → 取前 {min(len(good), PER_CAT_CAP)} 并入训练标签")
    merged["verified"] = kept
    merged["n_verified"] = len(kept)
    merged["wide_categories"] = sorted(by_cat)
    vpath.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"训练标签 → {vpath}: {len(kept)} 对")

    for cat in sorted(by_cat):
        good = sorted([r for r in rows if r["category"] == cat and r["verdict"] == "ok"],
                      key=lambda r: -r["med_rel"])[:12]
        if not good:
            continue
        print(f"\n== {cat}（通过 {by_cat[cat]['n_ok']}）==")
        for r in good:
            print(f"  {r['a']:22s} × {r['b']:22s} 交互 {r['med_lift']:+9.0f} "
                  f"({100 * r['med_rel']:+5.1f}%) [{r['which']}] {r['n_pos']}/{len(SEEDS)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
