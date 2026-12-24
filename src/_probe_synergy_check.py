"""Check which interaction measure separates known combos (multi-seed)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "external" / "PRNT" / "src"))

from prnt import _fast  # noqa: E402

SEEDS = tuple(f"SYN{i}" for i in range(1, 7))
HANDS = 40
cache: dict[tuple, tuple] = {}


def p(j=(), c=(), v=(), use=True, low=False, seed=SEEDS[0]):
    key = (tuple(j), tuple(c), tuple(v), use, low, seed)
    if key not in cache:
        cache[key] = _fast.combo_probe_ext(
            list(j), list(c) or None, list(v) or None, HANDS, 1, seed, False, use, low
        )
    return cache[key]


def measure(side_a, side_b, use=True, low=False):
    both = {s: tuple(side_a.get(s, ())) + tuple(side_b.get(s, ())) for s in ("j", "c", "v")}
    rows = []
    for seed in SEEDS:
        base = p(seed=seed, use=use, low=low)[0]
        a = p(seed=seed, use=use, low=low, **side_a)[0]
        b = p(seed=seed, use=use, low=low, **side_b)[0]
        ab = p(seed=seed, use=use, low=low, **both)[0]
        lift = ab - a - b + base
        import math

        log_lift = math.log1p(ab) - math.log1p(a) - math.log1p(b) + math.log1p(base)
        rows.append((lift, log_lift, ab))
    add = sorted(r[0] for r in rows)
    log = sorted(r[1] for r in rows)
    med = lambda xs: xs[len(xs) // 2]  # noqa: E731
    pos_log = sum(1 for r in rows if r[1] > 0)
    pos_add = sum(1 for r in rows if r[0] > 0)
    rel = sorted(r[0] / max(1.0, abs(r[2])) for r in rows)
    return {
        "med_lift": round(med(add), 1),
        "med_log": round(med(log), 3),
        "med_rel": round(med(rel), 3),
        "pos": f"{pos_add}/{pos_log}",
    }


CASES = [
    ("baron+mime (应强正)", {"j": ("j_baron",)}, {"j": ("j_mime",)}, True),
    ("sun+onyx (应负)", {"c": ("c_sun",)}, {"j": ("j_onyx_agate",)}, True),
    ("sun+bloodstone (应正)", {"c": ("c_sun",)}, {"j": ("j_bloodstone",)}, True),
    ("jupiter+observatory held (应正)", {"c": ("c_jupiter",)}, {"v": ("v_observatory",)}, False),
    ("blueprint+square (应正)", {"j": ("j_blueprint",)}, {"j": ("j_square",)}, True),
    ("random: runner+castle (应≈0)", {"j": ("j_runner",)}, {"j": ("j_castle",)}, True),
    ("random: sun+greedy (应≈0/负)", {"c": ("c_sun",)}, {"j": ("j_greedy_joker",)}, True),
]

for name, a, b, use in CASES:
    print(f"{name:42s} {measure(a, b, use=use, low=False)}  low_roll: {measure(a, b, use=use, low=True)}")
