"""[v3 · 组合自动发现] 不给名单：自己挖小丑组合，在引擎里验证，然后把通过验证的组合交给训练用。

三步：
  1. **挖签名**（`joker/*.rs` 的 `fn xxx` + 分发表）：每个小丑「依赖什么」(`reads`) + 「提供什么」(`grants`)。
     - reads：`hand_type:Straight`、`hand_size:4`、`cards_added`、`joker:J_X`、`eternal`、`face`、
       `suit:Hearts`、`money`、`discard`、`rule_shortcut`（读 Shortcut 的规则）、`held_in_hand` …
     - grants：`rule_shortcut` / `rule_flush4` / `rule_smeared`（改判定的小丑）、`adds_cards`（往牌堆加牌）、
       `held_trigger`（Mime 让「手里生效」多触发一次）、`is_copy`（Blueprint/Brainstorm 复制右边那张）、
       `grows:chips|mult|xmult|extra`（会成长）
  2. **生成候选组合**：grant 满足 read；贴纸线单独一条（读 `eternal` 的小丑 × 会成长的别的小丑）。
  3. **引擎验证**（`_fast.combo_probe`）：跑 ∅ / A / B / A+B（贴纸线额外跑 `eternal=True`），
     交互项 = f(A+B) − f(A) − f(B) + f(∅)；「分数交互 > 2%」或「只在组合里才成长」都算通过。

输出 `logs/combos_verified.json`；训练侧拿它做「凑组合」的行为克隆标签（`combo_partner`）。
"""

from __future__ import annotations

import io
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PRNT_SRC = ROOT / "external" / "PRNT" / "src"
if str(PRNT_SRC) not in sys.path:
    sys.path.insert(0, str(PRNT_SRC))
_VENV_PY = ROOT / "external" / "PRNT" / ".venv" / "Scripts" / "python.exe"
if _VENV_PY.exists() and Path(sys.executable).resolve() != _VENV_PY.resolve():
    raise SystemExit(subprocess.call([str(_VENV_PY), str(Path(__file__).resolve()), *sys.argv[1:]]))

JOKER_DIR = ROOT / "external" / "jackdaw-v0.3.2" / "crates" / "jackdaw-core" / "src" / "joker"

READ_PATTERNS: list[tuple[str, str]] = [
    (r"has_hand\(HandType::(\w+)\)", "hand_type"),
    (r"full_hand\.len\(\)\s*==\s*(\d+)", "hand_size"),
    (r"has_joker_center\((?:jackdaw_data::centers::|centers::)?(\w+)\)", "joker"),
    (r"ability\.eternal", "eternal"),
    (r"ability\.(?:perishable|rental)", "sticker"),
    (r"cards_added", "cards_added"),
    (r"has_voucher|used_vouchers", "voucher"),
    (r"is_face\(", "face"),
    (r"Suit::(\w+)", "suit"),
    (r"gs\.dollars", "money"),
    (r"Kind::Discard|discards_left", "discard"),
    (r"\bsmeared\b", "rule_smeared"),
    (r"\bshortcut\b", "rule_shortcut"),
    (r"\bfour_fingers\b", "rule_flush4"),
    (r"held_in_hand", "held_in_hand"),
]
GROW_PATTERNS: list[tuple[str, str]] = [
    (r"grow_chips\(", "grows:chips"),
    (r"ability\.x_mult\s*\+=|ability\.caino_xmult|ability\.h_x_mult", "grows:xmult"),
    (r"ability\.mult\s*\+=|ability\.mult\s*-=", "grows:mult"),
    (r"set_extra_num\(", "grows:extra"),
]
RULE_GRANTS = {
    "j_shortcut": "rule_shortcut",
    "j_four_fingers": "rule_flush4",
    "j_smeared": "rule_smeared",
    "j_mime": "held_trigger",
}
COPY_KEYS = {"j_blueprint", "j_brainstorm"}
ADDS_CARDS_KEYS = {"j_certificate", "j_marble", "j_dna"}

GRANT_SATISFIES: dict[str, set[str]] = {
    "rule_shortcut": {"hand_type:Straight", "hand_type:StraightFlush", "rule_shortcut"},
    "rule_flush4": {"hand_type:Flush", "hand_type:Straight", "hand_type:StraightFlush", "rule_flush4"},
    "rule_smeared": {"suit:Hearts", "suit:Diamonds", "suit:Spades", "suit:Clubs", "rule_smeared"},
    "adds_cards": {"cards_added"},
    "held_trigger": {"held_in_hand"},
}
STICKER_PAIR_LIMIT = 26


def mine_signatures() -> dict[str, dict]:
    blocks: dict[str, str] = {}
    dispatch: dict[str, str] = {}
    for p in sorted(JOKER_DIR.glob("*.rs")):
        src = io.open(p, encoding="utf-8").read()
        for m in re.finditer(r"\n(?:pub )?fn (\w+)\(", src):
            nxt = re.search(r"\n(?:pub )?fn \w+\(", src[m.end():])
            end = m.end() + nxt.start() if nxt else len(src)
            blocks.setdefault(m.group(1), src[m.start():end])
        for m in re.finditer(r'"(j_[a-z0-9_]+)"\s*=>\s*(\w+)', src):
            dispatch[m.group(1)] = m.group(2)

    sig: dict[str, dict] = {}
    for key, fname in dispatch.items():
        blk = blocks.get(fname, "")
        reads: set[str] = set()
        grants: set[str] = set()
        for pat, tag in READ_PATTERNS:
            for m in re.finditer(pat, blk):
                reads.add(f"{tag}:{m.group(1)}" if m.groups() else tag)
        for pat, tag in GROW_PATTERNS:
            if re.search(pat, blk):
                grants.add(tag)
        if key in RULE_GRANTS:
            grants.add(RULE_GRANTS[key])
        if key in COPY_KEYS:
            grants.add("is_copy")
        if key in ADDS_CARDS_KEYS:
            grants.add("adds_cards")
        sig[key] = {"reads": sorted(reads), "grants": sorted(grants)}

    # 有些「改判定 / 复制 / 加牌」型小丑不走 joker/*.rs 的分发表（都在 scoring.rs / rules.rs 里
    # 用标志位实现的），给它们补上签名，否则组合图里少一整类边。
    for key, grant in RULE_GRANTS.items():
        sig.setdefault(key, {"reads": [], "grants": []})
        if grant not in sig[key]["grants"]:
            sig[key]["grants"] = sorted(set(sig[key]["grants"]) | {grant})
    for key in COPY_KEYS:
        sig.setdefault(key, {"reads": [], "grants": []})
        sig[key]["grants"] = sorted(set(sig[key]["grants"]) | {"is_copy"})
    for key in ADDS_CARDS_KEYS:
        sig.setdefault(key, {"reads": [], "grants": []})
        sig[key]["grants"] = sorted(set(sig[key]["grants"]) | {"adds_cards"})
    return sig


def candidate_pairs(sig: dict[str, dict]) -> list[dict]:
    pairs: list[dict] = []
    seen: set[tuple[str, str, str]] = set()

    def add(a: str, b: str, via: str, kind: str) -> None:
        if a == b:
            return
        key = (a, b, kind)
        if key in seen:
            return
        seen.add(key)
        pairs.append({"a": a, "b": b, "via": via, "kind": kind})

    for a, sa in sig.items():
        for grant in sa["grants"]:
            if grant == "is_copy":
                for b, sb in sig.items():
                    if b != a and sb["grants"]:
                        add(a, b, f"{a} 复制 → {b}", "copy")
                continue
            wanted = GRANT_SATISFIES.get(grant)
            if not wanted:
                continue
            for b, sb in sig.items():
                hit = wanted & set(sb["reads"])
                if hit:
                    add(a, b, f"{a} 给 {grant} → {b} 需要 {','.join(sorted(hit))}", "rule")
    growth = sorted(k for k, s in sig.items() if any(g.startswith("grows:") for g in s["grants"]))
    eternal_readers = sorted(k for k, s in sig.items() if "eternal" in s["reads"])
    for a in eternal_readers:
        for b in growth[:STICKER_PAIR_LIMIT]:
            add(a, b, f"{a} 读 eternal → {b}（永恒贴纸下不被毁）", "sticker")
    return pairs


def main() -> int:
    from prnt import _fast

    sig = mine_signatures()
    json.dump(sig, open(ROOT / "logs" / "joker_signatures.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    pairs = candidate_pairs(sig)
    print(f"签名 {len(sig)} 个小丑 → logs/joker_signatures.json；候选组合 {len(pairs)} 对")
    by_kind: dict[str, int] = {}
    for p in pairs:
        by_kind[p["kind"]] = by_kind.get(p["kind"], 0) + 1
    print("候选分类:", by_kind)

    HANDS = 40

    def probe(keys: tuple[str, ...], eternal: bool = False):
        return _fast.combo_probe(list(keys), HANDS, 1, "SYNERGY1", eternal)

    base = probe(())
    cache: dict[tuple[tuple[str, ...], bool], tuple] = {((), False): base}

    def get(keys: tuple[str, ...], eternal: bool = False):
        t = (tuple(sorted(keys)), eternal)
        if t not in cache:
            cache[t] = probe(keys, eternal)
        return cache[t]

    scored: list[dict] = []
    for p in pairs:
        a, b = p["a"], p["b"]
        sa, pa_, _, ga, ea = get((a,))
        sb, pb_, _, gb, eb = get((b,))
        sab, pab, _, gab, eab = get((a, b))
        score_lift = sab - sa - sb + base[0]
        phi_lift = pab - pa_ - pb_ + base[1]
        grew_only_together = ((b in gab) or (a in gab)) and (b not in ga) and (b not in gb)
        # 「组合是不是真的成立」：两张都得活到最后（Ceremonial Dagger 会把右边那张切了、
        # Madness 会随机毁一张 —— 那些是「牺牲」不是「协同」）
        alive_both = (a in eab) and (b in eab)
        row = {**p,
               "score_a": round(sa, 1), "score_b": round(sb, 1), "score_ab": round(sab, 1),
               "score_lift": round(score_lift, 1),
               "rel_lift": round(score_lift / max(1.0, abs(sab)), 4),
               "phi_lift": round(phi_lift, 3),
               "grew_only_together": bool(grew_only_together),
               "alive_both": bool(alive_both), "end_ab": eab, "grown_ab": gab}
        if p["kind"] == "sticker":
            s_et, _, _, _, e_et = get((a, b), True)
            row["score_ab_eternal"] = round(s_et, 1)
            row["eternal_gain"] = round(s_et - sab, 1)
            row["alive_both_eternal"] = bool((a in e_et) and (b in e_et))
        scored.append(row)

    def _is_good(r: dict) -> bool:
        if r["kind"] == "sticker":
            # 贴纸线只收「永恒贴纸让这对**变强**且两张都活着」的：
            # Madness + 永恒搭档 = 纯赚；Ceremonial Dagger 恰恰要「能被切」的弹药，
            # 给它永恒反而变差（eternal_gain < 0），那属于「牺牲型」不是协同，不收。
            return r.get("alive_both_eternal", False) and r.get("eternal_gain", 0.0) > 0
        if not r["alive_both"]:
            return False
        return r["rel_lift"] > 0.02 or r["grew_only_together"]

    scored.sort(key=lambda r: -(max(r["rel_lift"], 0.0)
                                + (0.5 if r.get("eternal_gain", 0) > 0 else 0.0)))
    verified = [r for r in scored if _is_good(r)]
    out = ROOT / "logs" / "combos_verified.json"
    out.write_text(json.dumps({
        "baseline": {"score": round(base[0], 1), "phi": round(base[1], 3)},
        "hands": HANDS, "n_candidates": len(pairs), "by_kind": by_kind,
        "n_verified": len(verified), "verified": verified, "all": scored,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n通过验证 {len(verified)} / {len(pairs)} → {out}\n")
    for r in verified[:30]:
        extra = f"  eternal 增益 {r['eternal_gain']:+.0f}" if r.get("eternal_gain") else ""
        print(f"  [{r['kind']:7s}] {r['a']:18s} + {r['b']:18s} 分差 {r['score_lift']:+8.0f}"
              f" ({100 * r['rel_lift']:+5.1f}%) Φ差 {r['phi_lift']:+.2f}"
              f"{'  [只在组合里成长]' if r['grew_only_together'] else ''}{extra}")
        print(f"            via {r['via']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
