"""[一次性] 给 stages_v3 的 S3–S7 加「专家 BC 系数逐阶段衰减」的覆盖参数。"""
from __future__ import annotations

import io
from pathlib import Path

P = Path(__file__).resolve().parent / "train_stages.py"
s = io.open(P, encoding="utf-8").read()

pairs = [
    ('"--ent-tac", "0.0015", "--ent-mac", "0.0015"] + V3_FAIL_DRIVEN,',
     '"--ent-tac", "0.0015", "--ent-mac", "0.0015",\n'
     '                  "--expert-bc-coef", "0.03"] + V3_FAIL_DRIVEN,'),
    ('"--total-steps", "120000000",\n'
     '                  "--lr-muon", "2.5e-4", "--lr-adam", "1.25e-4",\n'
     '                  "--ent-tac", "0.0015", "--ent-mac", "0.0015", *ev,\n'
     '                  "--eval-stake", "8",\n'
     '                  "--lr-plateau-patience", "10", "--lr-min-scale", "0.25"] + V3_FAIL_DRIVEN,',
     '"--total-steps", "120000000",\n'
     '                  "--lr-muon", "2.5e-4", "--lr-adam", "1.25e-4",\n'
     '                  "--ent-tac", "0.0015", "--ent-mac", "0.0015", *ev,\n'
     '                  "--eval-stake", "8",\n'
     '                  "--expert-bc-coef", "0.02",\n'
     '                  "--lr-plateau-patience", "10", "--lr-min-scale", "0.25"] + V3_FAIL_DRIVEN,'),
    ('"--total-steps", "200000000",\n'
     '                  "--lr-muon", "2.5e-4", "--lr-adam", "1.25e-4",\n'
     '                  "--ent-tac", "0.0015", "--ent-mac", "0.0015", *ev,\n'
     '                  "--eval-stake", "8",\n'
     '                  "--lr-plateau-patience", "10", "--lr-min-scale", "0.25"] + V3_FAIL_DRIVEN,',
     '"--total-steps", "200000000",\n'
     '                  "--lr-muon", "2.5e-4", "--lr-adam", "1.25e-4",\n'
     '                  "--ent-tac", "0.0015", "--ent-mac", "0.0015", *ev,\n'
     '                  "--eval-stake", "8",\n'
     '                  "--expert-bc-coef", "0.01",\n'
     '                  "--lr-plateau-patience", "10", "--lr-min-scale", "0.25"] + V3_FAIL_DRIVEN,'),
    ('"--lr-plateau-patience", "12", "--lr-min-scale", "0.25"] + V3_FAIL_DRIVEN,',
     '"--expert-bc-coef", "0.01",\n'
     '                  "--lr-plateau-patience", "12", "--lr-min-scale", "0.25"] + V3_FAIL_DRIVEN,'),
    ('"--lr-plateau-patience", "14", "--lr-min-scale", "0.25"] + V3_FAIL_DRIVEN,',
     '"--expert-bc-coef", "0.0",   # S7 长尾：完全交给 RL 自己\n'
     '                  "--lr-plateau-patience", "14", "--lr-min-scale", "0.25"] + V3_FAIL_DRIVEN,'),
]

for old, new in pairs:
    n = s.count(old)
    if n != 1:
        raise SystemExit(f"anchor count {n} != 1 for {old[:60]!r}")
    s = s.replace(old, new)

io.open(P, "w", encoding="utf-8", newline="").write(s)
print("ok: 阶段 BC 系数已逐级衰减 (S1/S2 0.05 → S3 0.03 → S4 0.02 → S5/S6 0.01 → S7 0)")
