import io

p = "external/PRNT/src/prnt/train.py"
s = io.open(p, encoding="utf-8").read()

reps = [
    ('    ep_start = np.zeros(cfg.num_envs, dtype=np.int32)',
     '    ep_start = np.zeros(cfg.num_envs, dtype=np.int32)\n'
     '    # [v3.1] 专职 reroll 练习：标记哪个 env 下一步是「能重掷 Boss」的决策点\n'
     '    reroll_state = np.zeros(cfg.num_envs, dtype=bool)'),
    ('                    if cfg.reroll_practice_prob > 0.0:',
     '                    if cfg.reroll_practice_prob > 0.0 or cfg.reroll_practice_envs > 0:'),
    ('            "reroll_practice_hits": reroll_practice_hits,',
     '            "reroll_practice_hits": reroll_practice_hits,\n'
     '            "reroll_force_hits": reroll_force_hits,'),
    ('                reroll_practice_hits = _seg["reroll_practice_hits"]',
     '                reroll_practice_hits = _seg["reroll_practice_hits"]\n'
     '                reroll_force_hits = _seg["reroll_force_hits"]'),
    ('                "reroll_practice": float(reroll_practice_hits),',
     '                "reroll_practice": float(reroll_practice_hits),\n'
     '                "reroll_force": float(reroll_force_hits),'),
    ('    p.add_argument("--reroll-practice-prob", type=float, default=0.0)',
     '    p.add_argument("--reroll-practice-prob", type=float, default=0.0)\n'
     '    p.add_argument("--reroll-practice-envs", type=int, default=0)\n'
     '    p.add_argument("--reroll-practice-force-prob", type=float, default=0.0)'),
    ('        reroll_practice_prob=args.reroll_practice_prob,',
     '        reroll_practice_prob=args.reroll_practice_prob,\n'
     '        reroll_practice_envs=args.reroll_practice_envs,\n'
     '        reroll_practice_force_prob=args.reroll_practice_force_prob,'),
]
for a, b in reps:
    n = s.count(a)
    print(n, a.strip()[:64])
    s = s.replace(a, b)
io.open(p, "w", encoding="utf-8", newline="\n").write(s)
print("done")
