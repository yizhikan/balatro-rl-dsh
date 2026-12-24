import io

p = "src/train_stages.py"
s = io.open(p, encoding="utf-8").read()

reps = [
    ('    p.add_argument("--recipe", choices=("v1", "v2", "v2-shared", "v3"), default="v2")',
     '    p.add_argument("--recipe", choices=("v1", "v2", "v2-shared", "v3", "v3.1"), default="v2")'),
    ('    if args.recipe == "v3" and args.to_stage == 6:\n        args.to_stage = 7  # v3 有 7 个阶段（S7 = stake-8 长尾）',
     '    if args.recipe in ("v3", "v3.1") and args.to_stage == 6:\n        args.to_stage = 7  # v3/v3.1 有 7 个阶段（S7 = stake-8 长尾）'),
    ('    if args.recipe == "v3" and int(args.train_seeds) == 1 and int(args.seed) != 42:',
     '    if args.recipe in ("v3", "v3.1") and int(args.train_seeds) == 1 and int(args.seed) != 42:'),
    ('        else f"stages_v3_state{_seed_suffix}.json"',
     '        else (f"stages_v31_state{_seed_suffix}.json" if args.recipe == "v3.1"\n'
     '              else f"stages_v3_state{_seed_suffix}.json")'),
    ('        if args.recipe == "v3":\n            chains = []',
     '        if args.recipe in ("v3", "v3.1"):\n            chains = []'),
    ('                    root = RUNS / "v3" / deck',
     '                    _ver = "v31" if args.recipe == "v3.1" else "v3"\n'
     '                    root = RUNS / _ver / deck'),
    ('                        backs=deck, stages=stages_v3(deck), run_root=root,\n'
     '                        label=f"{tag}/", log_prefix=f"v3_{tag}_", seed=seed,',
     '                        backs=deck,\n'
     '                        stages=(stages_v31(deck) if args.recipe == "v3.1" else stages_v3(deck)),\n'
     '                        run_root=root, label=f"{tag}/", log_prefix=f"{_ver}_{tag}_", seed=seed,'),
    ('    common: list[str] = BASE_COMMON + (\n'
     '        V1_MODEL if args.recipe == "v1" else V2_MODEL if args.recipe in ("v2", "v2-shared") else V3_MODEL\n'
     '    )',
     '    common: list[str] = BASE_COMMON + (\n'
     '        V1_MODEL if args.recipe == "v1"\n'
     '        else V2_MODEL if args.recipe in ("v2", "v2-shared")\n'
     '        else (V3_MODEL + V31_EXTRA if args.recipe == "v3.1" else V3_MODEL)\n'
     '    )'),
    ('    if args.recipe == "v3" and (args.train_seeds > 1 or int(args.seed) != 42):',
     '    if args.recipe in ("v3", "v3.1") and (args.train_seeds > 1 or int(args.seed) != 42):'),
]

for a, b in reps:
    n = s.count(a)
    print(n, repr(a.splitlines()[0][:70]))
    s = s.replace(a, b)

io.open(p, "w", encoding="utf-8", newline="\n").write(s)
print("done")
