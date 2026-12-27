import re
from pathlib import Path
p = Path("/root/balatro-rl/runs/v4/v40_unfrozen_lowlr_chain_new1p3b/stageD_875gold_2000u/launch.log")
lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
ev = [l for l in lines if "EVAL" in l]
print("EVAL lines:", len(ev))
for l in ev[:2]:
    print("  SAMPLE:", l[:260])
for l in ev[-10:]:
    print("  ", l[:240])
print("--- tail ---")
for l in lines[-18:]:
    print("  ", l[:200])
