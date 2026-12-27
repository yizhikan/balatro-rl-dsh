"""[只读] v4 长链体检第二步：完整 config / master.log / launch.log 里的告警与 EVAL / init 权重元数据 / 指标序列。"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

ROOT = Path("/root/balatro-rl")
CHAIN = ROOT / "runs/v4/final_v40_long_chain_refined_to1300m"
STAGEA = CHAIN / "stageA_50gold_lr6250e_800u"


def sh(c: str, n: int = 4000) -> str:
    try:
        return subprocess.run(c, shell=True, capture_output=True, text=True, timeout=120).stdout.strip()[:n]
    except Exception as e:  # noqa: BLE001
        return f"<err {e}>"


print("== master.log ==")
print((CHAIN / "master.log").read_text(encoding="utf-8", errors="replace") if (CHAIN / "master.log").exists() else "(缺)")

print("\n== stageA config 全文（去掉 expert_keys）==")
c = json.loads((STAGEA / "config.json").read_text(encoding="utf-8"))
c.pop("expert_keys", None)
print(json.dumps(c, ensure_ascii=False, indent=0)[:3200])

print("\n== launch.log 里的告警 / resume / teacher / 启动行 ==")
log = (STAGEA / "launch.log").read_text(encoding="utf-8", errors="replace").splitlines()
keys = ("[resume]", "[warn]", "warn", "⚠️", "[teacher]", "Traceback", "panicked", "panic", "OOM",
        "model_config", "[guard]", "Early", "early", "Error", "error")
hits = [ln for ln in log if any(k in ln for k in keys)]
print("\n".join(hits[-25:]) if hits else "(没有告警行)")

print("\n== EVAL 行 ==")
ev = [ln for ln in log if "EVAL" in ln]
print("\n".join(ev[-6:]) if ev else "(还没 eval —— eval_every=50, 共 54 行)")

print("\n== launch.log 尾部 4 行 ==")
print("\n".join(log[-4:])[:1500])

print("\n== init_noopt.pt 元数据 ==")
print(sh(
    "/root/miniconda3/bin/python -c \""
    "import torch;ck=torch.load('/root/balatro-rl/runs/v4/final_v40_long_chain_refined_to1300m/init_noopt.pt',map_location='cpu',weights_only=False);"
    "print('keys=',sorted(ck));"
    "print('step=',ck.get('global_step'),'upd=',ck.get('update_idx'),'best_wr=',ck.get('best_win_rate'));"
    "print('model_config=',ck.get('model_config'));"
    "print('has model=', 'model' in ck, 'ema=', 'ema' in ck)\""))
