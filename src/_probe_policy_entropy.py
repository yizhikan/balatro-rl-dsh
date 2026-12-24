"""[诊断] 训练里的 `ent_tac` 低，是「策略真的更尖」还是「训练状态分布变了（练习局/商店占比）」？

做法：拿**同一步数**的两个 checkpoint（v3 的 S3 与 v3.1 的 S3，都是 64.5M），
在同一批 DEV 种子上跑**完整局**（stake 8，greedy 策略），量它自己这套分布上的策略熵。
这样就去掉了「练习局占比 / 商店占比」的干扰。
"""

from __future__ import annotations

import sys
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PRNT_SRC = ROOT / "external" / "PRNT" / "src"
if str(PRNT_SRC) not in sys.path:
    sys.path.insert(0, str(PRNT_SRC))
_VENV_PY = ROOT / "external" / "PRNT" / ".venv" / "Scripts" / "python.exe"
if _VENV_PY.exists() and Path(_VENV_PY).resolve() != Path(sys.executable).resolve():
    raise SystemExit(subprocess.call([str(_VENV_PY), str(Path(__file__).resolve()), *sys.argv[1:]]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from prnt.env import FastBalatroVecEnv  # noqa: E402
from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat  # noqa: E402
from prnt.seeds import SPLIT_MAP  # noqa: E402

CKPTS = {"v3 S3 (64.5M)": ROOT / "logs" / "ckpt_v3_s3.pt",
         "v3.1 S3 (64.5M)": ROOT / "logs" / "ckpt_v31_s3.pt"}


def _ckpts_from_argv(argv: list[str]) -> dict[str, Path]:
    """不传参时用上面两个 S3；传参则按路径直接量（可以直接给 runs/…/latest.pt）。"""
    if not argv:
        return CKPTS
    out: dict[str, Path] = {}
    for a in argv:
        p = Path(a)
        out[p.parent.name + "/" + p.name] = p
    return out


def entropy_of(ckpt: Path, seeds: list[str], steps: int = 500) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    mcfg = ModelConfig(**ck["model_config"])
    model = BalatroEntityNet(mcfg)
    load_state_dict_compat(model, {k.removeprefix("_orig_mod."): v for k, v in ck["model"].items()})
    model.to(device).eval()

    n = 32
    env = FastBalatroVecEnv(n, back_keys=["b_red"], stakes=[8], num_threads=8, auto_reset=True)
    b = env.reset(seeds=seeds[:n])
    tac_e, mac_e = [], []
    wins = 0
    ant = []
    for _ in range(steps):
        with torch.inference_mode():
            logits = model(
                torch.from_numpy(b.global_feats).to(device),
                torch.from_numpy(b.tok_valid).to(device),
                torch.from_numpy(b.tok_kind).to(device),
                torch.from_numpy(b.tok_center).to(device),
                torch.from_numpy(b.tok_slot).to(device),
                torch.from_numpy(b.tok_feats).to(device),
                torch.from_numpy(b.play_previews).to(device),
                torch.from_numpy(b.action_mask).to(device),
                None,
            )[0]
            lp = torch.log_softmax(logits.float(), dim=-1)
            p = lp.exp()
            ent = -(p * lp.clamp(min=-100.0)).sum(dim=-1).cpu().numpy()
        acts = lp.argmax(dim=-1).cpu().numpy().astype(np.int64)
        mac = b.is_macro.astype(bool)
        tac_e.append(ent[~mac])
        mac_e.append(ent[mac])
        b = env.step(acts)
        done = b.terminated | b.truncated
        for i in np.flatnonzero(done):
            wins += int(bool(b.ep_won[int(i)]))
            ant.append(float(b.ep_ante[int(i)]))
    te = np.concatenate(tac_e) if tac_e else np.zeros(1)
    me = np.concatenate(mac_e) if mac_e else np.zeros(1)
    return {"ent_tac": float(te.mean()), "ent_mac": float(me.mean()),
            "n_tac": int(te.size), "wins": wins, "eps": len(ant),
            "ante": float(np.mean(ant)) if ant else 0.0}


def main() -> int:
    seeds = list(SPLIT_MAP["FINAL-3000"])
    for tag, p in _ckpts_from_argv(sys.argv[1:]).items():
        if not p.exists():
            print(tag, "缺 ckpt")
            continue
        r = entropy_of(p, seeds)
        print(f"{tag:16s} 完整局上的策略熵 ent_tac={r['ent_tac']:.3f} ent_mac={r['ent_mac']:.3f}  "
              f"(n_tac={r['n_tac']:,})  胜 {r['wins']}/{r['eps']}  均 ante {r['ante']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
