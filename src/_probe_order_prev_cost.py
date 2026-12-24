"""[诊断] 顺序预览会摊多少开销：有多少比例的步「手里有位置敏感小丑」（只有那时才算）。"""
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

from prnt.env import FastBalatroVecEnv, center_keys  # noqa: E402
from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat  # noqa: E402
from prnt.seeds import SPLIT_MAP  # noqa: E402

POSITIONAL = {"j_blueprint", "j_brainstorm", "j_hanging_chad", "j_photograph", "j_ceremonial"}


def main() -> int:
    keys = center_keys()
    want = {i + 1 for i, k in enumerate(keys) if k in POSITIONAL}
    ck = torch.load(ROOT / "logs" / "ckpt_v3_s5_latest.pt", map_location="cpu", weights_only=False)
    model = BalatroEntityNet(ModelConfig(**ck["model_config"]))
    load_state_dict_compat(model, {k.removeprefix("_orig_mod."): v for k, v in ck["model"].items()})
    model.eval()
    device = torch.device("cpu")

    seeds = list(SPLIT_MAP["FINAL-3000"])[:64]
    env = FastBalatroVecEnv(32, back_keys=["b_red"], stakes=[8], num_threads=8, auto_reset=True)
    b = env.reset(seeds=seeds[:32])
    tot = 0
    hit = 0
    for _ in range(400):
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
        acts = logits.argmax(dim=-1).numpy().astype(np.int64)
        b = env.step(acts)
        jc = b.tok_center[:, 16:28]
        jv = b.tok_valid[:, 16:28]
        for i in range(32):
            tot += 1
            if set(int(x) for x in jc[i][jv[i]]) & want:
                hit += 1
    print(f"位置敏感小丑在手的步占比: {100 * hit / max(1, tot):.2f}%  ({hit}/{tot})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
