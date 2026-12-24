"""[诊断] 换位动作用得对不对：按「手里有没有顺序敏感的小丑」分组看换位率。

顺序敏感名单（引擎语义，不是我的策略）：
  复制右边 → j_blueprint / j_brainstorm
  最先打出的牌重复触发 → j_hanging_chad / j_dusk(最后一张) / j_mime(手里生效再触发)
  位置影响计分顺序 → j_card_sharp(已经打出过的牌) 等
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from collections import Counter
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

ORDER_SENSITIVE = {
    "j_blueprint", "j_brainstorm", "j_hanging_chad", "j_dusk", "j_mime",
    "j_certificate", "j_hallucination", "j_cartomancer",
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--seeds", type=int, default=100)
    ap.add_argument("--stake", type=int, default=8)
    args = ap.parse_args()

    keys = center_keys()
    want = {i + 1 for i, k in enumerate(keys) if k in ORDER_SENSITIVE}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = BalatroEntityNet(ModelConfig(**ck["model_config"]))
    load_state_dict_compat(model, {k.removeprefix("_orig_mod."): v for k, v in ck["model"].items()})
    model.to(device).eval()

    seeds = list(SPLIT_MAP["FINAL-3000"])[: args.seeds]
    stat = Counter()
    for off in range(0, len(seeds), 48):
        chunk = seeds[off : off + 48]
        k = len(chunk)
        env = FastBalatroVecEnv(num_envs=k, back_keys=["b_red"], stakes=[args.stake],
                                num_threads=min(12, k), auto_reset=False)
        batch = env.reset(seeds=chunk)
        fin = np.zeros(k, dtype=np.bool_)
        while not bool(fin.all()):
            act_idx = np.flatnonzero(~fin)
            jc = batch.tok_center[act_idx, 16:28]
            jv = batch.tok_valid[act_idx, 16:28]
            has = np.array([bool(set(jc[i][jv[i]]) & want) for i in range(len(act_idx))])
            with torch.inference_mode():
                logits = model(
                    torch.from_numpy(batch.global_feats[act_idx]).to(device),
                    torch.from_numpy(batch.tok_valid[act_idx]).to(device),
                    torch.from_numpy(batch.tok_kind[act_idx]).to(device),
                    torch.from_numpy(batch.tok_center[act_idx]).to(device),
                    torch.from_numpy(batch.tok_slot[act_idx]).to(device),
                    torch.from_numpy(batch.tok_feats[act_idx]).to(device),
                    torch.from_numpy(batch.play_previews[act_idx]).to(device),
                    torch.from_numpy(batch.action_mask[act_idx]).to(device),
                    None,
                )[0]
            acts = np.zeros(k, dtype=np.int64)
            acts[act_idx] = logits.argmax(dim=-1).cpu().numpy()
            for pos, i in enumerate(act_idx):
                a = int(acts[i])
                sw = 1333 <= a < 1359
                stat["steps_sens" if has[pos] else "steps_plain"] += 1
                if sw:
                    stat["swap_sens" if has[pos] else "swap_plain"] += 1
            batch = env.step(acts)
            fin |= batch.terminated | batch.truncated

    print(f"ckpt={args.ckpt.name} seeds={args.seeds} stake={args.stake}")
    for tag in ("sens", "plain"):
        s, w = stat[f"steps_{tag}"], stat[f"swap_{tag}"]
        print(f"  {'手里有顺序敏感小丑' if tag == 'sens' else '没有顺序敏感小丑'}: "
              f"步数 {s:,}  换位 {w:,}  ({100 * w / max(1, s):.2f}% 的步在换位)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
