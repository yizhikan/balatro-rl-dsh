"""[诊断 · v3.2] 「商店开局练习」到底值不值得练？（对应 `--bp-shop-mix`）

做法：用当前 ckpt 贪心打金注局，在 ante>=4 时抓两类快照：
  ① 商店阶段（phase 3）= 练习池里的「shop」条目
  ② 选盲注阶段（phase 0）= 练习池里的「blind」条目
然后把每个快照 restore 进一个干净 env，贪心打到结束，量**从这类状态出发的胜率/最终底注**。

判读：
  - shop 开局的胜率明显更高（更容易）⇒ 练它是浪费预算，应该把 bp-shop-mix 调低；
  - 两端差不多 ⇒ 配比不是瓶颈，得看别的旋钮（boss_swap / ADR / PLR 温度）。

用法： python src/_probe_shop_vs_blind_start.py <ckpt> [抓多少条]
"""
from __future__ import annotations

import subprocess
import sys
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


def load(path: Path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = BalatroEntityNet(ModelConfig(**ck["model_config"]))
    load_state_dict_compat(m, {k.removeprefix("_orig_mod."): v for k, v in ck["model"].items()})
    return m.to(device).eval(), device


def forward(model, device, b, idx=None):
    idx = np.arange(b.global_feats.shape[0]) if idx is None else idx
    with torch.inference_mode():
        return model(
            torch.from_numpy(b.global_feats[idx]).to(device),
            torch.from_numpy(b.tok_valid[idx]).to(device),
            torch.from_numpy(b.tok_kind[idx]).to(device),
            torch.from_numpy(b.tok_center[idx]).to(device),
            torch.from_numpy(b.tok_slot[idx]).to(device),
            torch.from_numpy(b.tok_feats[idx]).to(device),
            torch.from_numpy(b.play_previews[idx]).to(device),
            torch.from_numpy(b.action_mask[idx]).to(device),
        )[0].float().cpu().numpy()


def collect(model, device, want: int = 24, ante_only: int = 0) -> dict[str, list[str]]:
    """抓两类快照（各 want 条）。ante_only>0 时只在那个底注抓（默认 4，避免底注不同造成混淆）。"""
    seeds = list(SPLIT_MAP["DEV-500"])[:32]
    env = FastBalatroVecEnv(32, back_keys=["b_red"], stakes=[8], num_threads=8, auto_reset=True)
    b = env.reset(seeds=seeds)
    out: dict[str, list[str]] = {"shop": [], "blind": []}
    for _ in range(1200):
        acts = forward(model, device, b).argmax(axis=-1).astype(np.int64)
        ph = np.argmax(b.global_feats[:, :7], axis=1)
        ante = np.rint(b.global_feats[:, 8] * 8.0).astype(int)
        ok_ante = (ante == ante_only) if ante_only else (ante >= 4)
        for i in np.flatnonzero(ok_ante):
            i = int(i)
            kind = "shop" if ph[i] == 3 else ("blind" if ph[i] == 0 else None)
            if kind is None or len(out[kind]) >= want:
                continue
            out[kind].append(env.snapshot_env(i))
        if len(out["shop"]) >= want and len(out["blind"]) >= want:
            break
        b = env.step(acts)
    return out


def play_from(model, device, snaps: list[str], stake: int = 8,
              resample: bool = False) -> tuple[float, float]:
    """把每条快照 restore 进一个 env，贪心打到结束。

    resample=False：保留快照里的牌序/PRNG ⇒ **原样重放**（等于问「那一局原来赢没赢」）。
    resample=True ：换一副牌序 + 新 PRNG（和训练里练球的做法一致）。
    """
    n = len(snaps)
    if n == 0:
        return 0.0, 0.0
    env = FastBalatroVecEnv(n, back_keys=["b_red"], stakes=[stake], num_threads=8,
                            auto_reset=False)
    env.reset(seeds=list(SPLIT_MAP["DEV-500"])[:n])
    for i, s in enumerate(snaps):
        env.restore_and_encode(i, s, (7000 + i) if resample else None)
    b = env._batch
    done = np.zeros(n, dtype=bool)
    won = np.zeros(n, dtype=bool)
    ante = np.ones(n, dtype=np.float32)
    for _ in range(3000):
        idx = np.flatnonzero(~done)
        if idx.size == 0:
            break
        acts = np.zeros(n, dtype=np.int64)
        acts[idx] = forward(model, device, b, idx).argmax(axis=-1).astype(np.int64)
        b = env.step(acts)
        newly = (~done) & (b.terminated | b.truncated)
        if bool(newly.any()):
            won[newly] = b.ep_won[newly]
            ante[newly] = b.ep_ante[newly]
            done |= newly
    return float(won.mean()), float(ante.mean())


def main() -> int:
    ck = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "logs" / "ckpt_v31_s3.pt"
    want = int(sys.argv[2]) if len(sys.argv) > 2 else 24
    ante_only = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    resample = bool(int(sys.argv[4])) if len(sys.argv) > 4 else False
    model, device = load(ck)
    snaps = collect(model, device, want, ante_only)
    tag = f"ante={ante_only}" if ante_only else "ante>=4"
    print(f"检查点 {ck}（{tag}，各抓 {want} 条，resample={resample}）")
    for kind in ("shop", "blind"):
        ws, ant = play_from(model, device, snaps[kind], resample=resample)
        print(f"  {kind:<5} 开局（n={len(snaps[kind])}）: 胜率 {100 * ws:5.1f}%  最终底注 {ant:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
