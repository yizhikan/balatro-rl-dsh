"""测「roll 开局」到底值不值：价值头能不能提前预判这一局会不会输？

做法：固定 seed 集、贪心走完整局，记录
  - 开局第 0 步（选盲注）时 critic 的公共信息估值 v_mac（**不带 priv**，因为真人/选手
    在开局看不到牌堆顺序，用带 priv 的估值等于偷看 = 不公平）
  - 第一次进商店时的估值
  - 最终是否通关
然后算 AUC（估值 vs 通关）、以及「按开局估值筛掉最差的 q% → 通过率提升多少」，
从而给出「允许重开 k 次」时的期望胜率。

用法： python src/roll_analysis.py --ckpt runs/v2/b_red/stage5/latest.pt --seeds 500 --stake 8
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PRNT_SRC = ROOT / "external" / "PRNT" / "src"
if str(PRNT_SRC) not in sys.path:
    sys.path.insert(0, str(PRNT_SRC))

_VENV_PY = ROOT / "external" / "PRNT" / ".venv" / "Scripts" / "python.exe"
if _VENV_PY.exists() and Path(sys.executable).resolve() != _VENV_PY.resolve():
    raise SystemExit(subprocess.call([str(_VENV_PY), str(Path(__file__).resolve()), *sys.argv[1:]]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from prnt.env import FastBalatroVecEnv  # noqa: E402
from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat  # noqa: E402
from prnt.seeds import SPLIT_MAP  # noqa: E402


def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Mann-Whitney AUC（labels 为 0/1）。"""
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]))
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, order.size + 1)
    r_pos = ranks[: pos.size].sum()
    return float((r_pos - pos.size * (pos.size + 1) / 2) / (pos.size * neg.size))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--split", default="FINAL-3000")
    ap.add_argument("--seeds", type=int, default=500)
    ap.add_argument("--back", default="b_red")
    ap.add_argument("--stake", type=int, default=8)
    ap.add_argument("--batch-envs", type=int, default=128)
    ap.add_argument("--num-threads", type=int, default=12)
    ap.add_argument("--ema", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = BalatroEntityNet(ModelConfig(**ck["model_config"]))
    state = ck["ema"] if (args.ema and "ema" in ck) else ck["model"]
    load_state_dict_compat(model, {k.removeprefix("_orig_mod."): v for k, v in state.items()})
    model.to(device).eval()

    seeds = list(SPLIT_MAP[args.split])[: args.seeds]
    v0_all: list[float] = []
    vshop_all: list[float] = []
    vboss_all: dict[int, list[float]] = {1: [], 2: [], 3: [], 4: []}
    step_boss_all: dict[int, list[float]] = {1: [], 2: [], 3: [], 4: []}
    won_all: list[bool] = []
    ante_all: list[float] = []
    len_all: list[float] = []

    t0 = time.perf_counter()
    off = 0
    while off < len(seeds):
        chunk = seeds[off : off + args.batch_envs]
        k = len(chunk)
        env = FastBalatroVecEnv(
            num_envs=k,
            back_keys=[args.back],
            stakes=[args.stake],
            num_threads=min(args.num_threads, k),
            auto_reset=False,
        )
        batch = env.reset(seeds=chunk)
        v0 = np.full(k, np.nan)
        vshop = np.full(k, np.nan)
        # [新增] 打完第 k 个 Boss、进商店那一刻（`ep_rounds >= 3k` 且 phase == 3）
        boss_k = (1, 2, 3, 4)
        vboss = {b: np.full(k, np.nan) for b in boss_k}
        step_boss = {b: np.full(k, -1.0) for b in boss_k}
        finished = np.zeros(k, dtype=np.bool_)
        won = np.zeros(k, dtype=np.bool_)
        ante = np.ones(k, dtype=np.float32)
        total_steps = np.full(k, -1.0)
        step_no = 0

        def score(idx: np.ndarray, want_mac: bool) -> np.ndarray:
            with torch.inference_mode():
                g = torch.from_numpy(batch.global_feats[idx]).to(device)
                out = model(
                    g,
                    torch.from_numpy(batch.tok_valid[idx]).to(device),
                    torch.from_numpy(batch.tok_kind[idx]).to(device),
                    torch.from_numpy(batch.tok_center[idx]).to(device),
                    torch.from_numpy(batch.tok_slot[idx]).to(device),
                    torch.from_numpy(batch.tok_feats[idx]).to(device),
                    torch.from_numpy(batch.play_previews[idx]).to(device),
                    torch.from_numpy(batch.action_mask[idx]).to(device),
                    None,  # 公共信息：不给 priv（开局看不到牌堆顺序）
                )
            return (out[2] if want_mac else out[1]).cpu().numpy()

        while not bool(finished.all()):
            active = np.flatnonzero(~finished)
            g = torch.from_numpy(batch.global_feats[active]).to(device)
            with torch.inference_mode():
                logits = model(
                    g,
                    torch.from_numpy(batch.tok_valid[active]).to(device),
                    torch.from_numpy(batch.tok_kind[active]).to(device),
                    torch.from_numpy(batch.tok_center[active]).to(device),
                    torch.from_numpy(batch.tok_slot[active]).to(device),
                    torch.from_numpy(batch.tok_feats[active]).to(device),
                    torch.from_numpy(batch.play_previews[active]).to(device),
                    torch.from_numpy(batch.action_mask[active]).to(device),
                    None,
                )[0]
            acts = np.zeros(k, dtype=np.int64)
            acts[active] = logits.argmax(dim=-1).cpu().numpy()
            if step_no == 0:
                v0 = score(active, want_mac=True)  # 开局是 macro 阶段（选盲注）
            # 第一次进入商店（phase 3）时记一笔
            phase = np.argmax(batch.global_feats[:, :7], axis=1)
            shop_now = active[(phase[active] == 3) & np.isnan(vshop[active])]
            if shop_now.size:
                vshop[shop_now] = score(shop_now, want_mac=True)
            # [新增] 打完第 b 个 Boss 后进商店：ep_rounds >= 3b 且 phase == 3
            for b in boss_k:
                need = 3 * b
                sel = active[
                    (phase[active] == 3)
                    & np.isnan(vboss[b][active])
                    & (batch.ep_rounds[active] >= need)
                ]
                if sel.size:
                    vboss[b][sel] = score(sel, want_mac=True)
                    step_boss[b][sel] = float(step_no)
            batch = env.step(acts)
            newly = (~finished) & (batch.terminated | batch.truncated)
            if bool(newly.any()):
                won[newly] = batch.ep_won[newly]
                ante[newly] = batch.ep_ante[newly]
                total_steps[newly] = float(step_no + 1)
                finished |= newly
            step_no += 1

        v0_all.extend(v0.tolist())
        vshop_all.extend(vshop.tolist())
        for b in boss_k:
            vboss_all[b].extend(vboss[b].tolist())
            step_boss_all[b].extend(step_boss[b].tolist())
        won_all.extend(won.tolist())
        ante_all.extend(ante.tolist())
        len_all.extend(total_steps.tolist())
        off += k

    v0_arr = np.array(v0_all, dtype=np.float64)
    vshop_arr = np.array(vshop_all, dtype=np.float64)
    won_arr = np.array(won_all, dtype=bool)
    len_arr = np.array(len_all, dtype=np.float64)

    n = won_arr.size
    p = float(won_arr.mean())
    L = float(np.nanmean(len_arr))
    print(f"评测: split={args.split} back={args.back} stake={args.stake} n={n} "
          f"用时 {time.perf_counter() - t0:.0f}s")
    print(f"总体通关率: {100 * p:.1f}%  ({int(won_arr.sum())}/{n})   平均局长 {L:.0f} 步")
    print(f"\n不做任何筛选的基准: 每赢一局要 {L / max(p, 1e-9):.0f} 步\n")

    def report(tag: str, v: np.ndarray, steps: np.ndarray | None = None) -> None:
        ok = ~np.isnan(v)
        alpha = float(ok.mean())
        if ok.sum() < 10:
            print(f"{tag}: 到达样本太少（{int(ok.sum())}）")
            return
        a = auc(v[ok], won_arr[ok].astype(int))
        sel_win = won_arr[ok]
        order = np.argsort(-v[ok])
        c = float(np.nanmean(steps[ok])) if steps is not None else 0.0
        line = (
            f"{tag}: 到达率={100 * alpha:5.1f}%  决策点花费={c:.0f} 步  AUC={a:.3f}  "
            f"到达者赢率={100 * sel_win.mean():5.1f}%  估值std={np.nanstd(v[ok]):.3f}"
        )
        print(line)
        for q in (0.25, 0.5, 1.0):
            take = order[: max(1, int(ok.sum() * q))]
            pw = float(sel_win[take].mean())
            # 每次「原始尝试」：以 α·q 概率被接收并打到底（约 L 步），否则在决策点丢弃（c 步）
            cost = (1.0 - alpha * q) * c + alpha * q * L
            win_attempt = alpha * q * pw
            print(
                f"      筛最好 {int(100 * q):3d}%: 接收后赢率={100 * pw:5.1f}%   "
                f"每赢一局≈{cost / max(win_attempt, 1e-9):6.0f} 步"
            )

    report("开局(选盲注)", v0_arr)
    report("过小盲进商店", vshop_arr)
    for b in boss_k:
        report(f"打完第{b}个Boss进商店", np.array(vboss_all[b], dtype=np.float64),
               np.array(step_boss_all[b], dtype=np.float64))
    print(f"\n开局估值分布: mean={np.nanmean(v0_arr):.3f} std={np.nanstd(v0_arr):.3f} "
          f"范围=[{np.nanmin(v0_arr):.3f}, {np.nanmax(v0_arr):.3f}]")
    print(f"通关/失败 的开局估值均值: 赢={np.nanmean(v0_arr[won_arr]):.3f} "
          f"输={np.nanmean(v0_arr[~won_arr]):.3f}")
    print("\n对照：完全不管开局、只是重开（不看任何信息）→ 允许 k 次尝试的胜率：")
    for k in (1, 2, 3, 5):
        print(f"  k={k}  1-(1-p)^k = {100 * (1 - (1 - p) ** k):5.1f}%")

    # 用开局估值排序：保留最好的 q 成，看通过率；再做「允许重开 k 次」的模拟
    print("\n按开局估值筛（只保留估值最高的 q），该批的通过率：")
    order = np.argsort(-np.nan_to_num(v0_arr, nan=-1e9))
    for q in (0.1, 0.25, 0.5, 1.0):
        sel = order[: max(1, int(n * q))]
        print(f"  q={q:<5} n={sel.size:<4} 通过率={100 * won_arr[sel].mean():5.1f}%")

    print("\n允许重开 k 次（每次见到开局估值，低于阈值就重开；阈值=第 q 分位）：")
    for q in (0.25, 0.5, 1.0):
        thr = np.nanquantile(v0_arr, 1.0 - q)  # 只接受估值 >= thr 的开局
        p_sel = float(won_arr[np.nan_to_num(v0_arr, nan=-1e9) >= thr].mean())
        for k in (1, 2, 3, 5):
            # 独立近似：每次以 q 的概率“接受并打一局”（胜率 p_sel），否则白扔一次
            # k 次重开的期望胜率 ≈ p_sel * (1-(1-q)^k)/q  （几何级数，k 次尝试内接受一次）
            exp = p_sel * (1.0 - (1.0 - q) ** k) / q if q > 0 else 0.0
            print(f"  q={q:<5} k={k}  p_sel={100 * p_sel:5.1f}%  → 期望胜率≈{100 * exp:5.1f}%")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
