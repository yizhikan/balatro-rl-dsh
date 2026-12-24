"""[诊断] 蒸馏误差分解：学生 vs 老师，**按动作族**看「不一致」都发生在哪。

为什么：`teacher_kl` 是把 1377 维 masked 分布平均成一个标量，看不出「到底是买错小丑、
还是出牌顺序微小不同」。这个脚本把差异拆到动作族（出牌/弃牌/选盲注/商店买/…），
并区分「老师很确定却不同意」（真错）vs「老师自己也犹豫」（无所谓）。

用法：
  python scratch_probe/distill_error_breakdown.py <ckpt> [n_envs=64] [steps=400] [stake=8] [which=ema]

状态来源两种都采：一半 env 由学生贪心驱动，一半由老师贪心驱动（后者是 DAgger 那批
「学生会走不到」的深局状态），分开统计。
"""
from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "external" / "PRNT" / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from prnt.env import ACTION_DIM, FastBalatroVecEnv  # noqa: E402
from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat  # noqa: E402

TEACHER = ROOT / "models" / "v32_stages" / "stage6_best_ema.pt"

# 动作 id → 族（见 external/PRNT/crates/balatro-fast/src/constants.rs）
FAMILY = [
    (0, 637, "出牌(子集)"),
    (637, 1274, "弃牌(子集)"),
    (1274, 1275, "选盲注"),
    (1275, 1276, "跳盲注"),
    (1276, 1277, "重掷Boss"),
    (1277, 1278, "结算"),
    (1278, 1279, "重掷商店"),
    (1279, 1280, "下一轮"),
    (1280, 1281, "跳卡包"),
    (1281, 1283, "排序手牌"),
    (1283, 1289, "买商店卡"),
    (1289, 1295, "买并用"),
    (1295, 1299, "买券"),
    (1299, 1303, "开卡包"),
    (1303, 1309, "选包内卡"),
    (1309, 1321, "卖小丑"),
    (1321, 1327, "卖消耗品"),
    (1327, 1333, "用消耗品"),
    (1333, 1359, "交换位置"),
    (1359, 1377, "目标确认"),
]


def family(a: int) -> str:
    for lo, hi, name in FAMILY:
        if lo <= int(a) < hi:
            return name
    return f"未知({a})"


def load_net(path: Path, which: str, dev) -> BalatroEntityNet:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = BalatroEntityNet(ModelConfig(**ck["model_config"]))
    w = ck.get(which) or ck.get("model")
    load_state_dict_compat(m, {k.removeprefix("_orig_mod."): v for k, v in w.items()})
    return m.to(dev).eval()


def main() -> int:
    ckpt = Path(sys.argv[1])
    n_envs = int(sys.argv[2]) if len(sys.argv) > 2 else 64
    steps = int(sys.argv[3]) if len(sys.argv) > 3 else 400
    stake = int(sys.argv[4]) if len(sys.argv) > 4 else 8
    which = sys.argv[5] if len(sys.argv) > 5 else "ema"
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    student = load_net(ckpt, which, dev)
    teacher = load_net(TEACHER, "ema", dev)  # 老师自己也是 467 列 → 补零载入 479 模型
    env = FastBalatroVecEnv(num_envs=n_envs, back_keys=["b_red"], stakes=[stake], seed=7,
                            num_threads=8, auto_reset=True)
    batch = env.reset()

    tch_env = np.zeros(n_envs, dtype=bool)
    tch_env[: n_envs // 2] = True  # 一半 env 由老师驱动（深局状态）

    stats: dict[str, dict[str, float]] = defaultdict(
        lambda: dict(n=0.0, agree=0.0, kl=0.0, conf_conflict=0.0, cross=0.0))
    # 反向表：按**学生**自己 argmax 的族来分组 —— 「学生主动做了老师不想做的事」有多少
    rev: dict[str, dict[str, float]] = defaultdict(lambda: dict(n=0.0, agree=0.0))

    def to_t(x):
        return torch.from_numpy(np.ascontiguousarray(x)).to(dev)

    for _ in range(steps):
        g = to_t(batch.global_feats)
        args = (g, to_t(batch.tok_valid), to_t(batch.tok_kind), to_t(batch.tok_center),
                to_t(batch.tok_slot), to_t(batch.tok_feats), to_t(batch.play_previews),
                to_t(batch.action_mask), to_t(batch.priv_feats))
        with torch.no_grad():
            s_logits = student(*args)[0]
            t_logits = teacher(*args)[0]
        s_logp = torch.log_softmax(s_logits.float(), dim=-1)
        t_logp = torch.log_softmax(t_logits.float(), dim=-1)
        t_prob = t_logp.exp()
        mk = args[7]
        kl_row = torch.where(mk, t_prob * (t_logp - s_logp), torch.zeros_like(t_logp)).sum(-1)
        s_top = s_logits.argmax(-1)
        t_top = t_logits.argmax(-1)
        t_conf = t_prob.gather(-1, t_top.unsqueeze(-1)).squeeze(-1)

        for i in range(n_envs):
            fam = family(int(t_top[i].item()))
            d = stats[fam]
            d["n"] += 1
            same = int(s_top[i].item()) == int(t_top[i].item())
            d["agree"] += float(same)
            d["kl"] += float(kl_row[i].item())
            if not same:
                d["conf_conflict"] += float(t_conf[i].item())
                if family(int(s_top[i].item())) != fam:
                    d["cross"] += 1.0
            sfam = family(int(s_top[i].item()))
            rv = rev[sfam]
            rv["n"] += 1
            rv["agree"] += float(same)

        act = torch.where(
            torch.from_numpy(tch_env).to(dev), t_top, s_top).cpu().numpy().astype(np.int64)
        batch = env.step(act)

    total = sum(d["n"] for d in stats.values())
    print(f"\nckpt={ckpt.name} [{which}]  采样 {int(total):,} 个决策（{n_envs} env × {steps} 步，"
          f"stake={stake}，一半 env 老师驱动）")
    print(f"{'动作族':<12}{'决策数':>8}{'占比':>7}{'argmax一致':>10}{'KL':>8}{'不一致时老师自信':>16}{'跨族错':>8}")
    for fam, d in sorted(stats.items(), key=lambda kv: -kv[1]["n"]):
        n = d["n"]
        disagree = n - d["agree"]
        conf = d["conf_conflict"] / disagree if disagree > 0 else 0.0
        print(f"{fam:<12}{int(n):>8}{100 * n / total:>6.1f}%{100 * d['agree'] / n:>9.1f}%"
              f"{d['kl'] / n:>8.3f}{conf:>16.3f}{int(d['cross']):>8}")

    # KL 的「贡献度」排行（族内 KL × 占比）—— 看蒸馏的算力到底花在哪
    contrib = sorted(
        ((fam, d["kl"] / total) for fam, d in stats.items()), key=lambda kv: -kv[1])
    kltot = sum(c for _, c in contrib)
    print("\nKL 贡献度（族内 KL × 占比；总平均 KL = "
          f"{kltot:.3f}）:")
    for fam, c in contrib[:6]:
        print(f"  {fam:<12} {c:>7.4f}  （占总 KL {100 * c / max(kltot, 1e-9):>4.1f}%）")

    print("\n反向表：按**学生** argmax 的族分组（看学生有没有主动做老师不想做的事）:")
    print(f"{'学生选的族':<12}{'次数':>8}{'占比':>7}{'与老师一致':>10}")
    for fam, d in sorted(rev.items(), key=lambda kv: -kv[1]["n"])[:8]:
        print(f"{fam:<12}{int(d['n']):>8}{100 * d['n'] / total:>6.1f}%"
              f"{100 * d['agree'] / d['n']:>9.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
