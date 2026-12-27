"""链式跑训练阶段。**v2 = 每种牌组一个网络**（难度共享，换牌组才换网络）。

三种配方：
  --recipe v2          ⭐ 每牌组一条完整六阶段链（`--deck b_red` 或 `--decks b_red,b_blue`）
                       6 层 + 盲注前瞻 + outcome 辅助头 + future-readout + 失败驱动重开/同种子重打
                       run dir = runs/v2/<牌组>/stageN，日志 logs/v2_<牌组>_stageN.log
  --recipe v2-shared   旧的多牌组共享网络（`--backs all`），run dir = runs/v2/shared/stageN（对照用）
  --recipe v1          v1 的 4 层配方（已跑完；run dir = runs/stageN）

每阶段：
  - 写入自己的 run dir；每阶段的 `--backs` 都是**同一个牌组**（v2）⇒ 一个牌组一个网络
  - 阶段 2 从 stage1/best.pt 起步，阶段 3+ 从上一阶段的 latest.pt 起步
  - 阶段内部由 train_auto.py 负责：自动 --resume、崩溃自动重试、断电可续
  - 已完成的阶段会被跳过（可反复重跑本脚本）；`--cap-steps` 可以把阶梯截短

状态写到 logs/stages_state.json（v1）/ logs/stages_v2_state.json（v2，键 = `<牌组>/stageN`），
供 scripts/train_status.ps1 显示。

用法（用 PRNT 的 venv python）:
    python train_stages.py --recipe v2 --deck b_red
    python train_stages.py --recipe v2 --decks b_red,b_blue --cap-steps 120
    python train_stages.py --recipe v2 --deck b_red --from-stage 3 --to-stage 4
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # balatro-rl
SRC = ROOT / "src"
RUNS = ROOT / "runs"
LOGS = ROOT / "logs"

# 两个配方共用的骨架配置
BASE_COMMON = [
    "--num-envs", "512",
    "--num-threads", "16",
    "--rollout-steps", "128",
    "--ppo-epochs", "1",
    "--minibatch-size", "4096",
    "--d-model", "256",
    "--compile",
    "--save-every", "10",
    "--eval-every", "20",
    # 单牌组 eval 很便宜（64 局 3s / 200 局 7s）：200 局把赢率误差从 ±9pp 压到 ±2.6pp，
    # 否则 S4–S6 的 plateau 判定和 best.pt 选择会被噪声带跑。
    "--eval-seeds", "200",
]

# v1：PRNT README 的 4 层模型（microbatch 1024）
V1_MODEL = ["--microbatch-size", "1024", "--n-layers", "4"]

# v2：Phase 6 = 6 层（8GB 显存实测 6L@mb512 ≈ 2.5GB），
#     吞吐约 −30~40%，用更长的步数补回来。
V2_MODEL = [
    "--microbatch-size", "512",
    "--n-layers", "6",
    "--aux-coef", "0.25",     # Phase 3a：outcome 辅助头
    "--future-coef", "0.05",  # Phase 3b：future 读数头
]

# Phase 4a（失败驱动重开 + 同种子重打）：从 stage2 起打开
V2_FAIL_DRIVEN = [
    "--boss-practice-prob", "0.20",
    "--boss-practice-min-ante", "4",
    "--boss-practice-capture-prob", "0.35",
    "--boss-practice-warmup", "128",
    "--boss-practice-failure-driven",
    "--retry-same-seed-prob", "0.20",
    "--retry-same-seed-max", "2",
]

# ── v3 配方（4 层 + 步数 1.3B + 回退阶梯 + 重掷/Boss 建模 + 更细里程碑）─────────────#  依据：SpireNet §5「固定 GPU 小时下 4M 小网赢过 19M 大网 +4.9pp」+ 我们自己的实测
#  （6 层吞吐 −44%、金注没比 4 层好）⇒ 层数退回 4，把算力换成步数。
# [v3 · 模仿学习] 攻略「轮椅」名单（B站金注实况 + 强度榜）：
#   成长型（要靠养）: Runner / Hologram / Red Card / Flash Card / Madness / Square /
#     Green Joker / Castle / Wee / Obelisk / Invisible / Campfire / Yorick /
#     Hit the Road / Vampire / Constellation / Spare Trousers / Ride the Bus / DNA / Ceremonial Dagger
#   核心倍率·复制·组合件: Blueprint / Brainstorm / Photograph / Hanging Chad(选票) / Baron /
#     Mime / Certificate(证书) / Shortcut(捷径) / Stone / Perkeo / Caino / Triboulet /
#     The Duo / Seeing Double / Blackboard / Card Sharp
V3_EXPERT_KEYS = [
    "j_runner", "j_hologram", "j_red_card", "j_flash", "j_madness", "j_square",
    "j_green_joker", "j_castle", "j_wee", "j_obelisk", "j_invisible", "j_campfire",
    "j_yorick", "j_hit_the_road", "j_vampire", "j_constellation", "j_trousers",
    "j_ride_the_bus", "j_dna", "j_ceremonial",
    "j_blueprint", "j_brainstorm", "j_photograph", "j_hanging_chad", "j_baron",
    "j_mime", "j_certificate", "j_shortcut", "j_stone", "j_perkeo", "j_caino",
    "j_triboulet", "j_duo", "j_seeing_double", "j_blackboard", "j_card_sharp",
    # [v3 · 消耗品时机] 值得**买下来留着**的塔罗/幻灵（要选牌的那些：现在不凑手、等关键时机用）。
    # 实测 v2 的 `buy_consumable`（买进背包）只有 0.07 次/局 —— 几乎从不囤能操作的塔罗。
    "c_sun", "c_moon", "c_star", "c_world",       # 转花色 → 凑同花
    "c_strength", "c_death", "c_hanged_man",       # 改点数 / 复制牌 / 删牌
    "c_chariot", "c_magician", "c_empress", "c_heirophant", "c_devil", "c_tower",
    "c_justice", "c_lovers", "c_judgement", "c_high_priestess", "c_emperor",
    "c_fool", "c_hermit", "c_temperance", "c_wheel_of_fortune",
    "c_sigil", "c_ouija", "c_aura", "c_familiar", "c_grim", "c_incantation",
    "c_cryptid", "c_immolate", "c_talisman", "c_trance", "c_wraith", "c_deja_vu",
    "c_medium", "c_hex", "c_ankh", "c_soul", "c_black_hole",
]

V3_MODEL = [    "--microbatch-size", "1024",     # 4 层可以用更大的 microbatch（v1 实测可行）
    "--n-layers", "4",
    # [v3 复查修正 2026-12-19] 8192 → 4096：65536/8192 只有 8 个优化步（v1/v2 是 4096 → 16 步），
    # 实测 stage1 学得慢 2–3 倍（v1 4 层 20M 步：ante 7.36 / win 62%；v3：5.35 / 19%）。改回 4096 零额外开销。
    "--minibatch-size", "4096",
    "--ema-decay", "0.9994",         # SpireNet 最终配置
    "--aux-coef", "0.25",
    "--future-coef", "0.05",
    "--money-coef", "0.1",           # v3 金钱规划：aux 头第 3 个输出预测 12 步后的钱
    # [v3] 小丑成长势能整形（PBRS，整局归零 ⇒ 最优策略不变）：把「叠小丑」的收益挪到当步，
    # 否则「能一手过关时先出弱牌养小丑」这件事拿不到梯度（实测 v2 留手率 0/3465 = 0.0%）。
    "--growth-shaping", "0.03",
    # [v3 · 模仿学习] B站「轮椅」实况里的成长型 + 核心倍率小丑名单：商店里出现就学着买。
    # 实测 v2 对 DNA/Hologram/Madness/Invisible/Campfire/Obelisk/Hit the Road 的买概率都是 0.00%
    # （Runner 2.7%、Red Card 1.2%），不先带路的话永远学不会「买下来养」。系数 50M 步线性退火到 0。
    "--expert-keys", ",".join(V3_EXPERT_KEYS),
    "--expert-bc-coef", "0.05",
    "--expert-bc-steps", "50000000",
    # [v3 · 组合自动发现] `src\discover_combos.py`：从引擎实现里挖「提供/依赖」签名 → 匹配出候选对
    # → 在引擎里跑 ∅/A/B/A+B（贴纸线再跑 eternal=True）验证出处。
    # 训练时自动生成「凑组合」BC 标签：手里已有 A、商店出现 B ⇒ 该买 B。
    "--combo-file", str(ROOT / "logs" / "combos_verified.json"),
    # [v3] 异步 rollout 的 1-update 滞后偶尔顶爆 KL：放宽早停阈值到 3×（PPO clip 兜底），
    # 否则实测 ~6–10% 的更新被整轮丢掉，等于把异步赚的吞吐还回去。
    "--early-stop-kl-mult", "3.0",
    # [v3 复查 2026-12-19] **异步 rollout 关掉**：AB 实测（40 更新 / 2.62M 步，其它参数完全相同）
    #   异步：每更新 14.35s（快 17%），upd40 时 mean_ante 只有 **2.49**
    #   同步：每更新 16.76s（慢 17%），upd40 时 mean_ante **3.86**（= v1/v2 的 3.8 一档）
    # ⇒ 1-update 滞后把样本效率干掉 55%，换来的 17% 吞吐完全不值。`--async-rollout` 保留为可选。
    # "--async-rollout",
    "--eval-every", "40",            # eval 200 局约 30-60s，每 20 更新一次占比偏大
    "--reward-mode", "milestone_ante",  # 更细里程碑：过盲注 +0.10 / Boss +0.15 / 过底注 +0.12
]

# 4a + 三级回退阶梯 + 重掷可达性（从 stage2 起打开）
V3_FAIL_DRIVEN = [
    "--boss-practice-prob", "0.20",
    "--boss-practice-min-ante", "4",
    "--boss-practice-capture-prob", "0.35",
    "--boss-practice-warmup", "128",
    "--boss-practice-failure-driven",
    "--retry-same-seed-max", "2",
    "--retry-ladder", "2,1,1",              # 盲注开始 2 次 → 底注开始 1 次 → 整局 1 次
    "--ladder-blind-snap-prob", "0.35",
    "--ladder-blind-min-ante", "2",
    "--reroll-practice-prob", "0.30",       # 练习恢复里 30% 构造「高致死 Boss + DC + $10」
    "--reroll-practice-min-ante", "4",
    "--voucher-explore-bonus", "0.02",      # 买 Director's Cut/Retcon/Luchador 的小奖励
    "--voucher-explore-steps", "50000000",  # 前 50M 步线性退火
]

ALL_BACK_KEYS = (
    "b_red", "b_blue", "b_yellow", "b_green", "b_black", "b_magic", "b_nebula", "b_ghost",
    "b_abandoned", "b_checkered", "b_zodiac", "b_painted", "b_anaglyph", "b_plasma", "b_erratic",
)

# ── v1 配方（README 六阶段，已跑完；保留以便复现/续跑） ────────────────────────────
STAGES_V1: dict[int, dict] = {
    1: dict(
        prev=None,
        args=["--backs", "b_red", "--stakes", "1", "--total-steps", "20000000",
              "--lr-muon", "1e-3", "--lr-adam", "5e-4",
              "--ent-tac", "0.003", "--ent-mac", "0.005"],
    ),
    2: dict(
        prev="stage1/best.pt",
        args=["--backs", "all", "--stakes", "all", "--total-steps", "34500000",
              "--lr-muon", "5e-4", "--lr-adam", "2.5e-4",
              "--ent-tac", "0.002", "--ent-mac", "0.002"],
    ),
    3: dict(
        prev="stage2/latest.pt",
        args=["--backs", "all", "--stakes", "6,7,8,8", "--total-steps", "64500000",
              "--lr-muon", "3e-4", "--lr-adam", "1.5e-4",
              "--ent-tac", "0.0015", "--ent-mac", "0.0015"],
    ),
    4: dict(
        prev="stage3/latest.pt",
        args=["--backs", "all", "--stakes", "6,7,8,8", "--total-steps", "150000000",
              "--lr-muon", "2.5e-4", "--lr-adam", "1.25e-4",
              "--ent-tac", "0.0015", "--ent-mac", "0.0015",
              "--eval-all-decks", "--eval-stake", "8",
              "--lr-plateau-patience", "10", "--lr-min-scale", "0.25"],
    ),
    5: dict(
        prev="stage4/latest.pt",
        args=["--backs", "all", "--stakes", "6,7,8,8", "--total-steps", "250000000",
              "--lr-muon", "2.5e-4", "--lr-adam", "1.25e-4",
              "--ent-tac", "0.0015", "--ent-mac", "0.0015",
              "--eval-all-decks", "--eval-stake", "8",
              "--lr-plateau-patience", "10", "--lr-min-scale", "0.25"],
    ),
    6: dict(
        prev="stage5/latest.pt",
        args=["--backs", "all", "--stakes", "1,1,2,3,4,5,6,7,8,8,8,8,8,8,8,8", "--total-steps", "311000000",
              "--lr-muon", "1.25e-4", "--lr-adam", "6.25e-5",
              "--ent-tac", "0.0015", "--ent-mac", "0.0015",
              "--eval-all-decks", "--eval-stake", "8",
              "--lr-plateau-patience", "12", "--lr-min-scale", "0.25"],
    ),
}

# ── v2 配方（6 层 + Phase 2/3/4a/4b）─────────────────────────────────────────────
#  ⭐ 每种牌组一个网络：同一条六阶段阶梯，但每一阶段的 `--backs` 都是**同一个牌组**
#     （难度才是共享的：`--stakes all` / 6,7,8,8 / …）。
#  总步数 20M → 34.5M → 64.5M → 120M → 200M → 320M（累积，单牌组）。
def stages_v2(backs: str, *, multi_deck_eval: bool = False) -> dict[int, dict]:
    """六阶段阶梯；`backs` 就是这条链的牌组（v2 传单个牌组，v2-shared 传 all）。"""
    return {
        1: dict(
            prev=None,
            args=["--backs", backs, "--stakes", "1", "--total-steps", "20000000",
                  "--lr-muon", "1e-3", "--lr-adam", "5e-4",
                  "--ent-tac", "0.003", "--ent-mac", "0.005"],
        ),
        2: dict(
            prev="stage1/best.pt",
            args=["--backs", backs, "--stakes", "all", "--total-steps", "34500000",
                  "--lr-muon", "5e-4", "--lr-adam", "2.5e-4",
                  "--ent-tac", "0.002", "--ent-mac", "0.002"] + V2_FAIL_DRIVEN,
        ),
        3: dict(
            prev="stage2/latest.pt",
            args=["--backs", backs, "--stakes", "6,7,8,8", "--total-steps", "64500000",
                  "--lr-muon", "3e-4", "--lr-adam", "1.5e-4",
                  "--ent-tac", "0.0015", "--ent-mac", "0.0015"] + V2_FAIL_DRIVEN,
        ),
        4: dict(
            prev="stage3/latest.pt",
            args=["--backs", backs, "--stakes", "6,7,8,8", "--total-steps", "120000000",
                  "--lr-muon", "2.5e-4", "--lr-adam", "1.25e-4",
                  "--ent-tac", "0.0015", "--ent-mac", "0.0015",
                  *(["--eval-all-decks"] if multi_deck_eval else []),
                  "--eval-stake", "8",
                  "--lr-plateau-patience", "10", "--lr-min-scale", "0.25"] + V2_FAIL_DRIVEN,
        ),
        5: dict(
            prev="stage4/latest.pt",
            args=["--backs", backs, "--stakes", "6,7,8,8", "--total-steps", "200000000",
                  "--lr-muon", "2.5e-4", "--lr-adam", "1.25e-4",
                  "--ent-tac", "0.0015", "--ent-mac", "0.0015",
                  *(["--eval-all-decks"] if multi_deck_eval else []),
                  "--eval-stake", "8",
                  "--lr-plateau-patience", "10", "--lr-min-scale", "0.25"] + V2_FAIL_DRIVEN,
        ),
        6: dict(
            prev="stage5/latest.pt",
            args=["--backs", backs, "--stakes", "1,1,2,3,4,5,6,7,8,8,8,8,8,8,8,8", "--total-steps", "320000000",
                  "--lr-muon", "1.25e-4", "--lr-adam", "6.25e-5",
                  "--ent-tac", "0.0015", "--ent-mac", "0.0015",
                  *(["--eval-all-decks"] if multi_deck_eval else []),
                  "--eval-stake", "8",
                  "--lr-plateau-patience", "12", "--lr-min-scale", "0.25"] + V2_FAIL_DRIVEN,
        ),
    }


# ── v3 配方（每牌组一条链：4 层 + 1.3B 步 + 阶梯 + 重掷/Boss 建模）──────────────────
#  累积步数：20M → 34.5M → 64.5M → 120M → 200M → 500M → 1300M（最后一段是 stake-8 长尾）
def stages_v3(backs: str, *, multi_deck_eval: bool = False) -> dict[int, dict]:
    ev = ["--eval-all-decks"] if multi_deck_eval else []
    return {
        1: dict(
            prev=None,
            args=["--backs", backs, "--stakes", "1", "--total-steps", "20000000",
                  "--lr-muon", "1e-3", "--lr-adam", "5e-4",
                  "--ent-tac", "0.003", "--ent-mac", "0.005"],
        ),
        2: dict(
            prev="stage1/best.pt",
            args=["--backs", backs, "--stakes", "all", "--total-steps", "34500000",
                  "--lr-muon", "5e-4", "--lr-adam", "2.5e-4",
                  "--ent-tac", "0.002", "--ent-mac", "0.002"] + V3_FAIL_DRIVEN,
        ),
        3: dict(
            prev="stage2/latest.pt",
            args=["--backs", backs, "--stakes", "6,7,8,8", "--total-steps", "64500000",
                  "--lr-muon", "3e-4", "--lr-adam", "1.5e-4",
                  "--ent-tac", "0.0015", "--ent-mac", "0.0015",
                  "--expert-bc-coef", "0.03"] + V3_FAIL_DRIVEN,
        ),
        4: dict(
            prev="stage3/latest.pt",
            args=["--backs", backs, "--stakes", "6,7,8,8", "--total-steps", "120000000",
                  "--lr-muon", "2.5e-4", "--lr-adam", "1.25e-4",
                  "--ent-tac", "0.0015", "--ent-mac", "0.0015", *ev,
                  "--eval-stake", "8",
                  "--expert-bc-coef", "0.02",
                  "--lr-plateau-patience", "10", "--lr-min-scale", "0.25"] + V3_FAIL_DRIVEN,
        ),
        5: dict(
            prev="stage4/latest.pt",
            args=["--backs", backs, "--stakes", "6,7,8,8", "--total-steps", "200000000",
                  "--lr-muon", "2.5e-4", "--lr-adam", "1.25e-4",
                  "--ent-tac", "0.0015", "--ent-mac", "0.0015", *ev,
                  "--eval-stake", "8",
                  "--expert-bc-coef", "0.01",
                  "--lr-plateau-patience", "10", "--lr-min-scale", "0.25"] + V3_FAIL_DRIVEN,
        ),
        6: dict(
            prev="stage5/latest.pt",
            args=["--backs", backs, "--stakes", "1,1,2,3,4,5,6,7,8,8,8,8,8,8,8,8",
                  "--total-steps", "500000000",
                  "--lr-muon", "1.25e-4", "--lr-adam", "6.25e-5",
                  "--ent-tac", "0.0015", "--ent-mac", "0.0015", *ev,
                  "--eval-stake", "8",
                  "--expert-bc-coef", "0.01",
                  "--lr-plateau-patience", "12", "--lr-min-scale", "0.25"] + V3_FAIL_DRIVEN,
        ),
        # S7：stake-8 长尾（金注专属，低 LR，慢慢磨）
        7: dict(
            prev="stage6/latest.pt",
            args=["--backs", backs, "--stakes", "8,8,8,8,8,8,7,8",
                  "--total-steps", "1300000000",
                  "--lr-muon", "6.25e-5", "--lr-adam", "3.125e-5",
                  "--ent-tac", "0.0010", "--ent-mac", "0.0010", *ev,
                  "--eval-stake", "8",
                  "--expert-bc-coef", "0.0",   # S7 长尾：完全交给 RL 自己
                  "--lr-plateau-patience", "14", "--lr-min-scale", "0.25"] + V3_FAIL_DRIVEN,
        ),
    }


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


# ─────────────────── [v3.1] 新增的机制（v3 基础上加的全部开关）───────────────────
# 1. 高分指引：清盲注时按「实际分数/目标分数」余量给 reward（--score-margin-coef 0.05）
#    → 这一项就是给「改判定小丑（Smeared/Four Fingers/Shortcut）」估值的通道：
#      它们让同花/同花顺更容易成、分数更高，于是余量奖励自然把它们抬起来。
# 2. 稀有购买探索：数据驱动的新颖度奖励（--purchase-novelty-bonus 0.02，300M 步退火）
#    → 自动覆盖「一次都没买过」的 66 种卡（含上面那三张 + j_baron/j_dna/j_madness/j_luchador…）。
# 3. 自模仿 SIL（--sil-coef 0.02）：回放自己赢过那一局的动作，稀有购买额外加权。
# 4. 长视野辅助头（--ante-aux-coef 0.05）：预测「本局最终底注/8」，补 12 步未来头看不远的问题。
# 5. Boss 课程：同状态换 Boss 反事实（--boss-swap-prob 0.35）+ PLR² 打分（温度 1.0 / 陈旧度
#    0.25）+ ADR 难度带（0.25–0.75）+ 商店练习配比（0.5）。
# 6. 观测加 15 维（D_GLOBAL 426 → 441）：Boss 资源上限比 3 维 + debuff 占比 1 维 +
#    持有/在售的改判定小丑 9 维 + 牌组花色集中度 2 维。
V31_EXTRA = [
    # [v3.1 · 第 3 次修订] 0.05 → 0.02：余量项会把整局回报抬高（实测 coef=0.05、
    # term clamp≤1 时：均值 2.22→2.81、最大 9.59→11.09），而 HL-Gauss 的值域是 [-0.5, 9.0]
    # **不能改**（bin 是模型 cfg 的一部分，改了旧 checkpoint 续不上 —— 实测直接报
    # `{'value_max': (9.0, 13.0)}`）。所以把 coef 压到 0.02：整局最多 +0.48，最大回报 ~10.2。
    "--score-margin-coef", "0.02",
    # ⚠️ [v3.1 · 第 2 次修订，S4 起] 下面两项在 S1–S3 里被证明有害，先关掉（= 0）：
    #   ① `--purchase-novelty-bonus 0.02`：强制买冷门道具 —— 白注（S1/S2）没影响，
    #      但紫注/金注资金紧时等于持续烧钱（S3 同窗口 ante −0.25 / win −3.5pp 全在高注）。
    #   ② `--sil-coef 0.02`：自模仿 = 二值加权「对赢局动作做 BC」→ 只压低熵、不含
    #      advantage 正负信息（熵 1.86 → 1.40，S2 起就开始了）。
    # 两项都保留开关（写 0 而不是删掉），方便以后单独做 ablation。
    "--purchase-novelty-bonus", "0.0",
    "--purchase-novelty-steps", "300000000",
    "--sil-coef", "0.0",
    "--sil-rarity-boost", "1.0",
    "--ante-aux-coef", "0.05",
    # ⚠️ [第 3 次修订，S4 重跑起] 0.35 → 0.15：boss_swap 抢走了「整局结束」的时机，
    # 实测（S4 65–73M）练习局 202→222/update（v3 只有 108）、完整局 437→349/384、
    # ladder 命中 305→122/134 —— 练习占比翻倍、整局样本变少，把 v3 那套配比打乱了。
    "--boss-swap-prob", "0.15",
    "--plr-temperature", "1.0",
    "--plr-staleness", "0.25",
    "--bp-band-low", "0.25",
    "--bp-band-high", "0.75",
    "--bp-shop-mix", "0.5",
    # [v3.1 · 第 4/5/6/7 次修订] **专职 reroll 练习 env**：512 个 env 里给前 96 个（18.75%），
    # 每局结束必造「高致死 Boss + Director's Cut + ≥$10」的选盲注局面；构造过一次就
    # `reroll_armed`：之后每当它**刚回到选盲注**就再造一份（新 Boss）。
    # 依据：修好 bs_snap 后 `reroll_practice` 每 update ~31 次（占 batch 0.05%），而策略
    # 给 RerollBoss 的概率只有 1.2% ⇒ 每 update 只采到 ~0.4 个该动作（死锁，永远学不会）。
    # ⚠️ 第 6 版的「重掷完立刻再造一份」是错的：那样转移变成
    #      S(杀手 Boss) --RerollBoss--> S'(另一个杀手 Boss)，V(S')≈V(S) ⇒ advantage≈0，
    #    实测 84M ckpt：critic 分得清 Boss（V(普通)−V(杀手)=+0.074），但策略给
    #    RerollBoss 的概率还是 1.3%（和 S3 一样）—— 样本白采。
    #    第 7 版改成「只在**刚进入**选盲注时造」：强制重掷之后 env 真的从新 Boss 打一轮，
    #    S' 的价值由真实对局支撑 ⇒ advantage = V(S')−V(S) ≈ +0.07。
    # 真 checkpoint 实测（金注 6,7,8,8 / min_ante 4 / 64 env 里 8 个专职 = 12.5%，
    # 第 7 版循环）：练习 ≈0.5% / 强制 ≈0.42% ⇒ 生产给 18.75% 专职 ≈ 0.9% / 0.75%
    # （这些 env 其余时间在打真实回合，不是空转）。
    # ⚠️ [v3.1 · 第 8 次修订，22:3x] 96 → **32**：跑到 87M→99M 时发现 **macro 熵塌了**
    #    （train ent_mac 0.44→0.23，干净对局上 0.203，而 v3 同 step 是 0.536；
    #      tac 熵 1.365 vs v3 1.941 一直如此，但 mac 是这 12M 步里新塌的）。
    #    时间点正好对上「96 个专职 env 开始真的打回合」：这些注入态的 macro 决策
    #    （选哪个盲注）几乎确定性，且占了 macro 批次的很大一块 ⇒ 一起把 macro 头压尖。
    #    所以把专职 env 砍回 32（仍 ~0.3% 练习 / ~0.25% 强制 ≈ 170 个强制样本/update，
    #    是原始 0.4 的 400+ 倍），并给 macro 熵系数加一道保险 0.0015 → 0.003。
    "--reroll-practice-envs", "32",
    "--reroll-practice-force-prob", "0.85",
    # [v3.1 · 第 8 次修订] macro 熵保险（v3 一直是 0.0015；v3.1 的 macro 熵塌到 0.20）
    "--ent-mac", "0.003",
    # [v3.1 · 第 9 次修订] **反事实 BC**：强制探索注入的动作 + critic 说它更好（adv>0）
    # ⇒ 直接对那一步做行为回归。S5 185M 实测：critic 认为重掷 Boss 的 ΔV = +0.04~+0.07
    # （钱 10/20/30/40 都一样），但策略给 RerollBoss 的概率始终 0~0.8%（S3 0.8% /
    # 84M 1.5% / 99M 1.63% / 185M 0.80%）—— 挂了 ~20 万个强制样本就是不动。
    # 原因：这些样本只占 batch 0.3%（4096 的 minibatch 里 ~12 个），Adam 归一化后
    # 只贡献 0.3% 的更新方向 ⇒ 纯 PPO 的梯度推不动一个 ~1e-4 概率的动作。
    "--cf-bc-coef", "0.3",
]


def stages_v31(backs: str, *, multi_deck_eval: bool = False) -> dict[int, dict]:
    """v3.1 = v3 的阶梯 + `V31_EXTRA`（每阶段都带；分数/探索/Boss 课程每阶段都要）。"""
    base = stages_v3(backs, multi_deck_eval=multi_deck_eval)
    return {k: {**v, "args": [*v["args"], *V31_EXTRA]} for k, v in base.items()}


# ── v3.2 配方：**v3 基线 + 只有三样**（高分指引 / 顺序预览 / Boss 课程）───────────────
# 用户 2026-12-21 决定：v3.1 那一路逐条加的东西（SIL、购买新颖度、长视野 aux 头、
# 专职 reroll 练习 env / 强制探索、反事实 BC、macro 熵加倍）全部不要，回到干净的 v3，
# 只保留这三样，**从 S1 重新开训**。
#   1) 高分指引 —— `--score-margin-coef 0.02`（余量项在 env 里 clamp ≤1.0 ⇒ 整局最多 +0.48，
#      值域仍 [-0.5, 9.0]；这是「每一关都尽力打最高分」和给「改判定小丑」估值的通道）
#   2) 顺序预览 —— **不需要开关**：环境默认就算（obs 26 维「相邻小丑/手牌对调后的
#      Δlog2 分数」，D_GLOBAL 441 → 467，是编译期固定的）
#   3) Boss 课程 —— 同状态换 Boss 反事实 + PLR² 打分 + ADR 难度带 + 商店练习配比
V32_EXTRA = [
    "--score-margin-coef", "0.02",
    # Boss 课程（boss_swap 用调低过的 0.15：0.35 会把「整局结束」的时机抢光，
    # 实测练习局 202→222/update、ladder 命中砍半）
    "--boss-swap-prob", "0.15",
    "--plr-temperature", "1.0",
    "--plr-staleness", "0.25",
    "--bp-band-low", "0.25",
    "--bp-band-high", "0.75",
    "--bp-shop-mix", "0.5",
]


def stages_v32(backs: str, *, multi_deck_eval: bool = False) -> dict[int, dict]:
    """v3.2 = v3 的阶梯 + `V32_EXTRA`（只有高分指引 + 顺序预览 + Boss 课程）。

    ⚠️ 另外把「下一阶段的起点」从 `stageN/latest.pt` 换成 **`stageN/best.pt`**
    （= 该阶段 DEV-200 eval 最好的那个检查点）。
    依据（2026-12-21 v3.2 S4 实测）：S4 中途 evals_since_improve 涨到 7、eval 从
    7.0% 一路回落到 3.5%，而 `--lr-plateau-patience 10` 还没到（lr_scale 仍是 1.0）。
    这时候从 latest.pt 起步 = 带着一个 3.5% 的策略进 S5（v3.1 当年就是栽在这：
    S4 best 4.5 / latest 3.0 ⇒ S5 从 3.0 起步、整段最高只到 4.5）。
    v3 的 S4 收尾时 latest 恰好 = best（8.0%），所以这个坑当时没暴露。
    """
    base = stages_v3(backs, multi_deck_eval=multi_deck_eval)
    out: dict[int, dict] = {}
    for k, v in base.items():
        spec = {**v, "args": [*v["args"], *V32_EXTRA]}
        prev = spec.get("prev")
        if prev and prev.endswith("latest.pt"):
            spec["prev"] = prev[: -len("latest.pt")] + "best.pt"
        out[k] = spec
    return out


# ── v3.3 配方：v3.2 + 结构改动（**步数砍半：只到 S4 = 120M 步**）───────────────────────
# 用户 2026-12-22 决定：「在 v3.2 基础上修改结构……步数别 1.3B 那么多了不实惠」。
# 本配方 = v3.2 的全部开关 +
#   ① `--pool-max`     子集 mean+max 池化（model.py，零新增参数）
#   ② `--sub-attn`     子集内小注意力（model.py，+2 标量 gate，零初始化）
#   ③ `--future-h 30`  逐动作价值读数看得更远（12 → 30，更接近 Q(s,a)）
#   ④ `--lam-mac 0.98` 两时间尺度 GAE 的 λ：让终局 +4.0 回传到更早的购买（λ^110: 0.003→0.09）
#   ⑤ `--ante-aux-coef 0.05` build-value 辅助头（aux 头第 4 输出 = 本局最终底注/8）
#   ⑥ 观测里多了 12 维「本局历史统计」g[467..479]（Rust 侧，D_GLOBAL 467 → 479）
# ⚠️ 维度和结构都变了 ⇒ **必须从 S1 从头训**（老 ckpt 虽能补零载入，但那 12 维用不上）。
V33_EXTRA = [
    "--pool-max",
    "--sub-attn",
    "--future-h", "30",
    "--lam-mac", "0.98",
    "--ante-aux-coef", "0.05",
]


def stages_v33(backs: str, *, multi_deck_eval: bool = False) -> dict[int, dict]:
    """v3.3 = v3.2 的 S1–S4（20M → 34.5M → 64.5M → 120M）+ `V33_EXTRA`。

    只保留前 4 个阶段（累计 120M 步）：先看「结构改动值不值」，别一上来跑 1.3B。
    """
    base = stages_v32(backs, multi_deck_eval=multi_deck_eval)
    out: dict[int, dict] = {}
    for k in (1, 2, 3, 4):
        v = base[k]
        out[k] = {**v, "args": [*v["args"], *V33_EXTRA]}
    return out


# ── v3.3d 配方：「老师在线蒸馏（先蒸馏再 RL）」──────────────────────────────────────
# 背景：v3.3（上面 6 个新开关）从**零**起跑，S1 33.0% / S2 43.5%，比 v3.2 的
# 58.5% / 69.0% 低 ~25pp（2026-12-23 实测）；每做一次 A/B 要 120M 步（本地 ~15h）。
# 做法（Kickstarting, arXiv:1803.03835 + OPD-then-RL, arXiv:2609.04108）：
#   · 老师 = v3.2 的 S6 best EMA（金注 DEV-200 **25.0%**，`models/v32_stages/stage6_best_ema.pt`）
#   · 前 `DISTILL_STEPS` 步 = **纯蒸馏**（`--distill-only-steps`，关掉策略梯度与熵项），
#     学生只学 `KL(teacher‖student)`（masked 动作分布）
#   · 之后 RL 接手，KL 系数在 `KL_STEPS` 内线性退火到 0（老师退场，学生才可能超过老师）
# 只有 1 个阶段：蒸馏期和退火期都在同一次 run 里（`train.py` 按 global_step 自己切）。
V33D_TEACHER = ROOT / "models" / "v32_stages" / "stage6_best_ema.pt"
V33D_DISTILL_STEPS = 30_000_000
V33D_KL_STEPS = 20_000_000
V33D_TOTAL_STEPS = 200_000_000
# DAgger 状态覆盖：前 25% 的 env 由**老师**代选动作。为什么加：
# 前 5.7M 步纯蒸馏下来 `teacher_kl` 4.40 → 0.31、top-1 一致率 38% → 76%，
# 但**金注** DEV-200 只有 1.5%（mean_ante 4.05；老师 25% / ante 5.4+）——
# 学生自己走不到「金注 ante 5–8」，那部分状态上老师的能力根本没被采到
# （对局 99% 死在 ante≤4）。把老师自己的状态聚合进来（Ross 2011 DAgger 的标准做法），
# 这些样本在 PPO 里按 off-policy 排除（`buf.teacher_env`），只喂蒸馏。
V33D_TEACHER_ENV_FRAC = 0.25


def stages_v33d(
    backs: str,
    *,
    multi_deck_eval: bool = False,
    teacher: str | None = None,
    distill_steps: int = V33D_DISTILL_STEPS,
    kl_steps: int = V33D_KL_STEPS,
    kl_coef: float = 1.0,
    total_steps: int = V33D_TOTAL_STEPS,
    teacher_env_frac: float = V33D_TEACHER_ENV_FRAC,
    teacher_free_weight: float = 1.0,
    teacher_shop_weight: float = 1.0,
) -> dict[int, dict]:
    """v3.3d = **单阶段**：v3.3 结构 + 老师在线蒸馏（先蒸馏再 RL）。

    与 v3.3 的差别只有三处：
      ① 多了 `--teacher-ckpt/--teacher-kl/--teacher-kl-steps/--distill-only-steps`；
      ② 键注混合（S6 那套 `1,1,2,3,4,5,6,7,8×8`）—— 老师就是在这个分布上练出来的，
         学生要模仿它就得看同一批状态；
      ③ LR 用 v3.3 S4 那一档（muon 2.5e-4 / adam 1.25e-4）：学生是**从零**学的，
         不像 S6/S7 那样是接着训，所以要比 S6（1.25e-4）高一档。
    `--expert-bc-coef 0`：老师就是专家，攻略名单那套启发式不再需要。
    """
    tpath = str(teacher) if teacher else str(V33D_TEACHER)
    args = [
        "--backs", backs,
        "--stakes", "1,1,2,3,4,5,6,7,8,8,8,8,8,8,8,8",
        "--total-steps", str(int(total_steps)),
        "--lr-muon", "2.5e-4", "--lr-adam", "1.25e-4",
        "--ent-tac", "0.0015", "--ent-mac", "0.0015",
        "--expert-bc-coef", "0.0",
        "--lr-plateau-patience", "12", "--lr-min-scale", "0.25",
        *V3_FAIL_DRIVEN,
        *V32_EXTRA,
        *V33_EXTRA,
        # ⚠️ [2026-12-23 踩过的坑] `--eval-stake` 必须显式给 8（金注）！`stages_v3` 只有
        # S4+ 才带这个参数，S1/S2/S3 不带 ⇒ 评测退回 `stakes[0]`（白注）。v3.3d 是单阶段，
        # 忘了它就会拿白注的 45% 去跟老师的金注 25% 比（第一次跑就是这么错的）。
        "--eval-stake", "8",
        "--teacher-ckpt", tpath,
        "--teacher-kl", str(float(kl_coef)),
        "--teacher-kl-steps", str(int(kl_steps)),
        "--distill-only-steps", str(int(distill_steps)),
        "--teacher-env-frac", str(float(teacher_env_frac)),
        # [族加权] 默认 1.0/1.0 = 不加权（与 15:0x 那版跑法一致）；按 §9 的诊断可以给
        # `--teacher-free-weight 0.1 --teacher-shop-weight 4` 试下一轮。
        "--teacher-free-weight", str(float(teacher_free_weight)),
        "--teacher-shop-weight", str(float(teacher_shop_weight)),
        # V3_MODEL 里 `--eval-every 40` 会把 BASE_COMMON 的 20 覆盖掉；蒸馏期要看更密的
        # 曲线（每 20 update = 1.3M 步 ≈ 10 分钟一次 DEV-200），这里显式压回 20。
        "--eval-every", "20",
    ]
    if multi_deck_eval:
        args.append("--eval-all-decks")
    return {1: dict(prev=None, args=args)}


def _ckpt_step(path: Path) -> int:
    """Read `global_step` from a checkpoint (falls back to metrics.jsonl without torch)."""
    try:
        import torch

        c = torch.load(path, map_location="cpu", weights_only=False)
        return int(c.get("global_step", 0))
    except Exception:  # noqa: BLE001
        pass
    metrics = path.parent / "metrics.jsonl"
    try:
        last = [ln for ln in metrics.read_text(encoding="utf-8").splitlines() if ln.strip()][-1]
        return int(json.loads(last).get("step", -1))
    except Exception:  # noqa: BLE001
        return -1


def _write_state(state: dict, state_file: Path) -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    tmp = state_file.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, state_file)


def _total_steps(args: list[str]) -> int:
    if "--total-steps" in args:
        return int(args[args.index("--total-steps") + 1])
    return 0


def _latest_ckpt(run_dir: Path) -> Path | None:
    return next(
        (run_dir / f for f in ("latest.pt", "latest.bak.pt") if (run_dir / f).exists()),
        None,
    )


def _run_one(
    *,
    name: str,
    run_dir: Path,
    prev: Path | None,
    stage_args: list[str],
    log_file: Path,
    state: dict,
    state_file: Path,
    dry_run: bool = False,
) -> int:
    """跑一个阶段（已跑完就跳过）。返回子进程 rc（0 = 成功/跳过）。"""
    total = _total_steps(stage_args)
    own_ckpt = _latest_ckpt(run_dir)

    if own_ckpt is not None:
        step = _ckpt_step(own_ckpt)
        if total > 0 and step >= total:
            print(f"[chain] {name} 已完成（step={step:,}/{total:,}），跳过", flush=True)
            state["stages"][name] = {"status": "done", "step": step, "total": total}
            _write_state(state, state_file)
            return 0

    if own_ckpt is None and prev is not None and not prev.exists() and not dry_run:
        print(f"[chain] 缺少起点检查点 {prev}，无法开始 {name}", flush=True)
        return 1

    cmd = [
        sys.executable, str(SRC / "train_auto.py"),
        "--run-dir", str(run_dir),
        "--max-retries", "30",
    ]
    if own_ckpt is None and prev is not None:
        cmd += ["--start-from", str(prev)]
    cmd += ["--"] + stage_args

    if dry_run:
        print(f"\n[chain] ---- {name}（dry-run，不执行）----", flush=True)
        print("  " + " ".join(cmd), flush=True)
        return 0

    origin = f"自己的检查点 {own_ckpt}" if own_ckpt else f"{prev}（阶段起点）"
    print(f"\n[chain] ===== {name} 开始 @ {_now()} =====", flush=True)
    print(f"[chain] 起点: {origin}", flush=True)
    print(f"[chain] 目标: {total:,} 步 | 日志: {log_file.name}", flush=True)

    state["stages"][name] = {"status": "running", "total": total, "started": _now()}
    _write_state(state, state_file)

    t0 = time.perf_counter()
    with log_file.open("a", encoding="utf-8") as fh:
        fh.write(f"\n{'=' * 70}\n[chain] {name} 开始 {_now()} 起点={origin}\n{'=' * 70}\n")
        fh.flush()
        rc = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT)
    dt = time.perf_counter() - t0

    final = _ckpt_step(run_dir / "latest.pt") if (run_dir / "latest.pt").exists() else -1
    state["stages"][name] = {
        "status": "done" if rc == 0 else f"failed(rc={rc})",
        "step": final,
        "total": total,
        "elapsed_min": round(dt / 60, 1),
        "finished": _now(),
    }
    _write_state(state, state_file)

    if rc != 0:
        print(
            f"[chain] {name} 失败 rc={rc}（最终 step={final:,}）。"
            f"修好后重跑本脚本即可（已完成阶段会跳过）。",
            flush=True,
        )
        return rc
    print(f"[chain] {name} 完成 ✅  step={final:,}/{total:,}  用时 {dt / 60:.1f} 分钟", flush=True)
    return 0


def main() -> int:
    # 这个编排器（以及它拉起的训练）必须用 PRNT 的 venv python（torch / jackdaw 都在那）
    venv_py = ROOT / "external" / "PRNT" / ".venv" / "Scripts" / "python.exe"
    try:
        need_reexec = venv_py.exists() and Path(sys.executable).resolve() != venv_py.resolve()
    except OSError:
        need_reexec = False
    if need_reexec:
        print(f"[chain] 换用 PRNT 的 venv python 重新执行: {venv_py}", flush=True)
        return subprocess.call([str(venv_py), str(Path(__file__).resolve()), *sys.argv[1:]])

    p = argparse.ArgumentParser(
        description="PRNT 链式训练编排器（v2 = 每种牌组一个网络；v2-shared / v1 为对照）"
    )
    p.add_argument("--recipe", choices=("v1", "v2", "v2-shared", "v3", "v3.1", "v3.2", "v3.3", "v3.3d"), default="v2")
    p.add_argument("--deck", default="", help="v2/v3 配方：给哪个牌组训一个网络（如 b_red）")
    p.add_argument("--decks", default="",
                   help="v2/v3 配方：多个牌组（逗号分隔）或 'all'，每个牌组各跑一条完整链")
    p.add_argument("--from-stage", type=int, default=1)
    p.add_argument("--to-stage", type=int, default=6)
    p.add_argument("--cap-steps", type=int, default=0,
                   help="（百万步）把这个牌组的阶梯截短：累积目标超过它的阶段直接跳过，0 = 不截")
    p.add_argument("--train-seeds", type=int, default=1,
                   help="v3：每条牌组链训几个种子（1 = 只种 42；2–3 = 集成/挑最好用）")
    p.add_argument("--seed", type=int, default=42,
                   help="v3：起始种子（第 si 条链用 seed+si）。多机/多进程并行时各给一个：42 / 43 / 44")
    p.add_argument("--env-threads", type=int, default=0,
                   help="覆盖 --num-threads（Rust env 步进线程数）。多进程并行时按核数/进程数给")
    p.add_argument("--dry-run", action="store_true", help="只打印每个阶段的命令行，不真的训练")
    p.add_argument("--pid-file", default=None)
    # ── v3.3d（老师在线蒸馏：先蒸馏再 RL）────────────────────────────────────────
    p.add_argument("--teacher", default="",
                   help="v3.3d：老师检查点（默认 models/v32_stages/stage6_best_ema.pt = v3.2 S6 best，金注 25.0%）")
    p.add_argument("--teacher-kl", type=float, default=1.0, help="v3.3d：KL 蒸馏系数（退火起点）")
    p.add_argument("--distill-steps", type=int, default=V33D_DISTILL_STEPS,
                   help="v3.3d：前多少步是**纯蒸馏**（关掉策略梯度）")
    p.add_argument("--kl-steps", type=int, default=V33D_KL_STEPS,
                   help="v3.3d：纯蒸馏期结束后，KL 系数用多少步退火到 0")
    p.add_argument("--total-steps", type=int, default=V33D_TOTAL_STEPS,
                   help="v3.3d：这个单阶段的总步数")
    p.add_argument("--teacher-env-frac", type=float, default=V33D_TEACHER_ENV_FRAC,
                   help="v3.3d：DAgger 状态覆盖——前 frac×num_envs 个 env 由老师代选动作（0 = 关）")
    p.add_argument("--teacher-free-weight", type=float, default=1.0,
                   help="v3.3d：KL 里「免费挪牌/排序」类动作的权重（1 = 不加权；诊断建议 0.1）")
    p.add_argument("--teacher-shop-weight", type=float, default=1.0,
                   help="v3.3d：KL 里「商店经济学」类动作的权重（1 = 不加权；诊断建议 4）")
    args = p.parse_args()
    if args.recipe in ("v3", "v3.1", "v3.2") and args.to_stage == 6:
        args.to_stage = 7  # v3/v3.1/v3.2 有 7 个阶段（S7 = stake-8 长尾）

    # 并行跑多个种子时，状态文件按种子分开（否则三个进程互相覆盖）
    _seed_suffix = ""
    if args.recipe in ("v3", "v3.1", "v3.2", "v3.3", "v3.3d") and int(args.train_seeds) == 1 and int(args.seed) != 42:
        _seed_suffix = f"_seed{int(args.seed)}"
    state_file = LOGS / (
        "stages_state.json"
        if args.recipe == "v1"
        else "stages_v2_state.json" if args.recipe == "v2"
        else "stages_v2_shared_state.json" if args.recipe == "v2-shared"
        else (f"stages_v31_state{_seed_suffix}.json" if args.recipe == "v3.1"
              else (f"stages_v33d_state{_seed_suffix}.json" if args.recipe == "v3.3d"
              else (f"stages_v33_state{_seed_suffix}.json" if args.recipe == "v3.3"
              else f"stages_v32_state{_seed_suffix}.json" if args.recipe == "v3.2"
                    else f"stages_v3_state{_seed_suffix}.json")))
    )
    state_file.parent.mkdir(parents=True, exist_ok=True)

    pid_path: Path | None = None
    if args.pid_file:
        pid_path = Path(args.pid_file)
        pid_path.parent.mkdir(parents=True, exist_ok=True)
        pid_path.write_text(str(os.getpid()), encoding="utf-8")

    # 顺便把自己也降优先级
    try:
        sys.path.insert(0, str(SRC))
        from train_auto import _apply_below_normal  # noqa: PLC0415

        _apply_below_normal()
    except Exception:  # noqa: BLE001
        pass

    # ── 决定要跑哪些「链」：v2 = 每个牌组一条完整六阶段链（一个牌组一个网络）──
    if args.recipe == "v1":
        chains = [dict(backs=None, stages=STAGES_V1, run_root=RUNS, label="", log_prefix="")]
    elif args.recipe == "v2-shared":
        chains = [
            dict(backs="all", stages=stages_v2("all", multi_deck_eval=True),
                 run_root=RUNS / "v2" / "shared", label="shared/", log_prefix="v2_shared_")
        ]
    else:
        raw = args.deck or args.decks
        decks = [d.strip() for d in raw.split(",") if d.strip()]
        if not decks:
            print("[chain] v2/v3 配方要给牌组：--deck b_red 或 --decks b_red,b_blue（或 all）",
                  flush=True)
            return 2
        if decks == ["all"]:
            decks = list(ALL_BACK_KEYS)
        if args.recipe in ("v3", "v3.1", "v3.2", "v3.3", "v3.3d"):
            chains = []
            for deck in decks:
                for si in range(max(1, int(args.train_seeds))):
                    seed = int(args.seed) + si
                    _ver = {"v3.1": "v31", "v3.2": "v32", "v3.3": "v33",
                            "v3.3d": "v33d"}.get(args.recipe, "v3")
                    root = RUNS / _ver / deck
                    tag = deck
                    if args.train_seeds > 1 or int(args.seed) != 42:
                        root = root / f"seed{seed}"
                        tag = f"{deck}_seed{seed}"
                    chains.append(dict(
                        backs=deck,
                        stages=(
                            stages_v31(deck) if args.recipe == "v3.1"
                            else stages_v32(deck) if args.recipe == "v3.2"
                            else stages_v33(deck) if args.recipe == "v3.3"
                            else stages_v33d(
                                deck,
                                teacher=args.teacher,
                                distill_steps=int(args.distill_steps),
                                kl_steps=int(args.kl_steps),
                                kl_coef=float(args.teacher_kl),
                                total_steps=int(args.total_steps),
                                teacher_env_frac=float(args.teacher_env_frac),
                                teacher_free_weight=float(args.teacher_free_weight),
                                teacher_shop_weight=float(args.teacher_shop_weight),
                            ) if args.recipe == "v3.3d"
                            else stages_v3(deck)
                        ),
                        run_root=root, label=f"{tag}/", log_prefix=f"{_ver}_{tag}_", seed=seed,
                    ))
        else:
            chains = [
                dict(backs=deck, stages=stages_v2(deck), run_root=RUNS / "v2" / deck,
                     label=f"{deck}/", log_prefix=f"v2_{deck}_")
                for deck in decks
            ]

    common: list[str] = BASE_COMMON + (
        V1_MODEL if args.recipe == "v1"
        else V2_MODEL if args.recipe in ("v2", "v2-shared")
        else V3_MODEL  # v3.1/v3.2 的额外开关挂在每个阶段的 args 里（见 stages_v31 / stages_v32）
    )
    if args.env_threads > 0 and "--num-threads" in common:
        # 多进程并行时（比如 3 个种子同卡）把每个进程的 env 线程数调开
        common[common.index("--num-threads") + 1] = str(int(args.env_threads))
    if args.recipe in ("v3", "v3.1", "v3.2", "v3.3", "v3.3d") and (args.train_seeds > 1 or int(args.seed) != 42):
        common = common + ["--seed", "42"]  # 每个 chain 用 chain["seed"] 覆盖（见下）
    cap = int(args.cap_steps) * 1_000_000 if args.cap_steps else 0

    state: dict = {"chain_started": _now(), "recipe": args.recipe, "stages": {}}
    try:
        for chain in chains:
            stages: dict[int, dict] = chain["stages"]
            run_root: Path = chain["run_root"]
            label: str = chain["label"]
            log_prefix: str = chain["log_prefix"]
            chain_common = list(common)
            if chain.get("seed") is not None and "--seed" in chain_common:
                chain_common[chain_common.index("--seed") + 1] = str(chain["seed"])
            if label:
                print(
                    f"\n[chain] ===== 牌组 {label.rstrip('/')}：一个牌组一个网络"
                    f"（`--backs {chain['backs']}`，难度共享）=====",
                    flush=True,
                )
            for n in range(args.from_stage, args.to_stage + 1):
                spec = stages.get(n)
                if spec is None:
                    print(f"[chain] 没有 stage{n} 的配方，跳过", flush=True)
                    continue
                stage_args = chain_common + spec["args"]
                total = _total_steps(stage_args)
                if cap and total > cap:
                    print(
                        f"[chain] {label}stage{n} 目标 {total:,} 步超过 --cap-steps {cap:,}，跳过",
                        flush=True,
                    )
                    continue
                rc = _run_one(
                    name=f"{label}stage{n}",
                    run_dir=run_root / f"stage{n}",
                    prev=(run_root / spec["prev"]) if spec.get("prev") else None,
                    stage_args=stage_args,
                    log_file=LOGS / f"{log_prefix}stage{n}.log",
                    state=state,
                    state_file=state_file,
                    dry_run=args.dry_run,
                )
                if rc != 0:
                    return rc

        print(f"\n[chain] 全部阶段完成 ✅ @ {_now()}", flush=True)
        return 0
    finally:
        if pid_path is not None and pid_path.exists():
            try:
                if pid_path.read_text(encoding="utf-8").strip() == str(os.getpid()):
                    pid_path.unlink()
            except OSError:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
