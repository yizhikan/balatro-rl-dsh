"""From-scratch AlphaDefect-inspired Two-Timescale SMDP PPO trainer for Balatro.

Key ingredients:
- Single shared Entity Transformer (`bf16` trunk, `fp32` semantic heads & HL-Gauss critics)
- Zero-copy parallel Rust `FastBalatroVecEnv` (with leak-free exact 637-subset previews)
- Two-Timescale SMDP GAE (gamma=1.0) with independent tactical vs. macro advantage
  standardization and separate entropy bonuses (higher exploration on shops/skips)
- Hybrid Muon (hidden 2D Transformer matrices) + AdamW (embeddings, norms, heads)
- EMA model tracking & periodic locked-seed DEV-500 evaluation
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import signal
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from prnt.boss_practice import BossPracticeBuffer, value_to_win_prob
from prnt.env import (
    ACTION_DIM,
    D_GLOBAL,
    D_PREVIEW,
    D_PRIV,
    D_TOKEN,
    MAX_TOKENS,
    NUM_SUBSETS,
    FastBalatroVecEnv,
)
from prnt.evaluate import evaluate_model
from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat
from prnt.ppo import (
    ModelEMA,
    build_muon_adamw_optimizers,
    compute_two_timescale_gae,
)


@dataclass
class TrainConfig:
    # Environment
    num_envs: int = 128
    num_threads: int = 4
    rollout_steps: int = 128  # Batch B = num_envs * rollout_steps (16,384 default; scale to 65k+)
    back_keys: tuple[str, ...] = ("b_red",)
    stakes: tuple[int, ...] = (1,)
    max_steps_per_ep: int = 2500
    max_free_moves: int = 6
    reward_mode: str = "milestone"
    zero_previews: bool = False
    seed: int = 42

    # Model
    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 8
    d_ff: int = 1024
    d_subset: int = 64

    # PPO & Two-Timescale SMDP GAE
    total_steps: int = 1_000_000
    gamma: float = 1.0
    lam_tac: float = 0.95
    lam_mac: float = 0.95
    ppo_epochs: int = 2
    minibatch_size: int = 2048
    microbatch_size: int = 512  # Gradient accumulation slice; stays <2.5 GB VRAM on RTX 4060
    clip_eps: float = 0.2
    target_kl: float = 0.03
    # [v3] 早停阈值 = early_stop_kl_mult × target_kl（超过就整轮不更新）。v2 用 1.5。
    early_stop_kl_mult: float = 1.5
    vf_coef: float = 1.0
    aux_coef: float = 0.25  # [v2] outcome 辅助头（预测本局是否赢）的损失系数
    future_coef: float = 0.05  # [v2] future-readout（12 步后价值目标）的损失系数
    # [v3.3] future-readout 的视界（步数）。12 = v1–v3.2 原值；加大 = 让「每动作价值读数」
    # 看得更远（越接近 Q(s,a)，但标签噪声也越大）。同时影响 aux 头的「12 步后钱」目标。
    future_h: int = 12
    # [v3.3] 结构开关：子集 mean+max 池化（详见 model.ModelConfig.pool_max）。
    pool_max: bool = False
    # [v3.3] 结构开关：子集内小注意力（详见 model.ModelConfig.sub_attn）。
    sub_attn: bool = False
    # ── [v3.3 · 老师在线蒸馏 Kickstarting] ────────────────────────────────────
    # 冻结的旧模型（v3.2，金注 25.0%）当 teacher，在同一状态上对学生做
    # KL(teacher‖student)（masked 动作分布）。空 = 不开。
    # 为什么：v3.3 加了 6 个新开关后从零起跑、S1/S2 比 v3.2 低 ~25pp（实测），
    # 每次 A/B 要 120M 步（本机 ~15h）；有了老师，学生从 25% 那一档出发，
    # 且「先蒸馏（纯模仿）再 RL」的实测（OPD-then-RL, arXiv:2609.04108）优于
    # 把两个损失混在一起。
    teacher_ckpt: str = ""
    teacher_kl: float = 0.0  # 蒸馏系数（退火起点）；0 = 不用老师
    teacher_kl_steps: int = 0  # 退火步数（0 = 恒定不退火）
    distill_only_steps: int = 0  # 前 N 步纯蒸馏（关掉策略梯度），之后交给 RL
    # [v3.3 · 蒸馏族加权] 「免费挪牌/排序」类动作的 KL 权重 / 「商店经济学」类的权重。都 1.0 = 不加权。
    teacher_free_weight: float = 1.0
    teacher_shop_weight: float = 1.0
    # DAgger 状态覆盖：前 frac×num_envs 个 env 由**老师**代选动作（学生会漏掉「金注 ante 5–8」
    # 这类只有高手才走得到的状态）。这些样本不进策略梯度，只喂 KL。0 = 关。
    teacher_env_frac: float = 0.0
    ent_coef_tac: float = 0.003
    ent_coef_mac: float = 0.005
    max_grad_norm: float = 1.0
    lr_muon: float = 1.0e-3
    lr_adam: float = 5.0e-4
    ema_decay: float = 0.995

    # Logging, eval & checkpoints
    run_dir: str = "runs/default"
    log_every: int = 1
    eval_every: int = 20
    eval_seeds: int = 64
    eval_batch_envs: int = 64
    eval_stake: int | None = None
    eval_all_decks: bool = False
    save_every: int = 20
    resume: str | None = None
    compile: bool = False
    # [v3 · 吞吐] 采样与更新异步重叠：后台线程收下一批 rollout，主线程同时做 PPO 更新
    async_rollout: bool = False

    # Saved-state late-ante boss practice (an ablation; off by default) & plateau LR halving
    boss_practice_prob: float = 0.0
    boss_practice_min_ante: int = 5
    boss_practice_capacity: int = 4096
    boss_practice_warmup: int = 128
    boss_practice_max_replays: int = 12
    boss_practice_capture_prob: float = 0.35
    # [v2 · Phase 4a] 失败驱动重开：练习采样按「死在哪」加权；失败后可用同一局种子重打
    boss_practice_failure_driven: bool = False
    retry_same_seed_prob: float = 0.0
    retry_same_seed_max: int = 2
    retry_same_seed_resample: bool = False
    # [v3 · 三级回退阶梯] 失败后：先退回「死掉的那个盲注开始」重打几次 → 再退回「当前底注开始」
    # （= 3 个盲注前）→ 最后退回「整局开始」。三格都是「允许重打的次数」，全 0 = 关闭。
    retry_ladder: tuple[int, int, int] = (0, 0, 0)
    ladder_blind_snap_prob: float = 0.35  # 盲注起始快照的采样率（快照 ~0.5ms/个，采样省时间）
    ladder_blind_min_ante: int = 2  # 低于这个底注不留「盲注起始」快照（早期基本死不了）
    # [v3] 重掷 Boss 可达性：练习恢复里按概率构造「高致死 Boss + Director's Cut + $10」
    reroll_practice_prob: float = 0.0
    reroll_practice_min_ante: int = 4
    # [v3.1·第 4 次修订] 专职 reroll 练习 env 数：这些 env 每局结束都强制构造「DC + $10 + 杀手 Boss」
    # 的选盲注状态（不看 reroll_practice_prob）。原因：实测 `reroll_practice` 虽然命中 3 万次，
    # 但它在 65536 步里只占 **0.05%**，而策略给 `RerollBoss` 的概率只有 1.2%
    # ⇒ 每 update 只采到 ~0.4 个该动作，梯度几乎为 0（死锁）。
    reroll_practice_envs: int = 0
    # 在 reroll 练习状态里以该概率把动作**强制**成 RerollBoss（若合法）——否则 ~1% 的采样概率
    # 永远出不了样本。这是探索注入：forced 动作的 logp 仍按当前策略记，PPO 会让它的
    # advantage 决定该动作被抬高还是压低。
    reroll_practice_force_prob: float = 0.0
    # [v3] 买券/买 Luchador 探索奖励（前 N 步线性退火到 0）
    voucher_explore_bonus: float = 0.0
    voucher_explore_steps: int = 50_000_000
    # [v3 · 金钱规划] aux 头第 3 输出（预测 12 步后的钱）的损失系数
    money_coef: float = 0.0
    # [v3 · 小丑成长势能整形] PBRS 系数：r += k·(Φ(s')−Φ(s))，Φ = Σ小丑累计成长量。
    # 终局把 Φ 记 0 ⇒ 整局总 shaping = 0 ⇒ 最优策略不变，只是把「叠小丑」的收益挪到当步。
    growth_shaping: float = 0.0
    # ── [v3.1] ────────────────────────────────────────────────────────────────
    # 高分指引：清盲注时按「实际分数/目标分数」的余量再给 reward（见 env.rs）
    score_margin_coef: float = 0.0
    # 稀有动作探索：买「很少被买过」的中心给数据驱动的新颖度奖励（不用手写名单）
    purchase_novelty_bonus: float = 0.0
    purchase_novelty_steps: int = 300_000_000
    # 自模仿 SIL：自己赢过那局里的动作做加权回放（稀有动作加权）
    sil_coef: float = 0.0
    sil_rarity_boost: float = 1.0
    # [v3.1 · 第 9 次修订] 反事实 BC：强制探索注入的动作、且 critic 说它更好（adv>0）
    # ⇒ 直接对那一步做行为回归（不指望只占 0.3% 的 PPO 梯度去推动一个 ~0 概率的动作）
    cf_bc_coef: float = 0.0
    # 长视野辅助头：预测本局最终底注/8（aux 头第 4 个输出）
    ante_aux_coef: float = 0.0
    # Boss 课程：练习恢复时把 Boss 换成别的 Boss 的概率（同状态换 Boss 反事实）
    boss_swap_prob: float = 0.0
    # PLR² 打分：softmax 温度 + 陈旧度权重（温度 0 = 均匀采样）
    plr_temperature: float = 1.0
    plr_staleness: float = 0.25
    # ADR 难度带：练习局胜率落在 [low, high] 才算「学得动」
    bp_band_low: float = 0.25
    bp_band_high: float = 0.75
    # 商店练习混合：练习快照里「商店开局」的占比（其余用盲注开局）
    bp_shop_mix: float = 0.5
    # [v3 · 模仿学习] 攻略专家行为克隆：商店里出现「轮椅/成长」小丑就学着买；
    # 系数在 `expert_bc_steps` 步内线性退火到 0（先带路，再让 RL 自己走）。
    expert_keys: tuple[str, ...] = ()
    expert_bc_coef: float = 0.05
    expert_bc_steps: int = 50_000_000
    # [v3 · 组合自动发现] 验证过的组合文件（`logs/combos_verified.json`）：
    # 手里已有 A、商店出现 B ⇒ 给「买 B」当 BC 标签（凑组合）。
    combo_file: str = ""
    lr_plateau_patience: int = 0
    lr_min_scale: float = 0.125


def _unwrap_model(model: Any) -> BalatroEntityNet:
    """Return the underlying `BalatroEntityNet` whether compiled or eager."""
    return getattr(model, "_orig_mod", model)


class RolloutBuffer:
    """Host-pinned rollout storage for `(T, N)` trajectories."""

    def __init__(self, t_steps: int, n_envs: int, *, pin_memory: bool = False) -> None:
        self.t_steps = t_steps
        self.n_envs = n_envs
        kw = {"pin_memory": pin_memory}

        self.global_feats = torch.zeros((t_steps, n_envs, D_GLOBAL), dtype=torch.float32, **kw)
        self.tok_valid = torch.zeros((t_steps, n_envs, MAX_TOKENS), dtype=torch.bool, **kw)
        self.tok_kind = torch.zeros((t_steps, n_envs, MAX_TOKENS), dtype=torch.int16, **kw)
        self.tok_center = torch.zeros((t_steps, n_envs, MAX_TOKENS), dtype=torch.int16, **kw)
        self.tok_slot = torch.zeros((t_steps, n_envs, MAX_TOKENS), dtype=torch.int16, **kw)
        self.tok_feats = torch.zeros(
            (t_steps, n_envs, MAX_TOKENS, D_TOKEN), dtype=torch.float32, **kw
        )
        # Store play_previews in bf16 on CUDA to halve RAM & PCIe transfer (2.67 GB -> 1.33 GB).
        prev_dtype = torch.bfloat16 if pin_memory else torch.float32
        self.play_previews = torch.zeros(
            (t_steps, n_envs, NUM_SUBSETS, D_PREVIEW), dtype=prev_dtype, **kw
        )
        self.action_mask = torch.zeros((t_steps, n_envs, ACTION_DIM), dtype=torch.bool, **kw)
        self.is_macro = torch.zeros((t_steps, n_envs), dtype=torch.bool, **kw)

        self.actions = torch.zeros((t_steps, n_envs), dtype=torch.int64, **kw)
        # [v3 · 模仿学习] 专家（攻略）给的「该买哪个」动作 id，-1 = 这一步没有专家标签
        self.expert_act = torch.full((t_steps, n_envs), -1, dtype=torch.int16)
        self.log_probs = torch.zeros((t_steps, n_envs), dtype=torch.float32, **kw)
        self.v_tac = torch.zeros((t_steps, n_envs), dtype=torch.float32, **kw)
        self.v_mac = torch.zeros((t_steps, n_envs), dtype=torch.float32, **kw)
        self.rewards = torch.zeros((t_steps, n_envs), dtype=torch.float32, **kw)
        self.dones = torch.zeros((t_steps, n_envs), dtype=torch.bool, **kw)
        # [v2] 特权特征（非对称 critic）与 outcome 辅助目标
        self.priv_feats = torch.zeros((t_steps, n_envs, D_PRIV), dtype=torch.float32, **kw)
        self.ep_outcome = torch.zeros((t_steps, n_envs), dtype=torch.float32, **kw)
        self.aux_target = torch.zeros((t_steps, n_envs), dtype=torch.float32, **kw)
        self.aux_mask = torch.zeros((t_steps, n_envs), dtype=torch.bool, **kw)
        # [v2.1] outcome 辅助头 2 个标签：0=整局是否赢 / 1=当前盲注是否通过（STS2 fight outcome）
        self.blind_clear = torch.zeros((t_steps, n_envs), dtype=torch.bool, **kw)
        self.terminated = torch.zeros((t_steps, n_envs), dtype=torch.bool, **kw)
        self.blind_target = torch.zeros((t_steps, n_envs), dtype=torch.float32, **kw)
        self.blind_mask = torch.zeros((t_steps, n_envs), dtype=torch.bool, **kw)
        # [v2] future-readout 目标：12 步后的 returns + 有效掩码
        self.fut_target = torch.zeros((t_steps, n_envs), dtype=torch.float32, **kw)
        self.fut_mask = torch.zeros((t_steps, n_envs), dtype=torch.bool, **kw)
        # [v3 · 金钱规划] 12 步后的钱（dollars/25），给 aux 头第 3 个输出用（复用 fut_mask）
        self.money_target = torch.zeros((t_steps, n_envs), dtype=torch.float32, **kw)
        # [v3.1 · 自模仿 SIL] 这一步属于「最终赢了的那一局」吗（用于回放自己的成功）
        self.ep_won_step = torch.zeros((t_steps, n_envs), dtype=torch.bool, **kw)
        # [v3.1 · 长视野辅助头] 本局最终底注/8（广播到该局每一步）+ 有效掩码
        self.ante_target = torch.zeros((t_steps, n_envs), dtype=torch.float32, **kw)
        self.ante_mask = torch.zeros((t_steps, n_envs), dtype=torch.bool, **kw)
        # [v3.1 · 第 9 次修订] 这一步的动作是「强制探索」注入的吗（反事实 BC 用）
        self.forced = torch.zeros((t_steps, n_envs), dtype=torch.bool, **kw)
        # [v3.3 · 老师蒸馏 DAgger] 这一步的动作是**老师**代选的（该 env 由老师驱动）
        self.teacher_env = torch.zeros((t_steps, n_envs), dtype=torch.bool, **kw)


def _fix_optimizer_state_shapes(opt: torch.optim.Optimizer) -> int:
    """[v2.1] 把形状对不上的优化器状态（换了 head 的宽度后）换成零张量。

    `opt.load_state_dict()` 不会校验形状，直接 step 就会炸
    （`output with shape [1,256] doesn't match the broadcast shape [2,256]`）。
    这里把不匹配的动量/方差清零，保留 `step` 计数。
    """
    fixed = 0
    for p, st in opt.state.items():
        if not st:
            continue
        for k, v in list(st.items()):
            if k == "step":  # 标量计数，不碰（清了会把 bias correction 弄成 0）
                continue
            if torch.is_tensor(v) and v.ndim > 0 and v.shape != p.shape:
                st[k] = torch.zeros_like(p)
                fixed += 1
    return fixed


# [v3] 重掷 Boss 可达性：把练习局快照改造成「高致死 Boss + Director's Cut + ≥$10」的选盲注状态。
# 依据：金注 400 局里 Director's Cut 出现 58 局、机器人一次没买 ⇒ reroll_boss 合法 0 次，
# 这个动作价值永远学不到。构造化练习（照 SpireNet 的 supplied-deck practice）让它真的遇到。
REROLL_KILLER_BOSSES: tuple[str, ...] = (
    "bl_wall", "bl_needle", "bl_water", "bl_mouth", "bl_club",
    "bl_eye", "bl_arm", "bl_wheel", "bl_flint", "bl_fish",
)
V_DIRECTORS_CUT_KEY = "v_directors_cut"


def construct_reroll_snapshot(snap_json: str, boss_key: str, money: float = 10.0) -> str | None:
    """改一份 BlindSelect 快照：给 Director's Cut 券、补钱、把本底注 Boss 换成一个「致死 Boss」。

    返回新快照 JSON；如果不是选盲注阶段 / 结构不符则返回 None（调用方跳过）。
    """
    try:
        snap = json.loads(snap_json)
    except Exception:  # noqa: BLE001
        return None
    if snap.get("phase") != "blind_select":
        return None
    sets = snap.setdefault("sets", {})
    used = list(sets.get("used_vouchers") or [])
    if V_DIRECTORS_CUT_KEY not in used:
        used.append(V_DIRECTORS_CUT_KEY)
    sets["used_vouchers"] = used
    game = snap.setdefault("game", {})
    game["dollars"] = max(float(game.get("dollars", 0.0)), float(money))
    rr = snap.setdefault("round_resets", {})
    choices = rr.setdefault("blind_choices", {})
    choices["Boss"] = boss_key
    rr["boss_rerolled"] = False
    return json.dumps(snap)


# [v3] 买「稀有高价值道具」的探索奖励：Director's Cut / Retcon 优惠券、Luchador 小丑。
# 金注 400 局里机器人从未买过 Director's Cut ⇒ reroll_boss 永远不合法；给一个随步数退火的
# 小奖励让这条支线先被探索到（之后靠 critic 自己决定值不值）。
VOUCHER_BUY_ACT_START = 1295  # 4 个优惠券槽位
ACT_REROLL_BOSS = 1276  # 「重掷 Boss」动作位（constants.rs: ACT_META_START + 2）
SHOP_BUY_ACT_START = 1283  # 6 个商店卡槽位
VOUCHER_TOKEN_START = 40  # VOUCHER_SLICE = 40..44
SHOP_CARD_TOKEN_START = 34  # SHOP_CARD_SLICE = 34..40
TOK_JOKER_START = 16  # JOKER_SLICE = 16..28
TOK_CONSUMABLE_START = 28  # CONSUMABLE_SLICE = 28..34
TOK_CENTER_DIRECTORS_CUT = 231  # CenterId(230) + 1
TOK_CENTER_RETCON = 232  # CenterId(231) + 1
TOK_CENTER_LUCHADOR = 77  # CenterId(76) + 1

# [v3.3 · 蒸馏族加权] 动作族区间（见 external/PRNT/crates/balatro-fast/src/constants.rs）
# 诊断（2026-12-23，`scratch_probe/distill_error_breakdown.py`，14,400 个决策）：
#   · **34.3%** 的决策是「交换位置」（`max_free_moves=6`，每回合能烧 6 次免费挪牌/换牌位），
#     对胜负几乎没影响，却吃掉 **19%** 的蒸馏算力；
#   · **卖小丑**一致率只有 36.8%、KL 2.063，一项就占总 KL **29.5%**（老师还很自信 0.876）；
#   · 商店经济学（买 76% / 重掷 67% / 跳卡包 55%）都偏低且老师自信高 ⇒ 真正没抄到的是这里。
# 所以给 KL 加「按动作族加权」：免费挪牌×小、商店经济×大（默认都 1.0 = 不加权）。
ACT_SWAP_JOKER_RIGHT_START = 1333  # 11 个「小丑右移」
ACT_SWAP_HAND_RIGHT_START = 1344  # 15 个「手牌右移」
ACT_SELL_JOKER_START = 1309  # 12 个「卖小丑」
ACT_SELL_CONSUMABLE_START = 1321  # 6 个
ACT_USE_CONSUMABLE_START = 1327  # 6 个
ACT_REDEEM_VOUCHER_START = 1295  # 4 个
ACT_OPEN_BOOSTER_START = 1299  # 4 个
ACT_PICK_PACK_START = 1303  # 6 个
ACT_SORT_HAND_START = 1281  # 2 个（按点数/花色排序）
ACT_REROLL_SHOP = 1278
# ⚠️ 两个权重区间表定义在下面（`BUY_AND_USE_ACT_START` 之后），别在这儿提前引用。


def teacher_action_weights(
    free_weight: float, shop_weight: float, device: Any
) -> torch.Tensor | None:
    """[v3.3 · 蒸馏族加权] 长度 `ACTION_DIM` 的「每个动作的 KL 权重」。

    两个系数都是 1.0 时返回 `None`（= 不加权，与老口径逐位一致）。
    """
    if abs(free_weight - 1.0) < 1e-12 and abs(shop_weight - 1.0) < 1e-12:
        return None
    w = torch.ones(ACTION_DIM, dtype=torch.float32)
    for lo, hi in _FREE_ACTION_RANGES:
        w[lo:hi] = float(free_weight)
    for lo, hi in _SHOP_ACTION_RANGES:
        w[lo:hi] = float(shop_weight)
    return w.to(device)


def voucher_explore_bonus(
    batch: Any, acts: np.ndarray, cfg: Any, global_step: int
) -> np.ndarray | None:
    """返回这一步的探索奖励向量（无命中则 None）。"""
    if cfg.voucher_explore_bonus <= 0.0:
        return None
    anneal = 1.0 - float(global_step) / max(1.0, float(cfg.voucher_explore_steps))
    if anneal <= 0.0:
        return None
    n = int(acts.shape[0])
    bonus = np.zeros(n, dtype=np.float32)
    va = (acts >= VOUCHER_BUY_ACT_START) & (acts < VOUCHER_BUY_ACT_START + 4)
    if bool(va.any()):
        idx = np.flatnonzero(va)
        slot = acts[idx] - VOUCHER_BUY_ACT_START
        centers = batch.tok_center[idx, VOUCHER_TOKEN_START + slot]
        hit = (centers == TOK_CENTER_DIRECTORS_CUT) | (centers == TOK_CENTER_RETCON)
        bonus[idx[hit]] += cfg.voucher_explore_bonus * anneal
    ba = (acts >= SHOP_BUY_ACT_START) & (acts < SHOP_BUY_ACT_START + 6)
    if bool(ba.any()):
        idx = np.flatnonzero(ba)
        slot = acts[idx] - SHOP_BUY_ACT_START
        centers = batch.tok_center[idx, SHOP_CARD_TOKEN_START + slot]
        hit = centers == TOK_CENTER_LUCHADOR
        bonus[idx[hit]] += cfg.voucher_explore_bonus * anneal
    return bonus if float(bonus.max()) > 0.0 else None


# ─────────────────── [v3.1 · 稀有动作探索：数据驱动的新颖度奖励] ───────────────────
# 问题：66 种小丑/消耗品（n≥20 的商店机会）**一次都没被买过**，包括 j_baron / j_dna /
# j_madness / j_castle / j_red_card / j_smeared / j_four_fingers / j_shortcut / j_luchador
# 和一批塔罗。这些动作采样不到 ⇒ 永远没有梯度 ⇒ 价值永远学不出来（「买概率 0」的自锁）。
# 老办法是手写名单（voucher_explore_bonus 只覆盖 3 张券）。这里换成**数据驱动**：
#   给每个中心记「历史上被买过几次」，奖励 = coef·退火/(1+count)。买得越少给得越多，
#   买过就不再给 ⇒ 自动覆盖所有冷门道具（含以后新挖出来的组合搭档）。
BUY_AND_USE_ACT_START = 1289  # 6 个「买并用」槽位


# [v3.3 · 蒸馏族加权] 两类动作区间（定义在这里是因为 BUY_AND_USE_ACT_START 在上面才出现）
# 「免费/无营养」动作：排序手牌 + 交换位置
_FREE_ACTION_RANGES: tuple[tuple[int, int], ...] = (
    (ACT_SORT_HAND_START, ACT_SORT_HAND_START + 2),
    (ACT_SWAP_JOKER_RIGHT_START, ACT_SWAP_HAND_RIGHT_START + 15),
)
# 「商店经济学」动作：买/买并用/兑券/开包/选包内卡/卖小丑/卖消耗品/用消耗品/重掷商店
_SHOP_ACTION_RANGES: tuple[tuple[int, int], ...] = (
    (SHOP_BUY_ACT_START, SHOP_BUY_ACT_START + 6),
    (BUY_AND_USE_ACT_START, BUY_AND_USE_ACT_START + 6),
    (ACT_REDEEM_VOUCHER_START, ACT_REDEEM_VOUCHER_START + 4),
    (ACT_OPEN_BOOSTER_START, ACT_OPEN_BOOSTER_START + 4),
    (ACT_PICK_PACK_START, ACT_PICK_PACK_START + 6),
    (ACT_SELL_JOKER_START, ACT_SELL_JOKER_START + 12),
    (ACT_SELL_CONSUMABLE_START, ACT_SELL_CONSUMABLE_START + 6),
    (ACT_USE_CONSUMABLE_START, ACT_USE_CONSUMABLE_START + 6),
    (ACT_REROLL_SHOP, ACT_REROLL_SHOP + 1),
)


class PurchaseCounts:
    """统计每个 center（tok_center 值 = id+1）被「买」了多少次，并给冷门的发探索奖励。"""

    def __init__(self) -> None:
        self.counts: dict[int, int] = {}
        self.total_bonus_events = 0

    def bonus(
        self, batch: Any, acts: np.ndarray, cfg: Any, global_step: int
    ) -> np.ndarray | None:
        if cfg.purchase_novelty_bonus <= 0.0:
            return None
        anneal = 1.0 - float(global_step) / max(1.0, float(cfg.purchase_novelty_steps))
        if anneal <= 0.0:
            return None
        n = int(acts.shape[0])
        bonus = np.zeros(n, dtype=np.float32)
        picks: list[tuple[int, int]] = []
        for start, width, tok_start in (
            (SHOP_BUY_ACT_START, 6, SHOP_CARD_TOKEN_START),
            (BUY_AND_USE_ACT_START, 6, SHOP_CARD_TOKEN_START),
            (VOUCHER_BUY_ACT_START, 4, VOUCHER_TOKEN_START),
        ):
            m = (acts >= start) & (acts < start + width)
            if not bool(m.any()):
                continue
            for e in np.flatnonzero(m):
                slot = int(acts[e] - start)
                c = int(batch.tok_center[e, tok_start + slot])
                if c > 0:
                    picks.append((int(e), c))
        if not picks:
            return None
        for e, c in picks:
            k = self.counts.get(c, 0)
            bonus[e] += cfg.purchase_novelty_bonus * anneal / (1.0 + k)
            self.total_bonus_events += 1
        for _, c in picks:  # 先算奖励再累加计数（第一次买拿满额）
            self.counts[c] = self.counts.get(c, 0) + 1
        return bonus if float(bonus.max()) > 0.0 else None

    def stats(self) -> dict[str, float]:
        return {
            "novelty_events": float(self.total_bonus_events),
            "novelty_centers": float(len(self.counts)),
        }


# ─────────────────── [v3.1 · Boss 课程：同状态换 Boss 反事实] ───────────────────
# 同一份快照，把 Boss 换成另一个 Boss 再打一局 —— 就是「在同一个局面下我对不同 Boss 的本事
# 差多少」的**自监督 regret 代理**（UED/PAIRED 的思路，不需要最优值 oracle）。
# 换出来的新快照会作为独立条目进练习池，按自己的胜负率被 PLR 打分重采样。
def swap_boss_snapshot(snap_json: str, boss_key: str) -> str | None:
    """把选盲注快照的 Boss 换成 `boss_key`（不动钱和券）。不是选盲注阶段就返回 None。"""
    try:
        snap = json.loads(snap_json)
    except Exception:  # noqa: BLE001
        return None
    if snap.get("phase") != "blind_select":
        return None
    rr = snap.setdefault("round_resets", {})
    choices = rr.setdefault("blind_choices", {})
    choices["Boss"] = boss_key
    rr["boss_rerolled"] = False
    return json.dumps(snap)


# 全部「普通 Boss」key（不含 5 张终局 Boss，那几张只在底注 8 的最后一关出现）
ALL_BOSS_KEYS: tuple[str, ...] = (
    "bl_wall", "bl_needle", "bl_water", "bl_mouth", "bl_club", "bl_eye", "bl_arm",
    "bl_wheel", "bl_flint", "bl_fish", "bl_manacle", "bl_serpent", "bl_goad", "bl_house",
    "bl_mark", "bl_head", "bl_pillar", "bl_window", "bl_hook", "bl_tooth", "bl_ox",
    "bl_plant", "bl_psychic",
)


# ─────────────────── [v3 · 模仿学习] 攻略「专家」行为克隆 ───────────────────
# 社区攻略里的「轮椅」小丑（B站金注实况/强度榜）：Runner+Shortcut、Hologram+Certificate、
# Hanging Chad+Photograph、Baron+Mime、Blueprint/Brainstorm、Red Card/Flash Card/Madness…
# 这些牌大多**当期没有收益、要靠养**，策略在商店里给它们的概率几乎是 0（实测见
# logs/joker_pick_probe_v2.json：DNA / Hologram / Madness / Invisible / Campfire / Obelisk /
# Hit the Road 都是 0.00%，Runner 2.7%、Red Card 1.2%），于是永远学不会「买下来养」。
# 这里做行为克隆：商店里出现名单上的小丑且买得起 → 给该买动作当标签，
# 在 PPO 更新里加一项 `bc_coef · CE(masked_logits, expert_act)`，系数随训练线性退火到 0。

EXPERT_GROWTH_JOKERS: tuple[str, ...] = (
    # 成长型（我们 Φ/`--growth-shaping` 建模的那些）
    "j_runner", "j_hologram", "j_red_card", "j_flash", "j_madness", "j_square",
    "j_green_joker", "j_castle", "j_wee", "j_obelisk", "j_invisible", "j_campfire",
    "j_yorick", "j_hit_the_road", "j_vampire", "j_constellation", "j_trousers",
    "j_ride_the_bus", "j_dna", "j_ceremonial",
)
EXPERT_CORE_JOKERS: tuple[str, ...] = (
    # 攻略里的核心倍率 / 复制 / 组合件
    "j_blueprint", "j_brainstorm", "j_photograph", "j_hanging_chad", "j_baron",
    "j_mime", "j_certificate", "j_shortcut", "j_stone", "j_perkeo", "j_caino",
    "j_triboulet", "j_duo", "j_seeing_double", "j_blackboard", "j_card_sharp",
)


def expert_center_ids(keys: tuple[str, ...]) -> dict[int, str]:
    """把 key 名单换成 `{tok_center 值: key}`（tok_center 存的是 center id + 1）。"""
    from prnt.env import center_id_by_key

    ids = center_id_by_key()
    out: dict[int, str] = {}
    for k in keys:
        if k in ids:
            out[ids[k] + 1] = k
    return out


def combo_partner_map(path: str) -> dict[int, set[int]]:
    """[v3 · 组合自动发现] 读 `logs/combos_verified.json` → `{tok_center: {搭档的 tok_center}}`。

    验证过的组合（`src/discover_combos.py` 从引擎实现里挖 + 在引擎里跑出来验证）用来生成
    「凑组合」的行为克隆标签：手里已有 A，商店出现 B ⇒ 该买 B。
    """
    from prnt.env import center_id_by_key

    p = Path(path)
    if not p.exists():
        return {}
    data = json.loads(p.read_text(encoding="utf-8"))
    ids = center_id_by_key()
    out: dict[int, set[int]] = {}
    for row in data.get("verified", []):
        a, b = row.get("a"), row.get("b")
        if a in ids and b in ids:
            out.setdefault(ids[a] + 1, set()).add(ids[b] + 1)
            out.setdefault(ids[b] + 1, set()).add(ids[a] + 1)
    return out


def expert_shop_labels(
    batch: Any,
    expert_ids: dict[int, str],
    combo_partner: dict[int, set[int]] | None = None,
) -> np.ndarray:
    """商店阶段里该买哪个：优先「专家名单上的小丑」，其次「已验证组合的搭档」。

    只看「买」（`ACT_BUY_SHOP_START + slot`）和「兑券」（`VOUCHER_BUY_ACT_START + slot`），
    不看买并用（消耗品才用得上）；合法性与买得起已经体现在 `action_mask` 里，所以直接拿
    mask 判定。搭档可以是小丑 / 消耗品 / 优惠券（`combos_verified.json` 里宽扫出来的那些）。
    """
    n = int(batch.global_feats.shape[0])
    out = np.full(n, -1, dtype=np.int16)
    phase = np.argmax(batch.global_feats[:, :7], axis=1)
    for e in np.flatnonzero(phase == 3):  # Phase::Shop
        for slot in range(6):
            t = SHOP_CARD_TOKEN_START + slot
            if not batch.tok_valid[e, t]:
                continue
            cid = int(batch.tok_center[e, t])
            if cid not in expert_ids:
                continue
            a = SHOP_BUY_ACT_START + slot
            if batch.action_mask[e, a]:
                out[e] = a
                break
        if out[e] >= 0 or not combo_partner:
            continue
        # 「凑组合」：手里已有（小丑 **或** 消耗品）→ 它验证过的搭档有没有在货架上 / 券槽里
        held: list[int] = []
        for start, count in ((TOK_JOKER_START, 12), (TOK_CONSUMABLE_START, 6)):
            cs = batch.tok_center[e, start : start + count]
            vs = batch.tok_valid[e, start : start + count]
            held += [int(c) for c, v in zip(cs, vs) if v]
        want: set[int] = set()
        for c in held:
            if c in combo_partner:
                want |= combo_partner[c]
        if not want:
            continue
        for slot in range(6):
            t = SHOP_CARD_TOKEN_START + slot
            if not batch.tok_valid[e, t]:
                continue
            if int(batch.tok_center[e, t]) in want:
                a = SHOP_BUY_ACT_START + slot
                if batch.action_mask[e, a]:
                    out[e] = a
                    break
        if out[e] >= 0:
            continue
        # 搭档是**优惠券**：券不是商店卡槽，得走「兑券」动作
        for slot in range(4):
            t = VOUCHER_TOKEN_START + slot
            if not batch.tok_valid[e, t]:
                continue
            if int(batch.tok_center[e, t]) in want:
                a = VOUCHER_BUY_ACT_START + slot
                if batch.action_mask[e, a]:
                    out[e] = a
                    break
    return out


def _standardize_masked(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Standardize elements selected by `mask` independently; leave others untouched."""
    count = int(mask.sum().item())
    if count <= 1:
        return x
    vals = x[mask]
    mean = vals.mean()
    std = vals.std(unbiased=False).clamp(min=1e-6)
    out = x.clone()
    out[mask] = (vals - mean) / std
    return out


def teacher_kl_coef_at(
    global_step: int, teacher_kl: float, teacher_kl_steps: int, distill_only_steps: int
) -> float:
    """[v3.3 · 老师在线蒸馏] 第 `global_step` 步该用的 KL 系数（退火表）。

    时间线（`distill_only_steps = T0`，`teacher_kl_steps = T1`）：
      - `0 ≤ s < T0`：**纯蒸馏**期，系数恒为 `teacher_kl`（RL 的 pg 项被 `rl_scale=0` 关掉）
      - `T0 ≤ s < T0+T1`：RL 接手，系数在 T1 步内从 `teacher_kl` 线性退到 **0**（老师自己退场，
        否则学生会永远被老师封顶 —— Kickstarting 论文 1803.03835 的核心就是「自我调节退火」）
      - `s ≥ T0+T1`：纯 RL（系数 0）
    `teacher_kl_steps ≤ 0` = 不退火（恒定），只建议做对照实验时用。
    """
    if teacher_kl <= 0.0:
        return 0.0
    t0 = max(0, int(distill_only_steps))
    if teacher_kl_steps <= 0:
        return float(teacher_kl)
    past = max(0, int(global_step) - t0)
    return float(teacher_kl) * max(0.0, 1.0 - past / float(teacher_kl_steps))


def rl_scale_at(global_step: int, distill_only_steps: int) -> float:
    """[v3.3 · 先蒸馏再 RL] 纯蒸馏期返回 0（关掉策略梯度与熵项），之后返回 1。"""
    return 0.0 if int(global_step) < max(0, int(distill_only_steps)) else 1.0


def _load_teacher_net(
    path: str, device: torch.device
) -> tuple[Any, int]:
    """[v3.3 · 老师在线蒸馏] 载入冻结的 teacher（v3.2 权重）→ `(net, 全局特征宽度)`。

    teacher 与 student 只差「全局特征那一段的宽度」：v3.2 是 467 维（`g[441..467]`
    是顺序预览），v3.3 加了 12 维历史统计变成 479 维（`g[467..479]`，**追加在末尾**）。
    `load_state_dict_compat` 会把老权重的 467 列补 0 到 479 列 ⇒ **多出的 12 列权重恒为 0**，
    于是喂满 479 维也等价于喂 467 维（老师的函数与它训练时逐位一致）。
    这里同时返回 `n_global`，`ppo_update` 里按它切片（双保险）。

    权重来源可以是完整检查点（`model`/`ema` + 优化器状态）也可以是
    `src/_slim_ckpt.py` 压出来的小文件（只有 `ema`，~21MB）。优先用 EMA（评测口径）。
    """
    ck = torch.load(Path(path), map_location="cpu", weights_only=False)
    if not isinstance(ck, dict) or ("ema" not in ck and "model" not in ck):
        raise SystemExit(f"[teacher] {path} 里没有 ema/model 权重")
    saved = dict(ck.get("model_config") or {})
    fields = set(getattr(ModelConfig, "__dataclass_fields__", {}))
    # 只用它自己存的字段（v3.2 的 model_config 里还没有 pool_max/sub_attn 两个键 ⇒ 走默认 False）
    tmcfg = ModelConfig(**{k: v for k, v in saved.items() if k in fields})
    tnet = BalatroEntityNet(tmcfg)
    sd = ck.get("ema") or ck.get("model") or {}
    sd = {k.removeprefix("_orig_mod."): v for k, v in sd.items()}
    gp_key = "global_proj.0.weight"
    saved_width = int(sd[gp_key].shape[1]) if gp_key in sd else -1
    patched = load_state_dict_compat(tnet, sd)
    tnet.eval().to(device)
    for p in tnet.parameters():
        p.requires_grad_(False)
    n_global = int(tnet.global_proj[0].in_features)
    inert = n_global - saved_width if saved_width > 0 else 0
    if inert > 0:
        w = tnet.global_proj[0].weight.detach()
        assert float(w[:, saved_width:].abs().max()) == 0.0, (
            "[teacher] 补零列不是 0 —— 老师看到的输入会和它训练时不一致"
        )
        print(
            f"[teacher] 全局特征 {saved_width} 维 → 补零到 {n_global}（多出的 {inert} 列权重恒 0，"
            f"老师的行为与它训练时一致）；补齐的键 {len(patched)} 个",
            flush=True,
        )
    return tnet, n_global


def ppo_update(
    model: Any,
    opt_muon: torch.optim.Optimizer,
    opt_adam: torch.optim.Optimizer,
    ema: ModelEMA,
    buf: RolloutBuffer,
    advantages: torch.Tensor,  # (T, N) on CPU
    returns: torch.Tensor,  # (T, N) on CPU
    cfg: TrainConfig,
    device: torch.device,
    bc_coef: float = 0.0,
    pc: dict[int, int] | None = None,
    teacher: Any = None,
    teacher_global: int = 0,
    teacher_kl: float = 0.0,
    rl_scale: float = 1.0,
    teacher_weights: torch.Tensor | None = None,
) -> dict[str, float]:
    """Run clipped PPO epochs with separate tactical/macro advantage norm & HL-Gauss critics.

    `bc_coef` = 本轮的专家行为克隆系数（已经过退火；0 = 不用专家标签）。
    `teacher_kl` = 本轮的老师蒸馏系数（已退火；0 = 不用老师）。
    `rl_scale` = 策略梯度/熵项的缩放（先蒸馏再 RL：纯蒸馏阶段传 0）。
    """
    raw_model = _unwrap_model(model)
    t_steps, n_envs = buf.rewards.shape
    total_b = t_steps * n_envs

    flat_is_macro = buf.is_macro.reshape(total_b)
    flat_adv = advantages.reshape(total_b)
    # [v3.3 · 老师蒸馏 DAgger] 「动作由老师代选」的样本是 off-policy 的 ⇒ 不进策略梯度 / KL 统计
    # （它们的 returns、value、aux 目标仍然是真实对局的结果，照旧用）。
    flat_tch = buf.teacher_env.reshape(total_b)
    flat_onpol = ~flat_tch
    # AlphaDefect Section 2.3: standardize tactical & macro advantages independently.
    # [v3.3] 只用 on-policy 样本做标准化（别让老师代选的 off-policy 样本污染均值/方差）
    flat_adv = _standardize_masked(flat_adv, flat_onpol & ~flat_is_macro)
    flat_adv = _standardize_masked(flat_adv, flat_onpol & flat_is_macro)

    flat_ret = returns.reshape(total_b)
    flat_act = buf.actions.reshape(total_b)
    flat_old_lp = buf.log_probs.reshape(total_b)
    # [v3 · 模仿学习] 专家标签（-1 = 无）
    flat_expert = buf.expert_act.reshape(total_b)
    flat_has_expert = flat_expert >= 0

    flat_g = buf.global_feats.reshape(total_b, D_GLOBAL)
    flat_tv = buf.tok_valid.reshape(total_b, MAX_TOKENS)
    flat_tk = buf.tok_kind.reshape(total_b, MAX_TOKENS)
    flat_tc = buf.tok_center.reshape(total_b, MAX_TOKENS)
    flat_ts = buf.tok_slot.reshape(total_b, MAX_TOKENS)
    flat_tf = buf.tok_feats.reshape(total_b, MAX_TOKENS, D_TOKEN)
    flat_pr = buf.play_previews.reshape(total_b, NUM_SUBSETS, D_PREVIEW)
    flat_mk = buf.action_mask.reshape(total_b, ACTION_DIM)
    # [v2] 特权特征 + outcome 辅助目标
    flat_pf = buf.priv_feats.reshape(total_b, D_PRIV)
    flat_aux_t = buf.aux_target.reshape(total_b)
    flat_aux_m = buf.aux_mask.reshape(total_b)
    flat_bld_t = buf.blind_target.reshape(total_b)
    flat_bld_m = buf.blind_mask.reshape(total_b)
    # [v3.1 · SIL] 属于「最终赢了那一局」的步 + [v3.1 · 长视野] 本局最终底注标签
    flat_ep_won = buf.ep_won_step.reshape(total_b)
    # [v3.1 · 第 9 次修订] 「这一步的动作是强制探索注入的」
    flat_forced = buf.forced.reshape(total_b)
    flat_ante_t = buf.ante_target.reshape(total_b)
    flat_ante_m = buf.ante_mask.reshape(total_b)
    # [v2] future-readout 目标（12 步后的 returns）
    flat_fut_t = buf.fut_target.reshape(total_b)
    flat_fut_m = buf.fut_mask.reshape(total_b)
    flat_mon_t = buf.money_target.reshape(total_b)

    model.train()
    mb = min(cfg.minibatch_size, total_b)
    micro = min(cfg.microbatch_size, mb)
    pg_losses: list[float] = []
    v_losses: list[float] = []
    aux_losses: list[float] = []
    fut_losses: list[float] = []
    money_losses: list[float] = []
    bc_losses: list[float] = []
    ante_losses: list[float] = []
    sil_losses: list[float] = []
    cf_losses: list[float] = []
    ent_tac_list: list[float] = []
    ent_mac_list: list[float] = []
    kls: list[float] = []
    clip_fracs: list[float] = []
    early_stopped = False
    # [v3.3 · 老师在线蒸馏] 本轮的平均蒸馏损失 / top-1 一致率统计
    tkl_losses: list[float] = []
    tkl_raw_list: list[float] = []
    tkl_cnt = 0
    tkl_agree_sum = 0.0

    for _epoch in range(cfg.ppo_epochs):
        perm = torch.randperm(total_b)
        for start in range(0, total_b, mb):
            mb_idx = perm[start : start + mb]
            mb_len = int(mb_idx.numel())

            opt_muon.zero_grad(set_to_none=True)
            opt_adam.zero_grad(set_to_none=True)

            mb_kl_sum = 0.0
            mb_clip_sum = 0.0
            mb_pg_sum = 0.0
            mb_vf_sum = 0.0
            mb_aux_sum = 0.0
            mb_fut_sum = 0.0
            mb_money_sum = 0.0
            mb_bc_sum = 0.0
            mb_ante_sum = 0.0
            mb_sil_sum = 0.0
            mb_cf_sum = 0.0
            mb_tkl_loss_sum = 0.0
            mb_tkl_raw_sum = 0.0
            mb_agree_sum = 0.0
            mb_tkl_cnt = 0
            mb_tac_ent_sum = 0.0
            mb_tac_cnt = 0
            mb_mac_ent_sum = 0.0
            mb_mac_cnt = 0

            for m_start in range(0, mb_len, micro):
                idx = mb_idx[m_start : m_start + micro]
                chunk_len = int(idx.numel())
                weight = chunk_len / mb_len

                g = flat_g[idx].to(device, non_blocking=True)
                tv = flat_tv[idx].to(device, non_blocking=True)
                tk = flat_tk[idx].to(device, non_blocking=True)
                tc = flat_tc[idx].to(device, non_blocking=True)
                ts = flat_ts[idx].to(device, non_blocking=True)
                tf = flat_tf[idx].to(device, non_blocking=True)
                pr = flat_pr[idx].to(device, non_blocking=True)
                mk = flat_mk[idx].to(device, non_blocking=True)
                pf = flat_pf[idx].to(device, non_blocking=True)

                act = flat_act[idx].to(device, non_blocking=True)
                old_lp = flat_old_lp[idx].to(device, non_blocking=True)
                adv = flat_adv[idx].to(device, non_blocking=True)
                ret = flat_ret[idx].to(device, non_blocking=True)
                mac = flat_is_macro[idx].to(device, non_blocking=True)
                tac = ~mac

                logits, _, _, v_tac_logits, v_mac_logits, aux_logit, future_corr = model(
                    g, tv, tk, tc, ts, tf, pr, mk, pf
                )
                log_probs_all = F.log_softmax(logits, dim=-1)
                probs_all = log_probs_all.exp()
                new_lp = log_probs_all.gather(-1, act.unsqueeze(-1)).squeeze(-1)

                entropy = -(probs_all * log_probs_all.clamp(min=-100.0)).sum(dim=-1)

                # [v3.3 · 老师在线蒸馏 Kickstarting] 冻结 teacher 在同一状态上的动作分布
                # → KL(teacher‖student)，只在合法动作上求（非法列在两边都是 -1e9，用
                # torch.where 先置 0 再求和，避免 0*inf 变成 NaN 污染整批）。
                if teacher is not None and teacher_kl > 0.0:
                    with torch.no_grad():
                        t_logits, *_ = teacher(
                            g[:, :teacher_global], tv, tk, tc, ts, tf, pr, mk, pf
                        )
                        t_logp = F.log_softmax(t_logits.float(), dim=-1)
                        t_prob = t_logp.exp()
                        t_top = t_logits.argmax(dim=-1)
                    s_logp = F.log_softmax(logits.float(), dim=-1)
                    tkl_all = torch.where(
                        mk, t_prob * (t_logp - s_logp), torch.zeros_like(t_logp)
                    ).sum(dim=-1)
                    # 未加权的 KL（指标口径，和之前的历史曲线可比）
                    tkl_raw = tkl_all.mean()
                    if teacher_weights is not None:
                        # [v3.3 · 族加权] 按**老师的 argmax 动作**落到哪个族来给这一步加权
                        # （免费挪牌×teacher_free_weight、商店经济×teacher_shop_weight）。
                        # 除以平均权重 ⇒ 系数的整体尺度不变（`--teacher-kl` 不用重调）。
                        _w = teacher_weights[t_top.clamp(0, ACTION_DIM - 1)]
                        teacher_loss = (tkl_all * _w).mean() / _w.mean().clamp(min=1e-6)
                    else:
                        teacher_loss = tkl_raw
                    with torch.no_grad():
                        mb_tkl_cnt += chunk_len
                        mb_tkl_raw_sum += float(tkl_raw.item()) * chunk_len
                        mb_agree_sum += float(
                            (t_top == logits.argmax(dim=-1)).float().sum().item()
                        )
                else:
                    teacher_loss = torch.zeros((), device=device)

                log_ratio = (new_lp - old_lp).clamp(-20.0, 20.0)
                ratio = log_ratio.exp()
                # [v3.3 · DAgger] 老师代选的样本（off-policy）不进 KL 统计与策略梯度
                onp = flat_onpol[idx].to(device)
                mb_kl_ratio = torch.where(onp, (ratio - 1.0) - log_ratio, torch.zeros_like(ratio))
                with torch.no_grad():
                    mb_kl_sum += float(mb_kl_ratio.sum().item())
                    mb_clip_sum += float(
                        ((ratio - 1.0).abs() > cfg.clip_eps).float().mul(onp).sum().item()
                    )

                surr1 = ratio * adv
                surr2 = ratio.clamp(1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv
                _pg_elem = -torch.min(surr1, surr2)
                _n_onp = float(onp.sum().item())
                if _n_onp > 0.0:
                    pg_loss = (_pg_elem * onp.float()).sum() / _n_onp
                else:  # 整个 minibatch 都是老师代选的（极端设置）⇒ 这一步没有策略梯度
                    pg_loss = torch.zeros((), device=device)

                v_loss_tac = raw_model.hl_gauss_loss(v_tac_logits, ret)
                v_loss_mac = raw_model.hl_gauss_loss(v_mac_logits, ret)
                v_loss = torch.where(mac, v_loss_mac, v_loss_tac).mean()

                # [v2.1] outcome 辅助头损失（2 个输出）：0=本局是否赢 / 1=当前盲注是否通过
                if cfg.aux_coef > 0.0 and bool((flat_aux_m[idx] | flat_bld_m[idx]).any()):
                    a_t = flat_aux_t[idx].to(device, non_blocking=True)
                    a_m = flat_aux_m[idx].to(device, non_blocking=True)
                    b_t = flat_bld_t[idx].to(device, non_blocking=True)
                    b_m = flat_bld_m[idx].to(device, non_blocking=True)
                    if aux_logit.dim() > 1 and aux_logit.shape[-1] >= 2:
                        lg_win, lg_blind = aux_logit[:, 0], aux_logit[:, 1]
                    else:  # 单输出旧结构兜底
                        lg_win, lg_blind = aux_logit.reshape(-1), aux_logit.reshape(-1)
                    aux_all = (
                        F.binary_cross_entropy_with_logits(lg_win, a_t, reduction="none")
                        * a_m.float()
                        + F.binary_cross_entropy_with_logits(lg_blind, b_t, reduction="none")
                        * b_m.float()
                    )
                    aux_loss = aux_all.sum() / (
                        a_m.float().sum() + b_m.float().sum()
                    ).clamp(min=1.0)
                else:
                    aux_loss = torch.zeros((), device=device)

                ent_coef = torch.where(
                    mac,
                    torch.full_like(entropy, cfg.ent_coef_mac),
                    torch.full_like(entropy, cfg.ent_coef_tac),
                )
                # [v3.3 · DAgger] 熵奖励也只算 on-policy 样本（when 没开 DAgger 时 onp 全 True，
                # 与原来的 `.mean()` 等价）
                ent_bonus = (ent_coef * entropy * onp.float()).sum() / onp.float().sum().clamp(min=1.0)

                # [v2/v3] future-readout loss：对**所有**动作族（出牌/弃牌/meta/买券/开包/买卖…）
                # 预测「12 步后的价值目标」（AlphaDefect §2.2，horizon=12，系数默认 0.05），
                # 只在被选中的动作上监督。=> 每个动作都有逐候选价值估算。
                if cfg.future_coef > 0.0:
                    fut_ai = act.clamp(0, ACTION_DIM - 1)
                    fut_pred = future_corr.gather(1, fut_ai.unsqueeze(-1)).squeeze(-1)
                    fut_t = flat_fut_t[idx].to(device, non_blocking=True)
                    fut_m = flat_fut_m[idx].to(device, non_blocking=True)
                    if bool(fut_m.any()):
                        fut_err = (fut_pred - fut_t) ** 2
                        future_loss = (fut_err * fut_m.float()).sum() / fut_m.float().sum()
                    else:
                        future_loss = torch.zeros((), device=device)
                else:
                    future_loss = torch.zeros((), device=device)

                # [v3 · 金钱规划] aux 头第 3 个输出：预测 12 步后的钱（dollars/25），
                # 让 trunk 显式建模「花钱→未来现金/利息变少」的动力学（复用 12 步窗口 mask）。
                if (
                    cfg.money_coef > 0.0
                    and aux_logit.dim() > 1
                    and aux_logit.shape[-1] >= 3
                ):
                    mon_pred = aux_logit[:, 2]
                    mon_t = flat_mon_t[idx].to(device, non_blocking=True)
                    mon_m = flat_fut_m[idx].to(device, non_blocking=True)
                    if bool(mon_m.any()):
                        mon_err = (mon_pred - mon_t) ** 2
                        money_loss = (mon_err * mon_m.float()).sum() / mon_m.float().sum()
                    else:
                        money_loss = torch.zeros((), device=device)
                else:
                    money_loss = torch.zeros((), device=device)

                # [v3 · 模仿学习] 攻略专家行为克隆：商店里出现名单上的小丑 → 把「买它」的动作
                # 当标签，用交叉熵把策略往那边推。系数随 `expert_bc_steps` 线性退火到 0。
                if bc_coef > 0.0 and bool(flat_has_expert[idx].any()):
                    ex_idx = idx[flat_has_expert[idx]]
                    ex_act = flat_expert[ex_idx].long().to(device, non_blocking=True)
                    ex_logits = logits[flat_has_expert[idx].to(device)]
                    bc_loss = F.cross_entropy(ex_logits.float(), ex_act)
                else:
                    bc_loss = torch.zeros((), device=device)

                # [v3.1 · 长视野辅助头] aux 头第 4 个输出：预测「本局最终底注/8」。
                # 12 步的未来头看不远（买一张小丑的收益往往 50~150 步后才兑现），
                # 这一项把「本局最终能走多远」直接当回归目标，给 trunk 一条长视野梯度。
                if (
                    cfg.ante_aux_coef > 0.0
                    and aux_logit.dim() > 1
                    and aux_logit.shape[-1] >= 4
                    and bool(flat_ante_m[idx].any())
                ):
                    ante_pred = aux_logit[:, 3]
                    ante_t = flat_ante_t[idx].to(device, non_blocking=True)
                    ante_m = flat_ante_m[idx].to(device, non_blocking=True)
                    ante_loss = (((ante_pred - ante_t) ** 2) * ante_m.float()).sum() / (
                        ante_m.float().sum().clamp(min=1.0)
                    )
                else:
                    ante_loss = torch.zeros((), device=device)

                # [v3.1 · 自模仿 SIL] 回放「自己赢过的那一局」的动作：对赢局里的每一步做
                # -logp(a) 加权（相当于二值优势的行为回归）；买「稀有中心」的步再额外加权
                # （sil_rarity_boost），把「赢了的那次稀有购买」放大 —— 这是不靠攻略的自学。
                if cfg.sil_coef > 0.0 and bool(flat_ep_won[idx].any()):
                    won_mask = flat_ep_won[idx].to(device)
                    w_sil = won_mask.float()
                    if cfg.sil_rarity_boost > 0.0 and pc is not None:
                        tc_sub = flat_tc[idx]  # (m, MAX_TOKENS) int16 CPU
                        a_sub = flat_act[idx]
                        rar = torch.ones_like(w_sil)
                        for start, width, tok_start in (
                            (SHOP_BUY_ACT_START, 6, SHOP_CARD_TOKEN_START),
                            (BUY_AND_USE_ACT_START, 6, SHOP_CARD_TOKEN_START),
                            (VOUCHER_BUY_ACT_START, 4, VOUCHER_TOKEN_START),
                        ):
                            m_buy = (a_sub >= start) & (a_sub < start + width)
                            if not bool(m_buy.any()):
                                continue
                            for j in torch.nonzero(m_buy, as_tuple=False).flatten().tolist():
                                slot = int(a_sub[j].item()) - start
                                tok = int(tc_sub[j, tok_start + slot].item())
                                if tok > 0:
                                    cnt = pc.get(tok, 0)
                                    rar[j] = 1.0 + cfg.sil_rarity_boost / (1.0 + cnt)
                        w_sil = w_sil * rar
                    denom = w_sil.sum().clamp(min=1e-6)
                    sil_loss = ((w_sil * (-new_lp)) * 1.0).sum() / denom
                else:
                    sil_loss = torch.zeros((), device=device)

                # [v3.1 · 第 9 次修订] **反事实 BC**：强制探索采到的动作 + critic 说它更好
                # （adv > 0）⇒ 直接对那一步做行为回归。
                # 为什么不用纯 PPO 的梯度：强制样本只占 batch 的 ~0.3%（约 200/65536），
                # 在 4096 的 minibatch 里只有 ~12 个样本 —— Adam 归一化后它们只贡献 0.3%
                # 的更新方向。实测（S5 185M ckpt）：critic 认为重掷 ΔV = +0.04~+0.07
                # （钱多钱少都一样），但策略给 RerollBoss 的概率始终 0.00~0.8%
                # （S3 0.8% / 84M 1.5% / 99M 1.63% / 185M 0.80%）⇒ 梯度被稀释掉了。
                if cfg.cf_bc_coef > 0.0:
                    fm = flat_forced[idx].to(device, non_blocking=True)
                    w_cf = torch.where(fm, adv.clamp(min=0.0), torch.zeros_like(adv))
                    if float(w_cf.sum().item()) > 0.0:
                        cf_bc_loss = (w_cf * (-new_lp)).sum() / w_cf.sum().clamp(min=1e-6)
                    else:
                        cf_bc_loss = torch.zeros((), device=device)
                else:
                    cf_bc_loss = torch.zeros((), device=device)

                # `rl_scale` = 0 时（先蒸馏再 RL 的「纯蒸馏」阶段）关掉策略梯度与熵项，
                # 只留监督型损失（critic / aux / future / 蒸馏）—— policy 由老师带，
                # value 与 trunk 仍在学（那几项本身不改策略方向，只是回归标签）。
                loss = (
                    rl_scale * pg_loss
                    + cfg.vf_coef * v_loss
                    + cfg.aux_coef * aux_loss
                    + cfg.future_coef * future_loss
                    + cfg.money_coef * money_loss
                    + bc_coef * bc_loss
                    + cfg.ante_aux_coef * ante_loss
                    + cfg.sil_coef * sil_loss
                    + cfg.cf_bc_coef * cf_bc_loss
                    + teacher_kl * teacher_loss
                    - rl_scale * ent_bonus
                ) * weight
                loss.backward()

                mb_pg_sum += float(pg_loss.item()) * chunk_len
                mb_vf_sum += float(v_loss.item()) * chunk_len
                mb_aux_sum += float(aux_loss.item()) * chunk_len
                mb_fut_sum += float(future_loss.item()) * chunk_len
                mb_money_sum += float(money_loss.item()) * chunk_len
                mb_bc_sum += float(bc_loss.item()) * chunk_len
                mb_ante_sum += float(ante_loss.item()) * chunk_len
                mb_sil_sum += float(sil_loss.item()) * chunk_len
                mb_cf_sum += float(cf_bc_loss.item()) * chunk_len
                mb_tkl_loss_sum += float(teacher_loss.item()) * chunk_len
                if bool(tac.any()):
                    mb_tac_ent_sum += float(entropy[tac].sum().item())
                    mb_tac_cnt += int(tac.sum().item())
                if bool(mac.any()):
                    mb_mac_ent_sum += float(entropy[mac].sum().item())
                    mb_mac_cnt += int(mac.sum().item())

            approx_kl = mb_kl_sum / mb_len
            # [v3] 早停阈值可调：异步 rollout 下的 1-update 滞后偶尔把 KL 顶过 1.5×target，
            # 实测约 6%（无 BC）/10%（有 BC）的更新被整轮丢弃 —— 那等于把异步赚的吞吐又吐回去。
            # PPO 的 clip 本身已经兜住了，所以 v3 把阈值放到 3×。
            # [v3.3 · 纯蒸馏期不早停] `rl_scale=0` 时策略是按老师改的、信任域没有意义
            # （学生会从随机初始化迅速靠近老师，KL 必然很大）；这时早停会把整轮更新丢掉，
            # 等于白采一批数据。
            if (
                cfg.target_kl > 0.0
                and rl_scale > 0.0
                and approx_kl > cfg.early_stop_kl_mult * cfg.target_kl
            ):
                opt_muon.zero_grad(set_to_none=True)
                opt_adam.zero_grad(set_to_none=True)
                early_stopped = True
                break

            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), cfg.max_grad_norm)
            opt_muon.step()
            opt_adam.step()
            ema.update(raw_model)

            pg_losses.append(mb_pg_sum / mb_len)
            v_losses.append(mb_vf_sum / mb_len)
            aux_losses.append(mb_aux_sum / mb_len)
            fut_losses.append(mb_fut_sum / mb_len)
            money_losses.append(mb_money_sum / mb_len)
            bc_losses.append(mb_bc_sum / mb_len)
            ante_losses.append(mb_ante_sum / mb_len)
            sil_losses.append(mb_sil_sum / mb_len)
            cf_losses.append(mb_cf_sum / mb_len)
            tkl_losses.append(mb_tkl_loss_sum / mb_len)
            tkl_raw_list.append(mb_tkl_raw_sum / mb_len)
            tkl_cnt += mb_tkl_cnt
            tkl_agree_sum += mb_agree_sum
            kls.append(approx_kl)
            clip_fracs.append(mb_clip_sum / mb_len)
            if mb_tac_cnt > 0:
                ent_tac_list.append(mb_tac_ent_sum / mb_tac_cnt)
            if mb_mac_cnt > 0:
                ent_mac_list.append(mb_mac_ent_sum / mb_mac_cnt)

        if early_stopped:
            break

    return {
        "pg_loss": float(np.mean(pg_losses)) if pg_losses else 0.0,
        "v_loss": float(np.mean(v_losses)) if v_losses else 0.0,
        "aux_loss": float(np.mean(aux_losses)) if aux_losses else 0.0,
        "future_loss": float(np.mean(fut_losses)) if fut_losses else 0.0,
        "money_loss": float(np.mean(money_losses)) if money_losses else 0.0,
        "bc_loss": float(np.mean(bc_losses)) if bc_losses else 0.0,
        "ante_loss": float(np.mean(ante_losses)) if ante_losses else 0.0,
        "sil_loss": float(np.mean(sil_losses)) if sil_losses else 0.0,
        "cf_bc_loss": float(np.mean(cf_losses)) if cf_losses else 0.0,
        # [v3.3 · 老师在线蒸馏] teacher_loss = KL(teacher‖student)（masked 动作分布）
        # teacher_agree = 老师与学生的 top-1 动作一致率（0~1，越大越像）
        "teacher_loss": float(np.mean(tkl_losses)) if tkl_losses else 0.0,
        # [v3.3 · 族加权] 未加权的 KL（与历史曲线可比；开启族加权时与 teacher_loss 不同）
        "teacher_kl_raw": float(np.mean(tkl_raw_list)) if tkl_raw_list else 0.0,
        "teacher_agree": float(tkl_agree_sum / max(1, tkl_cnt)) if tkl_cnt else 0.0,
        "rl_scale": float(rl_scale),
        # [v3.3 · DAgger] 这批样本里「老师代选」占的比例（0 = 没开状态覆盖）
        "teacher_env_frac": float(flat_tch.float().mean().item()),
        "ent_tac": float(np.mean(ent_tac_list)) if ent_tac_list else 0.0,
        "ent_mac": float(np.mean(ent_mac_list)) if ent_mac_list else 0.0,
        "approx_kl": float(np.mean(kls)) if kls else 0.0,
        "clip_frac": float(np.mean(clip_fracs)) if clip_fracs else 0.0,
        "early_stop": 1.0 if early_stopped else 0.0,
    }


def _value_range(cfg: Any) -> tuple[float, float]:
    """HL-Gauss 值域 [v_min, v_max]（`hl_gauss_probs` 会把目标 clamp 到这个区间）。

    [v3.1 修订] 别在这里因为 `--score-margin-coef` 而放宽上限：值域的 bin 边界是
    **模型 cfg 的一部分**，改它会让既有 checkpoint 的 `model_config` 对不上、直接续训失败
    （实测报 `{'value_max': (9.0, 13.0)}`）。所以改在 env 里把余量项摁住
    （`term = log2(margin)` clamp 到 ≤ 1）⇒ 整局最多 +24·coef，总回报仍在 9.x 量级。
    """
    if cfg.reward_mode == "milestone_ante":
        # [v3] 更细里程碑：4.0 胜 + 24 盲(0.10/Boss 0.25) + 8 底注(0.12) = 8.56
        v_min, v_max = -0.5, 9.0
    elif cfg.reward_mode == "milestone":
        v_min, v_max = -0.5, 8.2
    else:
        v_min, v_max = -0.2, 1.2
    return float(v_min), float(v_max)


def train(cfg: TrainConfig) -> dict[str, float]:
    """Run the full Two-Timescale SMDP PPO training loop."""
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = Path(cfg.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    # [断电可续补丁] 忘记带 --resume 时不要静默覆盖已有进度
    if not cfg.resume:
        _ckpts = [
            p.name
            for p in (run_dir / "latest.pt", run_dir / "latest.bak.pt", run_dir / "best.pt")
            if p.exists()
        ]
        if _ckpts:
            raise SystemExit(
                f"[guard] {run_dir} 里已有 {_ckpts}，但没有传 --resume。\n"
                f"        续训请用: --resume {run_dir / 'latest.pt'}\n"
                f"        要新开一局请换一个 --run-dir（或先手动清理该目录）。"
            )
        if (run_dir / "metrics.jsonl").exists():
            print(
                f"[guard] {run_dir}/metrics.jsonl 已存在但无检查点可续；"
                f"本次运行的指标会追加到同一文件。",
                flush=True,
            )
    (run_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2))

    v_min, v_max = _value_range(cfg)
    mcfg = ModelConfig(
        d_model=cfg.d_model,
        n_layers=cfg.n_layers,
        n_heads=cfg.n_heads,
        d_ff=cfg.d_ff,
        d_subset=cfg.d_subset,
        value_min=v_min,
        value_max=v_max,
        pool_max=bool(cfg.pool_max),  # [v3.3] 结构开关（model_config 的一部分 ⇒ 中途不能改）
        sub_attn=bool(cfg.sub_attn),
    )
    raw_model = BalatroEntityNet(mcfg).to(device)
    opt_muon, opt_adam = build_muon_adamw_optimizers(
        raw_model, lr_muon=cfg.lr_muon, lr_adam=cfg.lr_adam
    )
    ema = ModelEMA(raw_model, decay=cfg.ema_decay)

    global_step = 0
    update_idx = 0
    best_win_rate = -1.0
    best_eval_ante = -1.0
    evals_since_improve = 0
    lr_scale = 1.0

    if cfg.resume:
        # [断电可续补丁] 带降级：主检查点损坏时依次尝试 .bak / best.pt / best.bak.pt
        ckpt, resume_used = _load_ckpt_with_fallback(Path(cfg.resume), run_dir, device, mcfg)
        model_sd = {k.removeprefix("_orig_mod."): v for k, v in ckpt["model"].items()}
        ema_sd = {k.removeprefix("_orig_mod."): v for k, v in ckpt["ema"].items()}
        load_state_dict_compat(raw_model, model_sd)
        load_state_dict_compat(ema.module, ema_sd)
        # EMA-only / slim checkpoints intentionally omit optimizer state.  They
        # are valid initialization checkpoints for a new local continuation;
        # in that case both optimizers start fresh instead of borrowing stale
        # momentum from another run.
        if "opt_muon" in ckpt and "opt_adam" in ckpt:
            opt_muon.load_state_dict(ckpt["opt_muon"])
            opt_adam.load_state_dict(ckpt["opt_adam"])
        else:
            print("[resume] checkpoint has no optimizer state; starting fresh optimizers", flush=True)
        n_fixed = _fix_optimizer_state_shapes(opt_muon) + _fix_optimizer_state_shapes(opt_adam)
        if n_fixed:
            print(
                f"[resume] 优化器状态里有 {n_fixed} 个张量形状与当前模型不符（换了 head 宽度），已清零重来",
                flush=True,
            )
        global_step = int(ckpt.get("global_step", 0))
        update_idx = int(ckpt.get("update_idx", 0))
        # Reset best_win_rate when branching into a fresh run_dir with no best.pt yet.
        best_win_rate = (
            float(ckpt.get("best_win_rate", -1.0)) if (run_dir / "best.pt").exists() else -1.0
        )
        # [断电可续补丁] 恢复 plateau / eval 状态（否则续训后 LR 会跳回满值、平局被误判为 improved）
        best_eval_ante = float(ckpt.get("best_eval_ante", -1.0))
        evals_since_improve = int(ckpt.get("evals_since_improve", 0))
        lr_scale = float(ckpt.get("lr_scale", 1.0))
        # [断电可续补丁 · 修正] 跨阶段过渡（检查点来自别的 run_dir）时应按命令行给的 lr 重新开始
        # —— 与 PRNT 原始行为一致（它每次 resume 都无条件用 cfg 的 lr）。只有同一 run_dir 内
        # 续训时才保留 plateau 的 LR 缩放，否则会把上一阶段的 plateau 缩减带到下一阶段。
        if resume_used.parent.resolve() != run_dir.resolve():
            if lr_scale != 1.0:
                print(
                    f"[resume] 跨阶段续训（{resume_used.parent.name} → {run_dir.name}）："
                    f"lr_scale 从 {lr_scale:.2f} 重置为 1.00（按命令行 lr 开始）",
                    flush=True,
                )
            lr_scale = 1.0
        ema.num_updates = int(ckpt.get("ema_updates", update_idx))
        # Honor the configured learning rates (stage-2 cooldown), scaled by the plateau
        # reduction that was in force when the checkpoint was written.
        for pg in opt_muon.param_groups:
            pg["lr"] = cfg.lr_muon * lr_scale
        for pg in opt_adam.param_groups:
            pg["lr"] = cfg.lr_adam * lr_scale
        _restore_rng(ckpt)
        print(
            f"[resume] 从 {resume_used} 恢复: step={global_step:,} update={update_idx} "
            f"lr_scale={lr_scale:.3f} best_wr={best_win_rate:.3f}",
            flush=True,
        )

    # [v3.3 · 老师在线蒸馏 Kickstarting] 冻结 teacher（一般是上一版 v3.2 的最佳 EMA 权重）
    teacher_net: Any = None
    teacher_global = 0
    if cfg.teacher_ckpt and cfg.teacher_kl > 0.0:
        teacher_net, teacher_global = _load_teacher_net(cfg.teacher_ckpt, device)
        t_step = "?"
        try:
            t_step = f"{int(torch.load(cfg.teacher_ckpt, map_location='cpu', weights_only=False).get('global_step') or 0):,}"
        except Exception:  # noqa: BLE001 只是打个日志
            pass
        print(
            f"[teacher] {cfg.teacher_ckpt}（step={t_step}）→ KL 系数 {cfg.teacher_kl:g} "
            f"退火 {cfg.teacher_kl_steps:,} 步；纯蒸馏前置 {cfg.distill_only_steps:,} 步"
            f"（teacher 全局特征取前 {teacher_global} 维）",
            flush=True,
        )
    elif cfg.teacher_kl > 0.0:
        print("[teacher] ⚠️ 给了 --teacher-kl 但没给 --teacher-ckpt，蒸馏不生效", flush=True)

    # [v3.3 · 老师蒸馏 DAgger] 前 `teacher_envs` 个 env 由老师代选动作（状态覆盖；
    # 这些样本在 PPO 里不进策略梯度，只喂蒸馏）。0 = 全部由学生自己走。
    teacher_envs = 0
    if teacher_net is not None and cfg.teacher_env_frac > 0.0:
        teacher_envs = int(round(float(cfg.teacher_env_frac) * cfg.num_envs))
        teacher_envs = max(0, min(int(cfg.num_envs), teacher_envs))
        if teacher_envs:
            print(
                f"[teacher] DAgger 状态覆盖：前 {teacher_envs}/{cfg.num_envs} 个 env "
                f"（{100 * teacher_envs / cfg.num_envs:.0f}%）由老师代选动作"
                f"（这些样本不进策略梯度）",
                flush=True,
            )
    tch_mask = torch.arange(cfg.num_envs, device=device) < teacher_envs

    # [v3.3 · 蒸馏族加权] 每个动作的 KL 权重（None = 不加权，与老口径一致）
    teacher_weights = teacher_action_weights(
        float(cfg.teacher_free_weight), float(cfg.teacher_shop_weight), device
    )
    if teacher_weights is not None:
        print(
            f"[teacher] 族加权：免费挪牌/排序 ×{cfg.teacher_free_weight:g}、"
            f"商店经济 ×{cfg.teacher_shop_weight:g}（其余 ×1）",
            flush=True,
        )

    model: Any = torch.compile(raw_model) if cfg.compile else raw_model

    n_params = sum(p.numel() for p in raw_model.parameters())
    print(
        f"Training BalatroEntityNet ({n_params:,} params) on {device} | "
        f"envs={cfg.num_envs} threads={cfg.num_threads} T={cfg.rollout_steps} "
        f"B={cfg.num_envs * cfg.rollout_steps:,} previews={not cfg.zero_previews} "
        f"compile={cfg.compile} boss_practice={cfg.boss_practice_prob:.2f}"
        f" fail_driven={cfg.boss_practice_failure_driven}"
        f" retry_same_seed={cfg.retry_same_seed_prob:.2f}x{cfg.retry_same_seed_max}"
        f" ladder={tuple(cfg.retry_ladder)}"
    )

    env = FastBalatroVecEnv(
        num_envs=cfg.num_envs,
        back_keys=list(cfg.back_keys),
        stakes=list(cfg.stakes),
        seed=cfg.seed,
        num_threads=cfg.num_threads,
        max_steps=cfg.max_steps_per_ep,
        max_free_moves=cfg.max_free_moves,
        reward_mode=cfg.reward_mode,
        zero_previews=cfg.zero_previews,
        auto_reset=True,
        growth_shaping=cfg.growth_shaping,
        score_margin_coef=cfg.score_margin_coef,
    )
    buf = RolloutBuffer(cfg.rollout_steps, cfg.num_envs, pin_memory=(device.type == "cuda"))

    bp_buf: BossPracticeBuffer | None = None
    if cfg.boss_practice_prob > 0.0 or cfg.retry_same_seed_prob > 0.0:
        bp_buf = BossPracticeBuffer(
            capacity=cfg.boss_practice_capacity,
            min_ante=cfg.boss_practice_min_ante,
            max_replays=cfg.boss_practice_max_replays,
            seed=cfg.seed + 1337,
            failure_driven=cfg.boss_practice_failure_driven,
            temperature=cfg.plr_temperature,
            staleness=cfg.plr_staleness,
            band_low=cfg.bp_band_low,
            band_high=cfg.bp_band_high,
            shop_mix=cfg.bp_shop_mix,
        )
    bp_capture = cfg.boss_practice_prob > 0.0
    # [v3.1 · 稀有动作探索] 数据驱动的购买计数（替代手写名单的探索奖励）
    purchase_counts = PurchaseCounts()
    # [v3.1 · SIL / 长视野标签] 每个 env 当前这一局的起始 step（每个 update 开头清零）
    ep_start = np.zeros(cfg.num_envs, dtype=np.int32)
    # [v3.1] 专职 reroll 练习：标记哪个 env 下一步是「能重掷 Boss」的决策点
    reroll_state = np.zeros(cfg.num_envs, dtype=bool)
    # [v3.1 · 第 5 次修订] 专职 env 的集合 + 「一直练」开关
    _dedicated = np.arange(cfg.num_envs) < int(cfg.reroll_practice_envs)
    # [v3.1 · 第 6 次修订] 专职 env 的「一直泡在练习里」开关：构造过一次就置 True，
    # 之后只要它回到选盲注（phase 0）就立刻再造一份练习局面（不必等整局打完）。
    reroll_armed = np.zeros(cfg.num_envs, dtype=bool)
    # [v3.1 · 第 7 次修订] 上一批 obs 的相位（用来区分「刚进入选盲注」和「一直待在选盲注」）。
    # ⚠️ 为什么要这个：重掷 Boss 之后**仍然停在选盲注**（phase 0），如果这时又立刻再造一份
    #    练习局面（第 6 版的做法），那么这条转移就变成
    #        S(杀手 Boss, DC, $10) --RerollBoss, r=0--> S'(另一个杀手 Boss, DC, $10)
    #    V(S') ≈ V(S) ⇒ **advantage ≈ 0** ⇒ 采了一堆样本却什么也没教给它。
    #    实测（84M ckpt）：critic 其实分得清 Boss 难度（V(普通)−V(杀手) = **+0.074**），
    #    但策略给 RerollBoss 的概率还是 1.3%（= S3 时的 1.23%，没动）—— 原因就是这里。
    #    现在改成「只在**刚进入**选盲注时造」：强制重掷之后 env 要真的从新 Boss 打一轮，
    #    S' 的价值由真实对局支撑 ⇒ advantage = V(S') − V(S) ≈ +0.07 ⇒ 策略才学得动。
    reroll_prev_phase = np.full(cfg.num_envs, -1, dtype=np.int8)
    # [v3 · 模仿学习] 专家名单 → {tok_center 值: key}
    expert_ids: dict[int, str] = (
        expert_center_ids(tuple(cfg.expert_keys)) if cfg.expert_keys else {}
    )
    combo_partner: dict[int, set[int]] = (
        combo_partner_map(cfg.combo_file) if cfg.combo_file else {}
    )
    if expert_ids:
        print(f"[expert-bc] 名单 {len(expert_ids)} 张小丑，系数 {cfg.expert_bc_coef} "
              f"退火 {cfg.expert_bc_steps:,} 步: {sorted(expert_ids.values())}", flush=True)
    if combo_partner:
        print(f"[combo-bc] 已验证组合 {sum(len(v) for v in combo_partner.values()) // 2} 对 "
              f"（{cfg.combo_file}）→ 凑组合标签已接入", flush=True)
    bp_rng = np.random.default_rng(cfg.seed + 4242)
    env_practice_sid = np.zeros(cfg.num_envs, dtype=np.int64)

    # [v2 · Phase 4a] 「失败就固定种子再多试几次」：每局开局留一份 run-start 快照，
    # 本局输掉时以一定概率回滚到同一局开局（同种子、同盲注顺序）再打一遍。
    retry_enabled = cfg.retry_same_seed_prob > 0.0 and cfg.retry_same_seed_max > 0
    # [v3] 三级回退阶梯：0=盲注开始 1=当前底注开始(3 盲注前) 2=整局开始
    ladder_cfg = tuple(int(x) for x in (cfg.retry_ladder or (0, 0, 0)))
    if len(ladder_cfg) != 3:
        raise ValueError(f"retry_ladder 需要 3 个数 (blind, ante, run)，收到 {cfg.retry_ladder}")
    ladder_budget = np.tile(np.array(ladder_cfg, dtype=np.int32)[:, None], (1, cfg.num_envs))
    ladder_enabled = bool(any(ladder_cfg)) or retry_enabled
    run_snap: list[str | None] = [None] * cfg.num_envs
    ante_snap: list[str | None] = [None] * cfg.num_envs
    blind_snap: list[str | None] = [None] * cfg.num_envs
    # [v3 · 修 bug] `ante_snap` 是在「底注刚涨」那一刻抓的 —— 那时代码在 `round_eval`
    # （结算），而 `construct_reroll_snapshot` 要求 `phase == "blind_select"`，所以
    # reroll-practice 分支在 S2–S5 一次都没触发过（实测 174/174 被 phase 挡掉）。
    # 这里单独留一份「进入选盲注（phase 0）时的快照」，每个底注只抓一次。
    bs_snap: list[str | None] = [None] * cfg.num_envs
    bs_snap_ante = np.zeros(cfg.num_envs, dtype=np.int32)
    last_ante = np.zeros(cfg.num_envs, dtype=np.int32)
    retry_left = np.zeros(cfg.num_envs, dtype=np.int32)
    env_is_retry = np.zeros(cfg.num_envs, dtype=bool)
    run_start_retries = cfg.retry_same_seed_max

    batch = env.reset()
    if ladder_enabled:
        for i in range(cfg.num_envs):
            run_snap[i] = env.snapshot_env(i)
            ante_snap[i] = run_snap[i]  # 开局那一刻就是「ante 1 的开始」
            retry_left[i] = run_start_retries
            last_ante[i] = int(round(float(batch.global_feats[i, 8]) * 8.0)) or 1
    prev_phase = np.argmax(batch.global_feats[:, :7], axis=1).astype(np.int8)
    metrics_path = run_dir / "metrics.jsonl"
    steps_per_update = cfg.num_envs * cfg.rollout_steps
    # [断电可续补丁] 保存间隔体检：save_every 单位是「优化器更新次数」
    _total_updates = max(1, cfg.total_steps // max(1, steps_per_update))
    if cfg.save_every <= 0:
        print(
            "[warn] --save-every <= 0：训练期间不会写检查点，断电将丢失全部进度！",
            flush=True,
        )
    elif cfg.save_every > _total_updates:
        print(
            f"[warn] --save-every={cfg.save_every} 大于计划更新数 {_total_updates}："
            f"周期保存一次都不会触发，只有训练结束时才写 latest.pt（断电=全丢）。"
            f"建议 <= {max(1, _total_updates // 20)}",
            flush=True,
        )
    else:
        print(
            f"[ckpt] 每 {cfg.save_every} 次更新保存一次（每次 {steps_per_update:,} 步，"
            f"最多丢失 ~{cfg.save_every * steps_per_update:,} 步），计划共 {_total_updates} 次更新",
            flush=True,
        )
    last_metrics: dict[str, float] = {}

    stop_requested = False

    def _handle_stop(signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        if not stop_requested:
            stop_requested = True
            print(
                f"\n[signal] Received signal {signum}; finishing current update "
                f"and saving latest.pt cleanly...",
                flush=True,
            )

    prev_sigterm = signal.getsignal(signal.SIGTERM)
    prev_sigint = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGTERM, _handle_stop)
    signal.signal(signal.SIGINT, _handle_stop)

    def _collect(buf_in: Any, model_in: Any) -> dict:
        """[v3] 一次 rollout 采集（可放进后台线程跑，与 PPO 更新重叠）。"""
        nonlocal batch, prev_phase
        ep_wins: list[float] = []
        ep_antes: list[float] = []
        ep_rounds: list[float] = []
        practice_wins: list[float] = []
        retry_wins: list[float] = []
        fail_antes: list[float] = []
        ladder_hits = [0, 0, 0]
        reroll_practice_hits = 0
        reroll_force_hits = 0
        boss_swap_hits = 0
        _panics0 = int(getattr(env, "panic_count", 0))  # [v3.1] Rust panic 兜底计数
        ep_start[:] = 0  # [v3.1] 本 update 内每局的起始 step（给 SIL / 长视野标签用）
        reroll_state[:] = False  # [v3.1] 「下一步是能重掷 Boss 的决策点」的标记

        model_in.eval()
        with torch.inference_mode():
            for t in range(cfg.rollout_steps):
                # Copy current obs into rollout buffer.
                buf_in.global_feats[t].copy_(torch.from_numpy(batch.global_feats))
                buf_in.tok_valid[t].copy_(torch.from_numpy(batch.tok_valid))
                buf_in.tok_kind[t].copy_(torch.from_numpy(batch.tok_kind))
                buf_in.tok_center[t].copy_(torch.from_numpy(batch.tok_center))
                buf_in.tok_slot[t].copy_(torch.from_numpy(batch.tok_slot))
                buf_in.tok_feats[t].copy_(torch.from_numpy(batch.tok_feats))
                buf_in.play_previews[t].copy_(torch.from_numpy(batch.play_previews))
                buf_in.action_mask[t].copy_(torch.from_numpy(batch.action_mask))
                buf_in.is_macro[t].copy_(torch.from_numpy(batch.is_macro))
                buf_in.priv_feats[t].copy_(torch.from_numpy(batch.priv_feats))

                g = buf_in.global_feats[t].to(device, non_blocking=True)
                tv = buf_in.tok_valid[t].to(device, non_blocking=True)
                tk = buf_in.tok_kind[t].to(device, non_blocking=True)
                tc = buf_in.tok_center[t].to(device, non_blocking=True)
                ts = buf_in.tok_slot[t].to(device, non_blocking=True)
                tf = buf_in.tok_feats[t].to(device, non_blocking=True)
                pr = buf_in.play_previews[t].to(device, non_blocking=True)
                mk = buf_in.action_mask[t].to(device, non_blocking=True)
                pf = buf_in.priv_feats[t].to(device, non_blocking=True)

                logits, v_tac, v_mac, _, _, _, _ = model_in(g, tv, tk, tc, ts, tf, pr, mk, pf)
                log_p = F.log_softmax(logits, dim=-1)
                probs = log_p.exp()
                act = torch.multinomial(probs, num_samples=1).squeeze(-1)
                # [v3.3 · 老师蒸馏 DAgger] 前 `teacher_envs` 个 env 由**老师**代选动作：
                # 学生自己走不到「金注 ante 5–8」那些状态 ⇒ 老师的本事在那部分状态上根本没机会被抄
                # （Ross/Gordon/Bagnell 2011 DAgger 的标准解法：把专家自己的状态聚合进来）。
                # 这些样本在 PPO 里被标记为 off-policy（见 buf.teacher_env）⇒ 不进策略梯度。
                buf_in.teacher_env[t].zero_()
                if teacher_envs > 0:
                    with torch.no_grad():
                        t_logits, *_ = teacher_net(
                            g[:, :teacher_global], tv, tk, tc, ts, tf, pr, mk, pf
                        )
                        t_act = t_logits.argmax(dim=-1)
                    act = torch.where(tch_mask, t_act, act)
                    buf_in.teacher_env[t].copy_(tch_mask.cpu())
                # [v3.1·第 4 次修订] 在「专职 reroll 练习」的决策点上强制探索 RerollBoss：
                # 策略给它只有 ~1% 的概率 ⇒ 不注入就永远采不到样本（死锁）。
                # 注意 act_lp 是在下面按**最终采到的动作**算的 ⇒ PPO 看到的是 on-policy 比值。
                # ⚠️ rollout buffer 跨 update 复用 ⇒ 每步先清零，别留上一步/上一轮的脏 True
                buf_in.forced[t].zero_()
                if cfg.reroll_practice_force_prob > 0.0 and bool(reroll_state.any()):
                    _rb_legal = torch.from_numpy(
                        batch.action_mask[:, ACT_REROLL_BOSS] & reroll_state
                    ).to(act.device)
                    if bool(_rb_legal.any()):
                        _force = torch.rand(act.shape, device=act.device) < cfg.reroll_practice_force_prob
                        _sel = _rb_legal & _force
                        act = torch.where(_sel, torch.full_like(act, ACT_REROLL_BOSS), act)
                        reroll_force_hits += int(_sel.sum().item())
                        buf_in.forced[t].copy_(_sel.cpu())  # [v3.1] 反事实 BC 的掩码
                act_lp = log_p.gather(-1, act.unsqueeze(-1)).squeeze(-1)
                reroll_state[:] = False  # 标记只管这一个决策点

                buf_in.actions[t].copy_(act.cpu())
                # [v3 · 模仿学习] 专家（攻略）标签：商店里出现名单上的小丑且买得起 → 该买它的那个动作
                if (expert_ids or combo_partner) and global_step < cfg.expert_bc_steps:
                    buf_in.expert_act[t].copy_(
                        torch.from_numpy(expert_shop_labels(batch, expert_ids, combo_partner))
                    )
                buf_in.log_probs[t].copy_(act_lp.cpu())
                buf_in.v_tac[t].copy_(v_tac.cpu())
                buf_in.v_mac[t].copy_(v_mac.cpu())

                _acts_t = buf_in.actions[t].numpy()
                _vbonus = voucher_explore_bonus(batch, _acts_t, cfg, global_step)
                # [v3.1 · 稀有动作探索] 数据驱动的新颖度奖励（买冷门中心才有）
                _nbonus = purchase_counts.bonus(batch, _acts_t, cfg, global_step)
                batch = env.step(_acts_t)
                done = batch.terminated | batch.truncated
                _rew = batch.rewards
                if _vbonus is not None:
                    _rew = _rew + _vbonus
                if _nbonus is not None:
                    _rew = _rew + _nbonus
                buf_in.rewards[t].copy_(torch.from_numpy(_rew))
                buf_in.dones[t].copy_(torch.from_numpy(done))
                # [v2] 记录「本步结束的那一局是否赢」→ 供 outcome 辅助头当标签
                buf_in.ep_outcome[t].copy_(
                    torch.from_numpy(
                        np.where(done, batch.ep_won.astype(np.float32), 0.0).astype(np.float32)
                    )
                )
                # [v2.1] 本步是否「通过了当前盲注」（milestone 奖励里通过盲注 = +0.10 / Boss +0.25，
                # 自由移动只有 -0.001，胜利另有 +4.0）→ 给「当前战斗结果」辅助头当标签
                buf_in.blind_clear[t].copy_(
                    torch.from_numpy((batch.rewards > 0.05).astype(np.bool_))
                )
                buf_in.terminated[t].copy_(torch.from_numpy(batch.terminated.astype(np.bool_)))

                if bool(done.any()):
                    done_indices = np.flatnonzero(done)
                    for idx_i in done_indices:
                        i = int(idx_i)
                        won_i = bool(batch.ep_won[i])
                        sid_i = int(env_practice_sid[i])
                        # [v3.1 · SIL + 长视野辅助头] 这一局的整段 step 都打上标签：
                        #   ep_won_step = 这局最终赢了（赢的动作被加权回放）
                        #   ante_target = 本局最终底注/8（给「预测最终底注」的 aux 头当标签）
                        _s0 = int(ep_start[i])
                        _s1 = t + 1
                        if _s1 > _s0:
                            # ⚠️ 只有「过完 ante 8 的 Boss」才算真赢：快照恢复出来的练习局偶尔
                            # 会带上 won=True（实测 smoke 里 1/17，ante 才 4），不去掉的话 SIL 会
                            # 把这种局的随机动作当成功经验回放。
                            _real_win = won_i and float(batch.ep_ante[i]) >= 7.5
                            buf_in.ep_won_step[_s0:_s1, i] = _real_win
                            buf_in.ante_target[_s0:_s1, i] = float(batch.ep_ante[i]) / 8.0
                            buf_in.ante_mask[_s0:_s1, i] = True
                        ep_start[i] = _s1
                        finished_was_practice = sid_i > 0
                        if sid_i > 0:
                            practice_wins.append(float(won_i))
                            if bp_buf is not None:
                                bp_buf.record_outcome(sid_i, won_i)
                            env_practice_sid[i] = 0
                        else:
                            ep_wins.append(float(won_i))
                            ep_antes.append(float(batch.ep_ante[i]))
                            ep_rounds.append(float(batch.ep_rounds[i]))
                            if env_is_retry[i]:
                                retry_wins.append(float(won_i))
                                env_is_retry[i] = False
                            # [v2 · Phase 4a] 失败剖面：整局输在哪个底注
                            if not won_i:
                                fail_antes.append(float(batch.ep_ante[i]))
                                if bp_buf is not None:
                                    bp_buf.note_failure(int(round(float(batch.ep_ante[i]))))

                        # Optionally start next episode from a saved late-ante state.
                        restored = False
                        if (
                            bp_capture
                            and bp_buf is not None
                            and len(bp_buf) >= cfg.boss_practice_warmup
                            and float(bp_rng.random()) < cfg.boss_practice_prob
                        ):
                            entry = bp_buf.sample(update_idx)
                            if entry is not None:
                                rseed = int(bp_rng.integers(1, 2**62))
                                env.restore_and_encode(i, entry.snapshot_json, rseed)
                                env_practice_sid[i] = entry.state_id
                                restored = True
                                run_snap[i] = None
                                ante_snap[i] = None
                                blind_snap[i] = None
                                ladder_budget[:, i] = 0
                                retry_left[i] = 0

                        # [v3.1 · 同状态换 Boss 反事实] 用一份**选盲注**快照（`bs_snap`，phase 0）
                        # 换个 Boss 重开一局 —— 同一个局面 × 不同 Boss，把「我对哪些 Boss 没本事」
                        # 变成可采样的 regret 信号（UED/PAIRED 的思路）。
                        # ⚠️ 不能用 `bp_buf` 里的快照：那些是「盲注已选（SelectingHand）/ 商店」状态，
                        # Boss 已经定了，`swap_boss_snapshot` 会返回 None —— 这跟 v3 的
                        # reroll-practice 是同一个坑（实测 boss_swap 恒 0 才发现）。
                        if (
                            not restored
                            and not finished_was_practice
                            and cfg.boss_swap_prob > 0.0
                            and float(bp_rng.random()) < cfg.boss_swap_prob
                        ):
                            _src = bs_snap[i]
                            if _src is not None:
                                _bk = ALL_BOSS_KEYS[int(bp_rng.integers(0, len(ALL_BOSS_KEYS)))]
                                _swapped = swap_boss_snapshot(_src, _bk)
                                if _swapped is not None:
                                    boss_swap_hits += 1
                                    if bp_buf is not None:
                                        # 换出来的变体作为独立条目进练习池，按自己的胜负率被 PLR 打分
                                        _sid_new = bp_buf.add(
                                            _swapped, ante=int(last_ante[i]), is_boss=True,
                                            is_shop=False, p_init=0.5,
                                        )
                                    else:
                                        _sid_new = 0
                                    env.restore_and_encode(i, _swapped, None)
                                    env_practice_sid[i] = _sid_new
                                    restored = True
                                    env_is_retry[i] = True
                                    ladder_budget[:, i] = 0
                                    bs_snap[i] = None

                        # [v3] 重掷 Boss 可达性：以一定概率把恢复改成「高致死 Boss + Director's
                        # Cut + ≥$10」的选盲注状态（否则 reroll_boss 永远不合法，学不到）
                        # [v3.1] 前 `reroll_practice_envs` 个 env 是**专职**：每局结束都强制构造。
                        _p_reroll = (
                            1.0 if i < cfg.reroll_practice_envs else cfg.reroll_practice_prob
                        )
                        if (
                            not restored
                            and not finished_was_practice
                            and _p_reroll > 0.0
                            and (_p_reroll >= 1.0 or float(bp_rng.random()) < _p_reroll)
                        ):
                            snap_src = bs_snap[i]
                            if snap_src is None:
                                snap_src = ante_snap[i] if ante_snap[i] is not None else run_snap[i]
                            # ⚠️ 用 `batch.ep_ante[i]`（本局结束时的底注），不要用 `last_ante`：
                            #   后者只在 `ladder_enabled` 时被维护（没有 retry-ladder 的配置里
                            #   恒为 0 ⇒ 条件永远不成立，练习一次都不触发 —— 测试抓到的坑）。
                            _ante_end = int(round(float(batch.ep_ante[i])))
                            if snap_src is not None and _ante_end >= cfg.reroll_practice_min_ante:
                                boss_key = REROLL_KILLER_BOSSES[
                                    int(bp_rng.integers(0, len(REROLL_KILLER_BOSSES)))
                                ]
                                new_snap = construct_reroll_snapshot(
                                    snap_src, boss_key, money=10.0
                                )
                                if new_snap is not None:
                                    env.restore_and_encode(i, new_snap, None)
                                    restored = True
                                    env_is_retry[i] = True
                                    reroll_practice_hits += 1
                                    reroll_state[i] = True  # 下一步就是「能重掷」的决策点
                                    if i < cfg.reroll_practice_envs:
                                        reroll_armed[i] = True  # 专职 env：进入「一直练」模式
                                    ladder_budget[:, i] = 0
                                    bs_snap[i] = None  # 用掉就作废，等下一次进入选盲注再抓

                        if ladder_enabled and not restored:
                            # [v3] 三级回退阶梯：盲注开始 → 底注开始(3 盲注前) → 整局开始
                            # （不接受新的随机种子，直到三档预算都用完）
                            ladder_stage = -1
                            use_ladder = bool(any(ladder_cfg))
                            if not finished_was_practice:
                                if use_ladder:
                                    for _stage, _snap in (
                                        (0, blind_snap[i]),
                                        (1, ante_snap[i]),
                                        (2, run_snap[i]),
                                    ):
                                        if ladder_budget[_stage, i] > 0 and _snap is not None:
                                            ladder_stage = _stage
                                            break
                                elif (
                                    run_snap[i] is not None
                                    and retry_left[i] > 0
                                    and float(bp_rng.random()) < cfg.retry_same_seed_prob
                                ):
                                    # 旧模式（ladder=(0,0,0)）：只有「整局同种子重打」，带概率闸
                                    ladder_stage = 2
                            if ladder_stage >= 0:
                                snap = (blind_snap, ante_snap, run_snap)[ladder_stage][i]
                                env.restore_and_encode(
                                    i,
                                    snap,
                                    (
                                        int(bp_rng.integers(1, 2**62))
                                        if cfg.retry_same_seed_resample
                                        else None
                                    ),
                                )
                                if use_ladder:
                                    ladder_budget[ladder_stage, i] -= 1
                                else:
                                    retry_left[i] -= 1
                                ladder_hits[ladder_stage] += 1
                                env_is_retry[i] = True
                            else:
                                # 接受新的一局（自动 reset 后的开局）：记住开局快照、重置预算
                                run_snap[i] = env.snapshot_env(i)
                                ante_snap[i] = run_snap[i]
                                blind_snap[i] = None
                                last_ante[i] = max(1, int(round(float(batch.global_feats[i, 8]) * 8.0)))
                                ladder_budget[:, i] = np.array(ladder_cfg, dtype=np.int32)
                                retry_left[i] = run_start_retries

                # [v3] 回退阶梯的快照采集（每个 env 只留最新一份：盲注开始 / 底注开始）
                if ladder_enabled:
                    cur_phase = np.argmax(batch.global_feats[:, :7], axis=1).astype(np.int8)
                    antes_cur = np.rint(batch.global_feats[:, 8] * 8.0).astype(np.int32)
                    g_new = batch.global_feats
                    new_ante = (~done) & (antes_cur > last_ante)
                    if bool(new_ante.any()):
                        for idx_i in np.flatnonzero(new_ante):
                            i = int(idx_i)
                            ante_snap[i] = env.snapshot_env(i)
                            last_ante[i] = int(antes_cur[i])
                            blind_snap[i] = None
                    if ladder_cfg[0] > 0:
                        blind_open = (
                            (~done)
                            & (cur_phase == 1)
                            & (prev_phase != 1)
                            & (g_new[:, 20] <= 0.0)
                            & (g_new[:, 21] <= 0.0)
                            & (antes_cur >= cfg.ladder_blind_min_ante)
                        )
                        if bool(blind_open.any()):
                            for idx_i in np.flatnonzero(blind_open):
                                i = int(idx_i)
                                if float(bp_rng.random()) > cfg.ladder_blind_snap_prob:
                                    continue
                                blind_snap[i] = env.snapshot_env(i)
                # [v3 · 修 bug] reroll-practice 要用的「选盲注（phase 0）」快照：
                #   每个底注只在第一次进入盲注选择时抓一次（否则 `ante_snap` 是 round_eval）。
                #   ⚠️ 必须放在 `if ladder_enabled:` 外面：否则在没有 retry-ladder 的配置
                #   （比如测试里 ladder=(0,0,0) 但 reroll_practice_envs 开着）里 bs_snap
                #   永远是 None ⇒ 练习局一次都造不出来（这正是本次测试抓到的坑）。
                # [v3.2] 也要给「同状态换 Boss 反事实」抓快照：`--boss-swap-prob > 0` 时
                # 它同样要 bs_snap。原先这里只认 reroll_practice_* ⇒ 在没开 reroll 练习的
                # 配方（v3.2）里 boss_swap 会静默失效。
                if (
                    cfg.reroll_practice_prob > 0.0
                    or cfg.reroll_practice_envs > 0
                    or cfg.boss_swap_prob > 0.0
                ):
                    cur_phase = np.argmax(batch.global_feats[:, :7], axis=1).astype(np.int8)
                    antes_cur = np.rint(batch.global_feats[:, 8] * 8.0).astype(np.int32)
                    bs_open = (
                        (~done)
                        & (cur_phase == 0)
                        & (antes_cur >= cfg.reroll_practice_min_ante)
                        & (
                            (bs_snap_ante != antes_cur)
                            | np.array([s is None for s in bs_snap], dtype=bool)
                        )
                    )
                    if bool(bs_open.any()):
                        for idx_i in np.flatnonzero(bs_open):
                            i = int(idx_i)
                            bs_snap[i] = env.snapshot_env(i)
                            bs_snap_ante[i] = int(antes_cur[i])

                # [v3.1 · 第 5/6 次修订] 专职 env 的**循环**练习：已经 `reroll_armed` 的 env
                # 只要回到选盲注（phase 0）就立刻再造一份「新致死 Boss + DC + $10」局面
                # ⇒ 这批 env 一直泡在 reroll 练习里（约每 2 步一个决策点），不再依赖
                # 「整局打完」这个稀有事件，也不和 ladder/boss 课程抢时机。
                # ⚠️ 只认 `reroll_decision`（第 5 版）不够：策略有 50% 概率不选 RerollBoss
                #    而是挑个盲注开打 ⇒ 那一轮 env 就「离开」练习、要等整局打完才回来
                #    （生产实测占比卡在 0.15% 上不去）。所以改成 armed 版：
                #    挑盲注开打 → 打完那一轮 → 回到选盲注 → 立刻又给一份练习局面。
                #    `bs_snap[i]` 在构造时被清空、只在决策点那一步重新抓 ⇒ 天然保证
                #    「每次构造之后先采一个决策点」，不会空转。
                if cfg.reroll_practice_envs > 0:
                    cur_phase = np.argmax(batch.global_feats[:, :7], axis=1).astype(np.int8)
                    antes_loop = np.rint(batch.global_feats[:, 8] * 8.0).astype(np.int32)
                    # [v3.1 · 第 7 次修订] 只在「**刚进入**选盲注」时再造（见上面
                    # `reroll_prev_phase` 的注释：重掷后仍停在选盲注，若立刻再造，
                    # advantage 会退化成 ≈0，样本白采）。
                    _loop = (
                        reroll_armed
                        & (~done)
                        & _dedicated
                        & (cur_phase == 0)
                        & (reroll_prev_phase != 0)
                        & (antes_loop >= cfg.reroll_practice_min_ante)
                    )
                    if bool(_loop.any()):
                        for idx_i in np.flatnonzero(_loop):
                            i = int(idx_i)
                            # 直接现抓当前快照（不要用缓存的 `bs_snap`）：缓存的可能是
                            # 前一次选盲注的旧局面 ⇒ 会把刚打完的一轮/买到的道具抹掉。
                            boss_key = REROLL_KILLER_BOSSES[
                                int(bp_rng.integers(0, len(REROLL_KILLER_BOSSES)))
                            ]
                            new_snap = construct_reroll_snapshot(
                                env.snapshot_env(i), boss_key, money=10.0
                            )
                            if new_snap is None:
                                continue
                            env.restore_and_encode(i, new_snap, None)
                            env_is_retry[i] = True
                            reroll_practice_hits += 1
                            reroll_state[i] = True  # 下一步又是「能重掷」的决策点
                            bs_snap[i] = None
                            ladder_budget[:, i] = 0
                    reroll_prev_phase[:] = cur_phase

                # Capture late-ante blind-start & shop-start snapshots from full runs.
                if bp_capture and bp_buf is not None:
                    # [v2 · Phase 4a] 失败驱动时，采集下限跟着「死得最多的底注」往下走
                    cap_floor = cfg.boss_practice_min_ante
                    if bp_buf.failure_driven:
                        fl = bp_buf.failure_floor()
                        if fl is not None:
                            cap_floor = min(cap_floor, fl)
                    cur_phase = np.argmax(batch.global_feats[:, :7], axis=1).astype(np.int8)
                    antes_cur = np.rint(batch.global_feats[:, 8] * 8.0).astype(np.int32)
                    entered_late = (
                        (~done)
                        & (env_practice_sid == 0)
                        & (antes_cur >= cap_floor)
                        & (cur_phase != prev_phase)
                        & ((cur_phase == 1) | (cur_phase == 3))
                    )
                    if bool(entered_late.any()):
                        for idx_i in np.flatnonzero(entered_late):
                            i = int(idx_i)
                            ph = int(cur_phase[i])
                            g_i = batch.global_feats[i]
                            # For tactical blind entry, only capture at opening turn.
                            if ph == 1 and (g_i[20] > 0.0 or g_i[21] > 0.0):
                                continue
                            is_boss = bool(g_i[13] > 0.5)
                            cap_p = (
                                min(1.0, 2.0 * cfg.boss_practice_capture_prob)
                                if (ph == 1 and is_boss)
                                else cfg.boss_practice_capture_prob
                            )
                            if float(bp_rng.random()) >= cap_p:
                                continue
                            v_est = float(
                                buf_in.v_mac[t, i].item() if ph == 3 else buf_in.v_tac[t, i].item()
                            )
                            bp_buf.add(
                                env.snapshot_env(i),
                                ante=int(antes_cur[i]),
                                is_boss=is_boss,
                                is_shop=(ph == 3),
                                p_init=value_to_win_prob(v_est, reward_mode=cfg.reward_mode),
                            )
                    prev_phase = cur_phase
                elif ladder_enabled:
                    # 没开练习池时，阶梯采集自己维护阶段跳变
                    prev_phase = cur_phase

            # Bootstrap value at step T.
            _, next_v_tac, next_v_mac, _, _, _, _ = model_in(
                torch.from_numpy(batch.global_feats).to(device),
                torch.from_numpy(batch.tok_valid).to(device),
                torch.from_numpy(batch.tok_kind).to(device),
                torch.from_numpy(batch.tok_center).to(device),
                torch.from_numpy(batch.tok_slot).to(device),
                torch.from_numpy(batch.tok_feats).to(device),
                torch.from_numpy(batch.play_previews).to(device),
                torch.from_numpy(batch.action_mask).to(device),
                torch.from_numpy(batch.priv_feats).to(device),
            )
            next_v_tac_cpu = next_v_tac.cpu()
            next_v_mac_cpu = next_v_mac.cpu()
            next_is_macro_cpu = torch.from_numpy(batch.is_macro.copy())

        return {
            "ep_wins": ep_wins, "ep_antes": ep_antes, "ep_rounds": ep_rounds,
            "practice_wins": practice_wins, "retry_wins": retry_wins,
            "fail_antes": fail_antes, "ladder_hits": ladder_hits,
            "reroll_practice_hits": reroll_practice_hits,
            "reroll_force_hits": reroll_force_hits,
            "boss_swap_hits": boss_swap_hits,
            "env_panics": int(getattr(env, "panic_count", 0)) - _panics0,
            "next_v_tac_cpu": next_v_tac_cpu, "next_v_mac_cpu": next_v_mac_cpu,
            "next_is_macro_cpu": next_is_macro_cpu,
        }

    # [v3 · 吞吐] 采样 / 更新异步重叠：另一份 model 副本 + 第二块 RolloutBuffer，
    # 后台线程收下一批 rollout 的同时主线程做本轮的 PPO 更新。
    _roll_buf_next: RolloutBuffer | None = None
    _roll_model: Any = None
    _roll_thread: threading.Thread | None = None
    _roll_box: dict[str, Any] = {}
    _roll_err: list[BaseException] = []
    if cfg.async_rollout:
        _roll_buf_next = RolloutBuffer(cfg.rollout_steps, cfg.num_envs, pin_memory=(device.type == "cuda"))
        # 权重装载必须落在**未被 torch.compile 包住**的模块上（否则 state_dict 多出 `_orig_mod.` 前缀）
        _roll_model_raw = copy.deepcopy(raw_model)
        _roll_model = torch.compile(_roll_model_raw) if cfg.compile else _roll_model_raw
        _roll_model.eval()

    def _roll_start_next() -> None:
        def _bg() -> None:
            try:
                _roll_box["seg"] = _collect(_roll_buf_next, _roll_model)
            except BaseException as exc:  # noqa: BLE001
                _roll_err.append(exc)
        _roll_box.pop("seg", None)
        _roll_thread_local = threading.Thread(target=_bg, daemon=True)
        _roll_thread_local.start()
        _roll_box["thread"] = _roll_thread_local

    try:
        if cfg.async_rollout:
            # 先同步收一份（也在主线程触发 torch.compile 预热），写进 `_roll_buf_next`；
            # 之后循环里先 swap（数据进 `buf`）再让后台线程往空出来的那块收下一批。
            _roll_box["seg"] = _collect(_roll_buf_next, _roll_model)
        while global_step < cfg.total_steps and not stop_requested:
            t_roll_start = time.perf_counter()
            if cfg.async_rollout and _roll_buf_next is not None:
                # [v3] 上一轮在后台收好：取指标 + 把当前策略快照给下一批采集 + 交换两块 buffer
                while "seg" not in _roll_box and not _roll_err:
                    time.sleep(0.05)
                if _roll_err:
                    raise _roll_err[0]
                _th = _roll_box.pop("thread", None)
                if _th is not None:
                    _th.join()
                _seg = _roll_box.pop("seg")
                ep_wins = _seg["ep_wins"]
                ep_antes = _seg["ep_antes"]
                ep_rounds = _seg["ep_rounds"]
                practice_wins = _seg["practice_wins"]
                retry_wins = _seg["retry_wins"]
                env_panics = _seg["env_panics"]
                fail_antes = _seg["fail_antes"]
                ladder_hits = _seg["ladder_hits"]
                reroll_practice_hits = _seg["reroll_practice_hits"]
                reroll_force_hits = _seg["reroll_force_hits"]
                boss_swap_hits = _seg["boss_swap_hits"]
                env_panics = _seg["env_panics"]
                next_v_tac_cpu = _seg["next_v_tac_cpu"]
                next_v_mac_cpu = _seg["next_v_mac_cpu"]
                next_is_macro_cpu = _seg["next_is_macro_cpu"]
                # 异步模式下 t_roll = 主线程**空等**后台采集的时间（≤0 表示完全被更新掩盖）
                t_roll = max(0.0, time.perf_counter() - t_roll_start)
                # 交换两块 buffer + 用刚取到的权重启动下一次采集（后台）
                buf, _roll_buf_next = _roll_buf_next, buf
                _roll_model_raw.load_state_dict(raw_model.state_dict())
                _roll_start_next()
            else:
                _seg = _collect(buf, model)
                ep_wins = _seg["ep_wins"]
                ep_antes = _seg["ep_antes"]
                ep_rounds = _seg["ep_rounds"]
                practice_wins = _seg["practice_wins"]
                retry_wins = _seg["retry_wins"]
                fail_antes = _seg["fail_antes"]
                ladder_hits = _seg["ladder_hits"]
                reroll_practice_hits = _seg["reroll_practice_hits"]
                reroll_force_hits = _seg["reroll_force_hits"]
                boss_swap_hits = _seg["boss_swap_hits"]
                env_panics = _seg["env_panics"]
                next_v_tac_cpu = _seg["next_v_tac_cpu"]
                next_v_mac_cpu = _seg["next_v_mac_cpu"]
                next_is_macro_cpu = _seg["next_is_macro_cpu"]
                t_roll = time.perf_counter() - t_roll_start

            advantages, returns = compute_two_timescale_gae(
                buf.rewards,
                buf.dones,
                buf.is_macro,
                buf.v_tac,
                buf.v_mac,
                next_v_tac_cpu,
                next_v_mac_cpu,
                next_is_macro_cpu,
                gamma=cfg.gamma,
                lam_tac=cfg.lam_tac,
                lam_mac=cfg.lam_mac,
            )

            # [v2] future-readout 目标：H 步之后的 returns（默认 H=12；[v3.3] 可用 --future-h 调）
            _H = max(1, int(cfg.future_h))
            # ⚠️ 视界 ≥ rollout 长度时窗口是空的 ⇒ future 损失会**静默变 0**（"指标恒 0 没人发现"的老坑）。
            #    这里直接夹到 T-1 并打一行警告。
            if _H >= buf.t_steps:
                print(
                    f"[warn] --future-h {_H} ≥ rollout_steps {buf.t_steps}："
                    f"future 目标窗口为空，自动夹到 {buf.t_steps - 1}",
                    flush=True,
                )
                _H = max(1, buf.t_steps - 1)
            _fut_t = torch.zeros_like(returns)
            _fut_m = torch.zeros(returns.shape, dtype=torch.bool)
            if buf.t_steps > _H:
                _fut_t[: buf.t_steps - _H] = returns[_H:]
                _done_win = torch.zeros((buf.t_steps - _H, buf.n_envs), dtype=torch.bool)
                for _k in range(_H):
                    _done_win |= buf.dones[_k : _k + buf.t_steps - _H]
                _fut_m[: buf.t_steps - _H] = ~_done_win
            buf.fut_target.copy_(_fut_t)
            buf.fut_mask.copy_(_fut_m)
            # [v3 · 金钱规划] aux 头第 3 个输出：预测 **12 步之后的钱**（dollars/25，取自 obs 特征
            # g[28]），用同一个窗口 mask。作用：逼 trunk 学会「花钱 → 未来钱变少 → 利息变少」的
            # 动力学，critic 才能把钱的影子价格估对（实测每 $1/底注 ≈ +2.8~3.3pp）。
            if _fut_m.any():
                _money = buf.global_feats[:, :, 28]  # (T, N) = clamp(dollars/25, -1, 4)
                _mon_t = torch.zeros_like(returns)
                _mon_t[: buf.t_steps - _H] = _money[_H:]
                buf.money_target.copy_(_mon_t)

            t_upd_start = time.perf_counter()
            # [v2.1] 辅助头给两个「结局」标签（一个 2 输出头，见 model.aux_head）：
            #   0) 本局最终会不会赢（稀疏 3–12%，但就是价值目标本身）
            #   1) **当前这个盲注**会不会通过（STS2 的 fight outcome，本地且密 —— 实测正例 ~91%，
            #      真正有判别力的是「会不会在这里倒下」，正是 critic 要学的那条边界）
            # 反向扫描：本局在这里结束 ⇒ 知道结局；当前盲注后面被通过 ⇒ 知道；否则掩码掉。
            cur_out = torch.zeros(buf.n_envs, dtype=torch.float32)
            out_known = torch.zeros(buf.n_envs, dtype=torch.bool)
            cur_cleared = torch.zeros(buf.n_envs, dtype=torch.bool)
            clear_known = torch.zeros(buf.n_envs, dtype=torch.bool)
            for tt in range(buf.t_steps - 1, -1, -1):
                d_t = buf.dones[tt]
                # 跨过局末 → 从后面那局带来的状态一律作废
                cur_out = torch.where(d_t, torch.zeros_like(cur_out), cur_out)
                out_known = torch.where(d_t, torch.zeros_like(out_known), out_known)
                cur_cleared = torch.where(d_t, torch.zeros_like(cur_cleared), cur_cleared)
                clear_known = torch.where(d_t, torch.zeros_like(clear_known), clear_known)
                # 标签 0：整局结局
                cur_out = torch.where(d_t, buf.ep_outcome[tt], cur_out)
                out_known = out_known | d_t
                # 标签 1：当前盲注是否被通过
                c_t = buf.blind_clear[tt]
                cur_cleared = cur_cleared | c_t
                clear_known = clear_known | c_t | buf.terminated[tt]
                buf.aux_target[tt] = cur_out
                buf.aux_mask[tt] = out_known
                buf.blind_target[tt] = cur_cleared.float()
                buf.blind_mask[tt] = clear_known
            aux_cover = float(buf.aux_mask.float().mean())
            aux_pos_rate = float(
                buf.aux_target[buf.aux_mask].mean() if bool(buf.aux_mask.any()) else 0.0
            )
            blind_pos_rate = float(
                buf.blind_target[buf.blind_mask].mean() if bool(buf.blind_mask.any()) else 0.0
            )
            # [v3 · 模仿学习] 专家 BC 系数线性退火到 0（前 `expert_bc_steps` 步带路）
            _bc_anneal = (
                max(0.0, 1.0 - float(global_step) / max(1.0, float(cfg.expert_bc_steps)))
                if cfg.expert_bc_coef > 0.0 and cfg.expert_keys
                else 0.0
            )
            # [v3.3 · 老师在线蒸馏] 两条时间线：
            #   ① 前 `distill_only_steps` 步 = 纯蒸馏（rl_scale=0，只跟老师学，不看优势）
            #   ② 之后 = RL 开回来，同时 KL 系数在 `teacher_kl_steps` 步内线性退火到 0
            #      （Kickstarting 的「老师自己退场」；恒定不退火会把学生永远封在老师水平）
            _teacher_kl = (
                teacher_kl_coef_at(
                    global_step,
                    float(cfg.teacher_kl),
                    int(cfg.teacher_kl_steps),
                    int(cfg.distill_only_steps),
                )
                if teacher_net is not None
                else 0.0
            )
            _rl_scale = rl_scale_at(global_step, int(cfg.distill_only_steps))
            stats = ppo_update(
                model, opt_muon, opt_adam, ema, buf, advantages, returns, cfg, device,
                bc_coef=float(cfg.expert_bc_coef) * _bc_anneal,
                pc=purchase_counts.counts,
                teacher=teacher_net,
                teacher_global=teacher_global,
                teacher_kl=_teacher_kl,
                rl_scale=_rl_scale,
                teacher_weights=teacher_weights,
            )
            t_upd = time.perf_counter() - t_upd_start

            global_step += steps_per_update
            update_idx += 1
            sps = steps_per_update / max(1e-6, t_roll + t_upd)

            rec: dict[str, float] = {
                "update": float(update_idx),
                "step": float(global_step),
                "sps": float(sps),
                "t_roll": float(t_roll),
                "t_upd": float(t_upd),
                "ep_count": float(len(ep_wins)),
                "train_win_rate": float(np.mean(ep_wins)) if ep_wins else 0.0,
                "train_mean_ante": float(np.mean(ep_antes)) if ep_antes else 0.0,
                "train_mean_rounds": float(np.mean(ep_rounds)) if ep_rounds else 0.0,
                "lr_muon": float(opt_muon.param_groups[0]["lr"]),
                "aux_cover": aux_cover,
                "aux_pos_rate": aux_pos_rate,
                "blind_pos_rate": blind_pos_rate,
                # [v3] 三级回退阶梯：本轮用到 盲注/底注/整局 各几次
                "ladder_blind": float(ladder_hits[0]),
                "ladder_ante": float(ladder_hits[1]),
                "ladder_run": float(ladder_hits[2]),
                "reroll_practice": float(reroll_practice_hits),
                "reroll_force": float(reroll_force_hits),
                "boss_swap": float(boss_swap_hits),
                # [v3.1] Rust 引擎 panic 被 env.step 兜住的次数（>0 说明有坏状态被重开了）
                "env_panics": float(env_panics),
                # [v3.1 · 第 9 次修订] 反事实 BC 的损失（>0 说明强制样本里有 adv>0 的、正在被拉起来）
                "cf_bc_loss": float(stats.get("cf_bc_loss", 0.0)),
                # [v3.3 · 老师在线蒸馏] 本轮实际用的蒸馏系数（退火后的值）
                "teacher_kl_coef": float(_teacher_kl),
                **stats,
                # [v3.1] 购买新颖度计数（看多少冷门道具被买到过）
                **purchase_counts.stats(),
            }
            if bp_buf is not None:
                rec["practice_count"] = float(len(practice_wins))
                rec["practice_win_rate"] = float(np.mean(practice_wins)) if practice_wins else 0.0
                rec.update(bp_buf.stats())
                # [v2 · Phase 4a] 失败剖面 + 同种子重打
                rec["loss_count"] = float(len(fail_antes))
                rec["loss_mean_ante"] = float(np.mean(fail_antes)) if fail_antes else 0.0
                rec["loss_mode_ante"] = (
                    float(max(set(fail_antes), key=fail_antes.count)) if fail_antes else 0.0
                )
                rec["retry_count"] = float(len(retry_wins))
                rec["retry_win_rate"] = float(np.mean(retry_wins)) if retry_wins else 0.0

            if not stop_requested and cfg.eval_every > 0 and update_idx % cfg.eval_every == 0:
                eval_stake = cfg.eval_stake if cfg.eval_stake is not None else cfg.stakes[0]
                if cfg.eval_all_decks and len(cfg.back_keys) > 1:
                    all_wins = 0
                    all_total = 0
                    all_antes: list[float] = []
                    all_rounds: list[float] = []
                    all_max_ante = 1
                    for bk in cfg.back_keys:
                        ev_b = evaluate_model(
                            ema.module,
                            split="DEV-500",
                            limit=cfg.eval_seeds,
                            back=bk,
                            stake=eval_stake,
                            batch_envs=min(cfg.eval_batch_envs, cfg.eval_seeds),
                            num_threads=cfg.num_threads,
                            max_free_moves=cfg.max_free_moves,
                            zero_previews=cfg.zero_previews,
                            device=device,
                        )
                        all_wins += ev_b.win_ci.wins
                        all_total += ev_b.n_seeds
                        all_antes.append(ev_b.mean_ante)
                        all_rounds.append(ev_b.mean_rounds)
                        all_max_ante = max(all_max_ante, ev_b.max_ante)
                    eval_wr = all_wins / max(1, all_total)
                    eval_ante = float(np.mean(all_antes))
                    eval_rounds = float(np.mean(all_rounds))
                    print(
                        f"  [EVAL EMA DEV-500 {len(cfg.back_keys)}decks S{eval_stake} "
                        f"n={all_total}] win={100 * eval_wr:.2f}% ({all_wins}/{all_total}) "
                        f"mean_ante={eval_ante:.2f} max_ante={all_max_ante} "
                        f"rounds={eval_rounds:.2f}",
                        flush=True,
                    )
                else:
                    ev = evaluate_model(
                        ema.module,
                        split="DEV-500",
                        limit=cfg.eval_seeds,
                        back=cfg.back_keys[0],
                        stake=eval_stake,
                        batch_envs=min(cfg.eval_batch_envs, cfg.eval_seeds),
                        num_threads=cfg.num_threads,
                        max_free_moves=cfg.max_free_moves,
                        zero_previews=cfg.zero_previews,
                        device=device,
                    )
                    eval_wr = ev.win_ci.rate
                    eval_ante = ev.mean_ante
                    eval_rounds = ev.mean_rounds
                    print(
                        f"  [EVAL EMA DEV-500 {cfg.back_keys[0]} S{eval_stake} n={ev.n_seeds}] "
                        f"win={ev.win_ci.format_pct()} "
                        f"mean_ante={ev.mean_ante:.2f} max_ante={ev.max_ante} "
                        f"rounds={ev.mean_rounds:.2f}",
                        flush=True,
                    )

                rec["eval_win_rate"] = eval_wr
                rec["eval_mean_ante"] = eval_ante
                rec["eval_mean_rounds"] = eval_rounds

                improved = (eval_wr > best_win_rate) or (
                    eval_wr == best_win_rate and eval_ante > best_eval_ante
                )
                if improved:
                    best_win_rate = eval_wr
                    best_eval_ante = eval_ante
                    evals_since_improve = 0
                    _save_ckpt(
                        run_dir / "best.pt",
                        model,
                        ema,
                        opt_muon,
                        opt_adam,
                        global_step,
                        update_idx,
                        best_win_rate,
                        mcfg,
                        extra=_ckpt_extra(best_eval_ante, evals_since_improve, lr_scale),
                    )
                else:
                    evals_since_improve += 1
                    if (
                        cfg.lr_plateau_patience > 0
                        and evals_since_improve >= cfg.lr_plateau_patience
                        and lr_scale > cfg.lr_min_scale + 1e-9
                    ):
                        lr_scale = max(cfg.lr_min_scale, lr_scale * 0.5)
                        evals_since_improve = 0
                        for pg in opt_muon.param_groups:
                            pg["lr"] = cfg.lr_muon * lr_scale
                        for pg in opt_adam.param_groups:
                            pg["lr"] = cfg.lr_adam * lr_scale
                        print(
                            f"  [LR PLATEAU] Halving LR -> scale={lr_scale:.3f} "
                            f"(muon={cfg.lr_muon * lr_scale:.2e}, "
                            f"adam={cfg.lr_adam * lr_scale:.2e})",
                            flush=True,
                        )

            if cfg.save_every > 0 and update_idx % cfg.save_every == 0:
                _save_ckpt(
                    run_dir / "latest.pt",
                    model,
                    ema,
                    opt_muon,
                    opt_adam,
                    global_step,
                    update_idx,
                    best_win_rate,
                    mcfg,
                    extra=_ckpt_extra(best_eval_ante, evals_since_improve, lr_scale),
                )

            if cfg.log_every > 0 and update_idx % cfg.log_every == 0:
                bp_str = ""
                if bp_buf is not None:
                    bp_str = (
                        f" | bp={int(rec['bp_size'])} "
                        f"p_win={100 * rec['practice_win_rate']:.1f}%"
                        f"(n={int(rec['practice_count'])}) "
                        f"loss@{int(rec['loss_mode_ante'])}"
                        f"({int(rec['loss_count'])})"
                        f" retry={int(rec['retry_count'])}"
                        f"({100 * rec['retry_win_rate']:.0f}%)"
                    )
                if any(cfg.retry_ladder):
                    bp_str += (
                        f" | 阶梯 盲注/底注/整局="
                        f"{int(rec['ladder_blind'])}/{int(rec['ladder_ante'])}/{int(rec['ladder_run'])}"
                    )
                if rec.get("env_panics", 0.0) > 0.0:
                    bp_str += f" | ⚠️ Rust panic×{int(rec['env_panics'])}（已重开）"
                if teacher_net is not None and rec.get("teacher_kl_coef", 0.0) > 0.0:
                    bp_str += (
                        f" | 师 kl={rec.get('teacher_loss', 0.0):.3f}"
                        f" agree={100 * rec.get('teacher_agree', 0.0):.1f}%"
                        f" w={rec['teacher_kl_coef']:.2f}"
                        + ("（纯蒸馏）" if rec.get("rl_scale", 1.0) == 0.0 else "")
                    )
                print(
                    f"upd={update_idx:5d} step={global_step:10,d} sps={sps:6,.0f} "
                    f"(roll={t_roll:.2f}s upd={t_upd:.2f}s) | "
                    f"ante={rec['train_mean_ante']:.2f} rnd={rec['train_mean_rounds']:.2f} "
                    f"win={100 * rec['train_win_rate']:.1f}% (n={int(rec['ep_count'])}) | "
                    f"pg={stats['pg_loss']:+.4f} vf={stats['v_loss']:.3f} "
                    f"kl={stats['approx_kl']:.4f} "
                    f"ent=({stats['ent_tac']:.2f}/{stats['ent_mac']:.2f}){bp_str}",
                    flush=True,
                )
                with metrics_path.open("a", encoding="utf-8") as fh:
                    fh.write(_metrics_line(metrics_path, rec))
            last_metrics = rec

        _save_ckpt(
            run_dir / "latest.pt",
            model,
            ema,
            opt_muon,
            opt_adam,
            global_step,
            update_idx,
            best_win_rate,
            mcfg,
            extra=_ckpt_extra(best_eval_ante, evals_since_improve, lr_scale),
        )
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
        signal.signal(signal.SIGINT, prev_sigint)

    return last_metrics


def _bak_path(path: Path) -> Path:
    """`latest.pt` -> `latest.bak.pt`（上一个完好副本）。"""
    return path.with_name(f"{path.stem}.bak{path.suffix}")


def _ckpt_extra(best_eval_ante: float, evals_since_improve: int, lr_scale: float) -> dict[str, Any]:
    """[断电可续补丁] 额外持久化：plateau/eval 状态 + RNG 状态。

    没有这些，续训后无法复现、LR 会跳回满值、平局会被误判为 improved。
    """
    return {
        "best_eval_ante": best_eval_ante,
        "evals_since_improve": evals_since_improve,
        "lr_scale": lr_scale,
        "rng_torch": torch.get_rng_state(),
        "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "rng_numpy": np.random.get_state(),
    }


def _restore_rng(ckpt: dict[str, Any]) -> None:
    """[断电可续补丁] 恢复 RNG 状态（失败只告警，不影响训练）。

    注意 `map_location=device` 会把 RNG 的 ByteTensor 也搬到 CUDA，而
    `set_rng_state` 只接受 CPU 张量，所以这里必须显式搬回 CPU。
    """

    def _cpu_byte(t: Any) -> Any:
        if torch.is_tensor(t):
            return t.detach().to("cpu", torch.uint8)
        return t

    try:
        if ckpt.get("rng_torch") is not None:
            torch.set_rng_state(_cpu_byte(ckpt["rng_torch"]))
        rng_cuda = ckpt.get("rng_cuda")
        if rng_cuda and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([_cpu_byte(s) for s in rng_cuda])
        if ckpt.get("rng_numpy") is not None:
            np.random.set_state(ckpt["rng_numpy"])
    except Exception as exc:  # noqa: BLE001
        print(f"[resume] RNG 状态恢复失败（忽略）: {type(exc).__name__}: {exc}", flush=True)


def _atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    """[断电可续补丁] 原子写入：先写同目录 `.tmp` 并 fsync，再原子替换；旧文件转存 `.bak`。

    断电只会留下一个 `.tmp`；正式文件要么是旧的完好版本，要么是新的完好版本，
    永远不会被 `open("wb")` 截断成半截。
    """
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as fh:
        torch.save(payload, fh)
        fh.flush()
        os.fsync(fh.fileno())
    if path.exists():
        bak = _bak_path(path)
        try:
            if bak.exists():
                bak.unlink()
            os.replace(path, bak)
        except OSError:
            pass
    os.replace(tmp, path)


def _save_ckpt(
    path: Path,
    model: Any,
    ema: ModelEMA,
    opt_muon: torch.optim.Optimizer,
    opt_adam: torch.optim.Optimizer,
    global_step: int,
    update_idx: int,
    best_win_rate: float,
    mcfg: ModelConfig,
    extra: dict[str, Any] | None = None,
) -> None:
    raw_model = _unwrap_model(model)
    payload: dict[str, Any] = {
        "model": raw_model.state_dict(),
        "ema": ema.module.state_dict(),
        "opt_muon": opt_muon.state_dict(),
        "opt_adam": opt_adam.state_dict(),
        "global_step": global_step,
        "update_idx": update_idx,
        "ema_updates": ema.num_updates,
        "best_win_rate": best_win_rate,
        "model_config": asdict(mcfg),
    }
    if extra:
        payload.update(extra)
    _atomic_torch_save(payload, path)


def _load_ckpt_with_fallback(
    path: Path, run_dir: Path, device: torch.device, mcfg: ModelConfig
) -> tuple[dict[str, Any], Path]:
    """[断电可续补丁] 依次尝试 path -> .bak -> best.pt -> best.bak.pt；全部失败才报错。"""
    candidates: list[Path] = [
        path,
        _bak_path(path),
        run_dir / "best.pt",
        _bak_path(run_dir / "best.pt"),
    ]
    seen: set[Path] = set()
    problems: list[str] = []
    for cand in candidates:
        if cand in seen:
            continue
        seen.add(cand)
        if not cand.exists():
            continue
        try:
            ckpt = torch.load(cand, map_location=device, weights_only=False)
        except Exception as exc:  # noqa: BLE001 半截文件 / 损坏
            problems.append(f"{cand.name}: {type(exc).__name__}: {str(exc)[:100]}")
            continue
        if not isinstance(ckpt, dict):
            problems.append(f"{cand.name}: checkpoint is not a dict")
            continue
        if "model" not in ckpt and "ema" in ckpt:
            # Slim EMA checkpoints are safe weight initializers for a fresh run;
            # optimizer momentum is intentionally absent and handled above.
            ckpt["model"] = ckpt["ema"]
        if "model" not in ckpt:
            problems.append(f"{cand.name}: missing model/ema weights")
            continue
        saved_mcfg = ckpt.get("model_config") or {}
        mismatch = {
            k: (saved_mcfg.get(k), v)
            for k, v in asdict(mcfg).items()
            if saved_mcfg.get(k) not in (None, v)
        }
        if mismatch:
            raise SystemExit(
                f"[resume] 检查点 {cand} 的 model_config 与当前参数不一致: {mismatch}\n"
                f"         请使用与检查点一致的 --d-model/--n-layers/--reward-mode 等参数。"
            )
        if problems:
            print("[resume] 已跳过不可用的检查点: " + "; ".join(problems), flush=True)
        if cand != path:
            print(f"[resume] 主检查点不可用，回退到 {cand}", flush=True)
        return ckpt, cand
    raise SystemExit(
        "[resume] 找不到可用的检查点。尝试过: "
        + ", ".join(str(c) for c in candidates)
        + ("\n         问题: " + " | ".join(problems) if problems else "")
    )


def _missing_trailing_newline(path: Path) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    with path.open("rb") as fh:
        fh.seek(-1, os.SEEK_END)
        return fh.read(1) != b"\n"


def _metrics_line(path: Path, rec: dict[str, Any]) -> str:
    """[断电可续补丁] 若文件尾部是半行（上次断电留下），先补一个换行。"""
    prefix = "\n" if _missing_trailing_newline(path) else ""
    return prefix + json.dumps(rec) + "\n"


ALL_BACK_KEYS: tuple[str, ...] = (
    "b_red",
    "b_blue",
    "b_yellow",
    "b_green",
    "b_black",
    "b_magic",
    "b_nebula",
    "b_ghost",
    "b_abandoned",
    "b_checkered",
    "b_zodiac",
    "b_painted",
    "b_anaglyph",
    "b_plasma",
    "b_erratic",
)


def _parse_backs(raw: str) -> tuple[str, ...]:
    if raw.strip().lower() == "all":
        return ALL_BACK_KEYS
    return tuple(x.strip() for x in raw.split(",") if x.strip())


def _parse_stakes(raw: str) -> tuple[int, ...]:
    if raw.strip().lower() == "all":
        return (1, 2, 3, 4, 5, 6, 7, 8)
    return tuple(int(x.strip()) for x in raw.split(",") if x.strip())


def main() -> None:
    p = argparse.ArgumentParser(description="Train Balatro Entity Transformer with SMDP PPO.")
    p.add_argument("--num-envs", type=int, default=128)
    p.add_argument("--num-threads", type=int, default=4)
    p.add_argument("--rollout-steps", type=int, default=128)
    p.add_argument("--backs", default="b_red", help="Comma-separated back keys or 'all'")
    p.add_argument("--stakes", default="1", help="Comma-separated stakes 1..8 or 'all'")
    p.add_argument("--total-steps", type=int, default=1_000_000)
    p.add_argument("--minibatch-size", type=int, default=2048)
    p.add_argument("--microbatch-size", type=int, default=512)
    p.add_argument("--ppo-epochs", type=int, default=2)
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--n-layers", type=int, default=6)
    p.add_argument("--lr-muon", type=float, default=1.0e-3)
    p.add_argument("--lr-adam", type=float, default=5.0e-4)
    p.add_argument("--vf-coef", type=float, default=1.0)
    p.add_argument("--aux-coef", type=float, default=0.25)  # [v2] outcome 辅助头损失系数
    p.add_argument("--future-coef", type=float, default=0.05)  # [v2] future-readout 损失系数
    # [v3.3] future-readout 视界（步）。12 = 原值；调大 = 逐动作价值读数看得更远（更像 Q(s,a)）
    p.add_argument("--future-h", type=int, default=12)
    # [v3.3] 结构：子集 mean+max 池化（零新增参数，但与 pool_max=False 的 ckpt 不通用）
    p.add_argument("--pool-max", action="store_true")
    # [v3.3] 结构：子集内小注意力（+2 个标量 gate 参数）
    p.add_argument("--sub-attn", action="store_true")
    # [v3.3] 两时间尺度 GAE 的 λ（默认 0.95/0.95）。调高 λ_mac 能让终局 +4.0 回传到更早的购买
    p.add_argument("--lam-tac", type=float, default=0.95)
    p.add_argument("--lam-mac", type=float, default=0.95)
    # ── [v3.3 · 老师在线蒸馏 Kickstarting] ────────────────────────────────────
    # 冻结 teacher（v3.2 权重，如 models/v32_stages/stage6_best_ema.pt）在同状态上对学生做
    # KL(teacher‖student)；`--distill-only-steps` 之前关掉策略梯度 = 「先蒸馏」，之后 RL 接手
    # 且 KL 系数在 `--teacher-kl-steps` 内线性退火到 0（老师自己退场，学生才可能超过老师）。
    p.add_argument("--teacher-ckpt", type=str, default="")
    p.add_argument("--teacher-kl", type=float, default=0.0)
    p.add_argument("--teacher-kl-steps", type=int, default=0)
    p.add_argument("--distill-only-steps", type=int, default=0)
    # [v3.3 · 老师蒸馏 DAgger 状态覆盖] 前 frac×num_envs 个 env 由老师代选动作 ——
    # 学生自己走不到「金注 ante 5–8」那类状态，光靠它自己的轨迹抄不到老师的真本事。
    # 这些样本不进策略梯度（off-policy），只喂 KL 蒸馏。0 = 关。
    p.add_argument("--teacher-env-frac", type=float, default=0.0)
    # [v3.3 · 蒸馏族加权] 免费挪牌/排序、商店经济两类动作在 KL 里的权重（都 1.0 = 不加权）
    p.add_argument("--teacher-free-weight", type=float, default=1.0)
    p.add_argument("--teacher-shop-weight", type=float, default=1.0)
    p.add_argument("--ent-tac", type=float, default=0.003)
    p.add_argument("--ent-mac", type=float, default=0.005)
    p.add_argument("--ema-decay", type=float, default=0.995)
    p.add_argument("--reward-mode",
                   choices=("milestone", "milestone_ante", "win_only"), default="milestone")
    # [v3] 重掷 Boss 可达性：练习恢复里按概率构造「高致死 Boss + Director's Cut + $10」
    p.add_argument("--reroll-practice-prob", type=float, default=0.0)
    p.add_argument("--reroll-practice-envs", type=int, default=0)
    p.add_argument("--reroll-practice-force-prob", type=float, default=0.0)
    p.add_argument("--reroll-practice-min-ante", type=int, default=4)
    # [v3] 买券/买 Luchador 的探索奖励（前 N 步线性退火到 0）
    p.add_argument("--voucher-explore-bonus", type=float, default=0.0)
    p.add_argument("--voucher-explore-steps", type=int, default=50_000_000)
    p.add_argument("--money-coef", type=float, default=0.0)  # [v3] 金钱规划 aux 头系数
    # [v3] 小丑成长势能整形（PBRS，策略不变）：0 = 关；建议 0.05
    p.add_argument("--growth-shaping", type=float, default=0.0)
    # [v3 · 模仿学习] 攻略专家名单（逗号分隔的 joker key；空 = 关）+ 行为克隆系数 / 退火步数
    p.add_argument("--expert-keys", type=str, default="")
    p.add_argument("--expert-bc-coef", type=float, default=0.05)
    p.add_argument("--expert-bc-steps", type=int, default=50_000_000)
    # [v3 · 组合自动发现] 已验证组合文件（凑组合 BC 标签）
    p.add_argument("--combo-file", type=str, default="")
    # [v3] KL 早停阈值倍数（默认 1.5；异步 rollout 下建议 3.0）
    p.add_argument("--early-stop-kl-mult", type=float, default=1.5)
    # ── [v3.1] ────────────────────────────────────────────────────────────────
    # 高分指引：清盲注时按「实际分数/目标分数」的余量给奖励（参见 env.rs）
    p.add_argument("--score-margin-coef", type=float, default=0.0)
    # 稀有动作探索：买「很少被买过」的中心给数据驱动的新颖度奖励
    p.add_argument("--purchase-novelty-bonus", type=float, default=0.0)
    p.add_argument("--purchase-novelty-steps", type=int, default=300_000_000)
    # 自模仿 SIL：回放「自己赢过的那一局」的动作（稀有购买加权）
    p.add_argument("--sil-coef", type=float, default=0.0)
    p.add_argument("--sil-rarity-boost", type=float, default=1.0)
    # [v3.1 · 第 9 次修订] 反事实 BC：强制探索注入的动作 + critic 说它更好（adv>0）→ 行为回归
    p.add_argument("--cf-bc-coef", type=float, default=0.0)
    # 长视野辅助头：预测本局最终底注/8
    p.add_argument("--ante-aux-coef", type=float, default=0.0)
    # Boss 课程：同状态换 Boss 反事实 / PLR² 打分 / ADR 难度带 / 商店练习配比
    p.add_argument("--boss-swap-prob", type=float, default=0.0)
    p.add_argument("--plr-temperature", type=float, default=1.0)
    p.add_argument("--plr-staleness", type=float, default=0.25)
    p.add_argument("--bp-band-low", type=float, default=0.25)
    p.add_argument("--bp-band-high", type=float, default=0.75)
    p.add_argument("--bp-shop-mix", type=float, default=0.5)
    p.add_argument("--zero-previews", action="store_true")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--async-rollout", action="store_true")
    p.add_argument("--run-dir", default="runs/default")
    p.add_argument("--eval-every", type=int, default=20)
    p.add_argument("--eval-seeds", type=int, default=64)
    p.add_argument("--eval-batch-envs", type=int, default=64)
    p.add_argument("--eval-stake", type=int, default=None)
    p.add_argument("--eval-all-decks", action="store_true")
    p.add_argument("--save-every", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", default=None)
    p.add_argument("--boss-practice-prob", type=float, default=0.0)
    p.add_argument("--boss-practice-min-ante", type=int, default=5)
    p.add_argument("--boss-practice-capacity", type=int, default=4096)
    p.add_argument("--boss-practice-warmup", type=int, default=128)
    p.add_argument("--boss-practice-max-replays", type=int, default=12)
    p.add_argument("--boss-practice-capture-prob", type=float, default=0.35)
    p.add_argument("--boss-practice-failure-driven", action="store_true")
    p.add_argument("--retry-same-seed-prob", type=float, default=0.0)
    p.add_argument("--retry-same-seed-max", type=int, default=2)
    p.add_argument("--retry-same-seed-resample", action="store_true")
    # [v3] 三级回退阶梯：--retry-ladder 2,1,1 = (盲注开始重打2次, 底注开始重打1次, 整局重打1次)
    p.add_argument("--retry-ladder", default="0,0,0",
                   help="三级回退次数：盲注开始,底注开始(3盲注前),整局开始；全 0 = 关")
    p.add_argument("--ladder-blind-snap-prob", type=float, default=0.35)
    p.add_argument("--ladder-blind-min-ante", type=int, default=2)
    p.add_argument("--lr-plateau-patience", type=int, default=0)
    p.add_argument("--lr-min-scale", type=float, default=0.125)
    args = p.parse_args()

    cfg = TrainConfig(
        num_envs=args.num_envs,
        num_threads=args.num_threads,
        rollout_steps=args.rollout_steps,
        back_keys=_parse_backs(args.backs),
        stakes=_parse_stakes(args.stakes),
        total_steps=args.total_steps,
        minibatch_size=args.minibatch_size,
        microbatch_size=args.microbatch_size,
        ppo_epochs=args.ppo_epochs,
        d_model=args.d_model,
        n_layers=args.n_layers,
        lr_muon=args.lr_muon,
        lr_adam=args.lr_adam,
        vf_coef=args.vf_coef,
        aux_coef=args.aux_coef,
        future_coef=args.future_coef,
        future_h=args.future_h,
        pool_max=bool(args.pool_max),
        sub_attn=bool(args.sub_attn),
        lam_tac=args.lam_tac,
        lam_mac=args.lam_mac,
        teacher_ckpt=args.teacher_ckpt,
        teacher_kl=args.teacher_kl,
        teacher_kl_steps=args.teacher_kl_steps,
        distill_only_steps=args.distill_only_steps,
        teacher_env_frac=args.teacher_env_frac,
        teacher_free_weight=args.teacher_free_weight,
        teacher_shop_weight=args.teacher_shop_weight,
        ent_coef_tac=args.ent_tac,
        ent_coef_mac=args.ent_mac,
        ema_decay=args.ema_decay,
        reward_mode=args.reward_mode,
        zero_previews=args.zero_previews,
        compile=args.compile,
        async_rollout=args.async_rollout,
        run_dir=args.run_dir,
        eval_every=args.eval_every,
        eval_seeds=args.eval_seeds,
        eval_batch_envs=args.eval_batch_envs,
        eval_stake=args.eval_stake,
        eval_all_decks=args.eval_all_decks,
        save_every=args.save_every,
        seed=args.seed,
        resume=args.resume,
        boss_practice_prob=args.boss_practice_prob,
        boss_practice_min_ante=args.boss_practice_min_ante,
        boss_practice_capacity=args.boss_practice_capacity,
        boss_practice_warmup=args.boss_practice_warmup,
        boss_practice_max_replays=args.boss_practice_max_replays,
        boss_practice_capture_prob=args.boss_practice_capture_prob,
        boss_practice_failure_driven=args.boss_practice_failure_driven,
        retry_same_seed_prob=args.retry_same_seed_prob,
        retry_same_seed_max=args.retry_same_seed_max,
        retry_same_seed_resample=args.retry_same_seed_resample,
        retry_ladder=tuple(int(x) for x in str(args.retry_ladder).split(",")),
        ladder_blind_snap_prob=args.ladder_blind_snap_prob,
        ladder_blind_min_ante=args.ladder_blind_min_ante,
        reroll_practice_prob=args.reroll_practice_prob,
        reroll_practice_envs=args.reroll_practice_envs,
        reroll_practice_force_prob=args.reroll_practice_force_prob,
        reroll_practice_min_ante=args.reroll_practice_min_ante,
        voucher_explore_bonus=args.voucher_explore_bonus,
        voucher_explore_steps=args.voucher_explore_steps,
        money_coef=args.money_coef,
        growth_shaping=args.growth_shaping,
        score_margin_coef=args.score_margin_coef,
        purchase_novelty_bonus=args.purchase_novelty_bonus,
        purchase_novelty_steps=args.purchase_novelty_steps,
        sil_coef=args.sil_coef,
        cf_bc_coef=args.cf_bc_coef,
        sil_rarity_boost=args.sil_rarity_boost,
        ante_aux_coef=args.ante_aux_coef,
        boss_swap_prob=args.boss_swap_prob,
        plr_temperature=args.plr_temperature,
        plr_staleness=args.plr_staleness,
        bp_band_low=args.bp_band_low,
        bp_band_high=args.bp_band_high,
        bp_shop_mix=args.bp_shop_mix,
        expert_keys=tuple(x.strip() for x in str(args.expert_keys).split(",") if x.strip()),
        expert_bc_coef=args.expert_bc_coef,
        expert_bc_steps=args.expert_bc_steps,
        combo_file=args.combo_file,
        early_stop_kl_mult=args.early_stop_kl_mult,
        lr_plateau_patience=args.lr_plateau_patience,
        lr_min_scale=args.lr_min_scale,
    )
    train(cfg)


if __name__ == "__main__":
    main()
