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
    HAND_WINDOW,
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
    successor_future_dim: int = 0
    successor_future_coef: float = 0.0
    public_world_model_dim: int = 0
    public_world_model_coef: float = 0.0
    # Conditional receding-horizon planner over a trained/frozen public world
    # model.  dim=0 preserves the parent state_dict and function.
    q_guided_replanning_dim: int = 0
    q_guided_replanning_horizon: int = 3
    q_guided_replanning_top_k: int = 16
    q_guided_replanning_temperature: float = 1.0
    q_guided_replanning_gamma: float = 0.8
    inverse_dynamics_dim: int = 0
    inverse_dynamics_coef: float = 0.0
    logged_q_lambda_dim: int = 0
    logged_q_lambda_coef: float = 0.0
    logged_q_lambda_trace: float = 0.95
    logged_q_lambda_ratio_clip: float = 1.0
    logged_q_lambda_target_clip: float = 10.0
    logged_q_lambda_target_ema: float = 0.9
    # RUDDER-style return contribution credit over completed rollout segments.
    rudder_credit_dim: int = 0
    rudder_credit_coef: float = 0.0
    rudder_credit_target_clip: float = 20.0
    rudder_credit_alpha_reg: float = 0.1
    episodic_success_memory: bool = False
    episodic_memory_top_k: int = 8
    episodic_memory_capacity: int = 2048
    temporal_cpc_dim: int = 0
    temporal_cpc_horizon: int = 12
    temporal_cpc_coef: float = 0.0
    temporal_cpc_temperature: float = 0.07
    # Action-conditioned return quantiles and lower-quartile CVaR residual.
    quantile_risk_dim: int = 0
    quantile_risk_coef: float = 0.0
    # Hindsight goal-conditioned public state/action advantage over Ante 8/9/10.
    hindsight_goal_dim: int = 0
    hindsight_goal_coef: float = 0.0
    # Masked discrete diffusion refiner over top-K play masks.
    diffusion_refiner_dim: int = 0
    diffusion_refiner_top_k: int = 32
    diffusion_refiner_steps: int = 2
    diffusion_refiner_coef: float = 0.0
    node_action_trees: int = 0
    node_action_depth: int = 4
    # [v3.3] 结构开关：子集 mean+max 池化（详见 model.ModelConfig.pool_max）。
    pool_max: bool = False
    # Zero-init gated, LayerNorm-scaled subset (max - mean) residual.
    gated_set_statistics: bool = False
    # [v3.3] 结构开关：子集内小注意力（详见 model.ModelConfig.sub_attn）。
    sub_attn: bool = False
    sub_attn_learned_qkv: bool = False
    sub_attn_slot_gates: bool = False
    sub_attn_post_fusion: bool = False
    sub_attn_dual_injection: bool = False
    sub_attn_learnable_temp: bool = False
    # Local-only LoRA structural research on attention qkv/proj.
    lora_rank: int = 0
    lora_alpha: float = 0.0
    lora_targets: str = "qkv+proj"
    adapter_dim: int = 0
    adapter_targets: str = "attn+mlp"
    ia3_enabled: bool = False
    dora_rank: int = 0
    dora_alpha: float = 0.0
    dora_targets: str = "qkv+proj"
    gated_residual: bool = False
    gated_residual_targets: str = "attn+mlp"
    extra_zero_block: bool = False
    phase_residual_gating: bool = False
    history_adapter_dim: int = 0
    candidate_attn_queries: int = 0
    top_candidate_attn_k: int = 0
    pairwise_difference_dim: int = 0
    pairwise_difference_top_k: int = 16
    shared_candidate_projection_dim: int = 0
    counterfactual_compare_dim: int = 0
    counterfactual_future: bool = False
    candidate_isab_dim: int = 0
    candidate_isab_inducing: int = 8
    slot_attention_slots: int = 0
    slot_attention_iterations: int = 2
    play_recurrent_refine_dim: int = 0
    phase_mlp_expert_dim: int = 0
    phase_film_routes: int = 0
    phase_film_trunk_dim: int = 0
    mixture_of_depths: bool = False
    mod_capacity: float = 0.25
    mod_max_skips: int = 1
    phase_logit_residual_dim: int = 0
    phase_head_lora_rank: int = 0
    phase_head_lora_alpha: float = 0.0
    phase_critic_residual_dim: int = 0
    card_subset_value_dim: int = 0
    extra_parallel_attn_heads: int = 0
    attention_head_gate: bool = False
    hierarchical_family_gate: bool = False
    availability_family_router: bool = False
    family_evidence_router: bool = False
    family_entity_attn: bool = False
    card_role_head_dim: int = 0
    card_role_future_dim: int = 0
    play_card_joker_graph_dim: int = 0
    pointer_subset_dim: int = 0
    subset_pair_interaction_dim: int = 0
    subset_hypergraph_dim: int = 0
    play_preview_film_dim: int = 0
    preview_threshold_utility_dim: int = 0
    public_risk_dueling_dim: int = 0
    preview_moe_dim: int = 0
    causal_subset_energy_dim: int = 0
    autoregressive_subset_dim: int = 0
    autoregressive_subset_coef: float = 0.0
    tt_subset_bond: int = 0
    loo_counterfactual_dim: int = 0
    hyperbolic_geometry_dim: int = 0
    task_hypernetwork_dim: int = 0
    subset_cardinality_calibration: bool = False
    entity_pair_bias: bool = False
    public_win_family_slope: bool = False
    shared_ac_adapter_dim: int = 0
    hand_summary_dim: int = 0
    hand_summary_film: bool = False
    cross_layer_highway_dim: int = 0
    cross_layer_memory_dim: int = 0
    temporal_memory_dim: int = 0
    selective_ssm_memory_dim: int = 0
    local_trajectory_dim: int = 0
    local_trajectory_window: int = 8
    local_trajectory_heads: int = 4
    local_trajectory_layers: int = 2
    masked_entity_reconstruction_dim: int = 0
    masked_entity_reconstruction_heads: int = 4
    masked_entity_reconstruction_ratio: float = 0.15
    masked_entity_reconstruction_coef: float = 0.0
    associative_delta_memory_dim: int = 0
    option_critic_options: int = 0
    option_critic_coef: float = 0.0
    trunk_soft_moe_dim: int = 0
    swiglu_residual_dim: int = 0
    hyper_connection_streams: int = 0
    raw_entity_pma_skip_dim: int = 0
    # ── [v3.3 · 老师在线蒸馏 Kickstarting] ────────────────────────────────────
    # 冻结的旧模型（v3.2，金注 25.0%）当 teacher，在同一状态上对学生做
    # KL(teacher‖student)（masked 动作分布）。空 = 不开。
    # 为什么：v3.3 加了 6 个新开关后从零起跑、S1/S2 比 v3.2 低 ~25pp（实测），
    # 每次 A/B 要 120M 步（本地 ~15h）；有了老师，学生从 25% 那一档出发，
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
    # Optional comma-separated parameter-name prefixes to keep trainable.
    # Empty preserves the normal full-model update.
    trainable_prefixes: str = ""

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
    # 无尽辅助价值：真通关后继续打到上限，监督生存/底注/轮数/余量
    endless_train: bool = False
    post_win_ante_cap: int = 10
    endless_aux_coef: float = 0.0
    post_win_reward_coef: float = 0.0
    # [v4 fix] HL-Gauss 值域显式覆盖（None = 按 reward_mode/endless 自动算）。
    # endless 会把回报推到 ≈10.5，默认上限 9.0 会把目标 clamp 掉 ⇒ 从零训练时用自动值；
    # 已有 checkpoint 的续训必须与它的 model_config 一致，别中途改。
    value_min: float | None = None
    value_max: float | None = None
    # [v4 fix · warm start] HL-Gauss 的 bin 个数（None = 默认 64）。
    # 从老 ckpt 暖启动又要放宽值域时，把 bin 数按「bin 宽不变」重算
    # （[-0.5, 9.0] 64 bin ⇒ bin 宽 0.1484；放到 [-0.5, 11.5] 要 81 bin，宽 0.1481），
    # 于是老的前 64 个 bin 语义 1:1 不变，只需在值头尾部补 17 行近零概率的新 bin。
    value_bins: int | None = None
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


def _reset_temporal_memory_on_done(
    memory_after_step: torch.Tensor,
    done: np.ndarray | torch.Tensor,
) -> torch.Tensor:
    """Carry active environments and zero memory rows that reached a reset."""
    done_t = torch.as_tensor(done, device=memory_after_step.device, dtype=torch.bool)
    if done_t.ndim != 1 or done_t.shape[0] != memory_after_step.shape[0]:
        raise ValueError("done must be one-dimensional and match temporal memory")
    return torch.where(
        done_t[:, None],
        torch.zeros_like(memory_after_step),
        memory_after_step,
    )


def _reset_associative_memory_on_done(
    memory_after_step: torch.Tensor,
    done: np.ndarray | torch.Tensor,
) -> torch.Tensor:
    """Carry active matrix memories and zero environments that reset."""
    if memory_after_step.ndim != 3:
        raise ValueError(
            "associative memory must have shape (batch, value, key)"
        )
    done_t = torch.as_tensor(
        done, device=memory_after_step.device, dtype=torch.bool
    )
    if done_t.ndim != 1 or done_t.shape[0] != memory_after_step.shape[0]:
        raise ValueError("done must be one-dimensional and match associative memory")
    return torch.where(
        done_t[:, None, None],
        torch.zeros_like(memory_after_step),
        memory_after_step,
    )


EPISODIC_SUCCESS_KEY_DIM = 64


class EpisodicSuccessBank:
    """Bounded FIFO bank of completed winning-episode play decisions.

    Entries are written only after an episode is known to be a real Ante-8
    victory.  Retrieval is allowed only in later rollout updates, so no future
    observation from the current episode can leak into behavior on that
    episode.  The ring order is irrelevant to cosine top-K retrieval.
    """

    def __init__(self, capacity: int, key_dim: int = EPISODIC_SUCCESS_KEY_DIM) -> None:
        if capacity < 1:
            raise ValueError("episodic bank capacity must be positive")
        if key_dim < 1:
            raise ValueError("episodic bank key_dim must be positive")
        self.capacity = int(capacity)
        self.key_dim = int(key_dim)
        self.keys = torch.zeros((self.capacity, self.key_dim), dtype=torch.float32)
        self.actions = torch.zeros((self.capacity,), dtype=torch.int16)
        self.values = torch.zeros((self.capacity,), dtype=torch.float32)
        self.size = 0
        self.cursor = 0
        self.write_count = 0

    def append(
        self,
        keys: torch.Tensor,
        actions: torch.Tensor,
        values: torch.Tensor,
    ) -> int:
        keys_t = torch.nan_to_num(
            torch.as_tensor(keys, dtype=torch.float32).detach().cpu(),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        ).reshape(-1, self.key_dim)
        actions_t = torch.as_tensor(actions, dtype=torch.long).detach().cpu().reshape(-1)
        values_t = torch.nan_to_num(
            torch.as_tensor(values, dtype=torch.float32).detach().cpu(),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        ).reshape(-1)
        if not (keys_t.shape[0] == actions_t.shape[0] == values_t.shape[0]):
            raise ValueError("episodic bank append tensors have different lengths")
        count = int(actions_t.shape[0])
        if count == 0:
            return 0
        if count > self.capacity:
            keep = self.capacity
            keys_t = keys_t[-keep:]
            actions_t = actions_t[-keep:]
            values_t = values_t[-keep:]
            count = keep
        slots = (self.cursor + torch.arange(count, dtype=torch.long)) % self.capacity
        self.keys[slots] = keys_t
        self.actions[slots] = actions_t.clamp(0, 636).to(torch.int16)
        self.values[slots] = values_t
        self.cursor = (self.cursor + count) % self.capacity
        self.size = min(self.capacity, self.size + count)
        self.write_count += count
        return count

    def snapshot(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.size == 0:
            return (
                torch.empty((0, self.key_dim), dtype=torch.float32, device=device),
                torch.empty((0,), dtype=torch.int16, device=device),
                torch.empty((0,), dtype=torch.float32, device=device),
            )
        return (
            self.keys[: self.size].to(device),
            self.actions[: self.size].to(device),
            self.values[: self.size].to(device),
        )

    def payload(self) -> dict[str, Any]:
        return {
            "capacity": self.capacity,
            "key_dim": self.key_dim,
            "size": self.size,
            "cursor": self.cursor,
            "write_count": self.write_count,
            "keys": self.keys.clone(),
            "actions": self.actions.clone(),
            "values": self.values.clone(),
        }

    def load_payload(self, payload: dict[str, Any] | None) -> None:
        if not payload:
            return
        keys = torch.as_tensor(payload["keys"], dtype=torch.float32).cpu()
        actions = torch.as_tensor(payload["actions"], dtype=torch.int16).cpu()
        values = torch.as_tensor(payload["values"], dtype=torch.float32).cpu()
        if keys.shape != self.keys.shape or actions.shape != self.actions.shape or values.shape != self.values.shape:
            raise ValueError("episodic bank checkpoint shape does not match configuration")
        self.keys.copy_(keys)
        self.actions.copy_(actions)
        self.values.copy_(values)
        self.size = int(payload.get("size", 0))
        self.cursor = int(payload.get("cursor", 0))
        self.write_count = int(payload.get("write_count", self.size))
        if not (0 <= self.size <= self.capacity and 0 <= self.cursor < self.capacity):
            raise ValueError("episodic bank checkpoint cursor/size invalid")


def append_won_episodes_to_bank(buf: RolloutBuffer, bank: EpisodicSuccessBank) -> int:
    """Append only play actions from episodes whose real-win labels are complete."""
    if buf.episodic_key.shape[-1] != bank.key_dim:
        raise ValueError("rollout buffer has no episodic keys")
    mask = (
        buf.ep_won_step
        & (buf.actions >= 0)
        & (buf.actions < NUM_SUBSETS)
    )
    if not bool(mask.any()):
        return 0
    t_idx, n_idx = torch.nonzero(mask, as_tuple=True)
    keys = buf.episodic_key[t_idx, n_idx]
    actions = buf.actions[t_idx, n_idx]
    values = torch.ones((actions.shape[0],), dtype=torch.float32)
    return bank.append(keys, actions, values)


def episodic_bank_extra(bank: EpisodicSuccessBank | None) -> dict[str, Any]:
    return {} if bank is None else {"episodic_success_bank": bank.payload()}


class RolloutBuffer:
    """Host-pinned rollout storage for `(T, N)` trajectories."""

    def __init__(
        self,
        t_steps: int,
        n_envs: int,
        *,
        pin_memory: bool = False,
        temporal_memory_dim: int = 0,
        selective_ssm_memory_dim: int = 0,
        associative_delta_memory_dim: int = 0,
        temporal_cpc_latent_dim: int = 0,
        local_trajectory_latent_dim: int = 0,
        episodic_memory_dim: int = 0,
        episodic_memory_top_k: int = 0,
        logged_q_lambda_dim: int = 0,
    ) -> None:
        self.t_steps = t_steps
        self.n_envs = n_envs
        self.temporal_memory_dim = int(temporal_memory_dim)
        if self.temporal_memory_dim < 0:
            raise ValueError("temporal_memory_dim must be non-negative")
        self.selective_ssm_memory_dim = int(selective_ssm_memory_dim)
        if self.selective_ssm_memory_dim < 0:
            raise ValueError("selective_ssm_memory_dim must be non-negative")
        if self.temporal_memory_dim > 0 and self.selective_ssm_memory_dim > 0:
            raise ValueError(
                "temporal_memory_dim and selective_ssm_memory_dim are mutually exclusive"
            )
        self.associative_delta_memory_dim = int(
            associative_delta_memory_dim
        )
        if self.associative_delta_memory_dim < 0:
            raise ValueError(
                "associative_delta_memory_dim must be non-negative"
            )
        if self.associative_delta_memory_dim > 0 and (
            self.temporal_memory_dim > 0
            or self.selective_ssm_memory_dim > 0
        ):
            raise ValueError(
                "associative_delta_memory_dim is mutually exclusive with "
                "temporal_memory_dim and selective_ssm_memory_dim"
            )
        self.temporal_cpc_latent_dim = int(temporal_cpc_latent_dim)
        if self.temporal_cpc_latent_dim < 0:
            raise ValueError("temporal_cpc_latent_dim must be non-negative")
        self.local_trajectory_latent_dim = int(local_trajectory_latent_dim)
        if self.local_trajectory_latent_dim < 0:
            raise ValueError(
                "local_trajectory_latent_dim must be non-negative"
            )
        self.episodic_memory_dim = int(episodic_memory_dim)
        self.episodic_memory_top_k = int(episodic_memory_top_k)
        if self.episodic_memory_dim < 0:
            raise ValueError("episodic_memory_dim must be non-negative")
        if self.episodic_memory_top_k < 0:
            raise ValueError("episodic_memory_top_k must be non-negative")
        if (self.episodic_memory_dim > 0) != (self.episodic_memory_top_k > 0):
            raise ValueError(
                "episodic_memory_dim and episodic_memory_top_k must be both zero or positive"
            )
        self.logged_q_lambda_dim = int(logged_q_lambda_dim)
        if self.logged_q_lambda_dim < 0:
            raise ValueError("logged_q_lambda_dim must be non-negative")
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
        # Pre-step temporal memory consumed by the actor for each decision.
        # The model deterministically advances this state in the same
        # microbatch, so PPO minibatching never replays a whole episode.
        self.temporal_memory = torch.zeros(
            (t_steps, n_envs, self.temporal_memory_dim), dtype=torch.float32, **kw
        )
        self.selective_ssm_memory = torch.zeros(
            (t_steps, n_envs, self.selective_ssm_memory_dim),
            dtype=torch.float32,
            **kw,
        )
        self.associative_delta_memory = torch.zeros(
            (
                t_steps,
                n_envs,
                self.associative_delta_memory_dim,
                2 * self.associative_delta_memory_dim,
            ),
            dtype=torch.float32,
            **kw,
        )
        self.temporal_cpc_latent = torch.zeros(
            (t_steps, n_envs, self.temporal_cpc_latent_dim),
            dtype=torch.float32,
            **kw,
        )
        self.local_trajectory_latent = torch.zeros(
            (t_steps, n_envs, self.local_trajectory_latent_dim),
            dtype=torch.float32,
            **kw,
        )
        # Behavior option carried within an episode.  Selection is stochastic
        # during rollout; PPO replays the same selected option with force_id so
        # the action importance ratio is evaluated under the same policy.
        self.option_id = torch.zeros((t_steps, n_envs), dtype=torch.int64, **kw)
        self.option_eligible = torch.zeros(
            (t_steps, n_envs), dtype=torch.bool, **kw
        )
        self.option_selected = torch.zeros(
            (t_steps, n_envs), dtype=torch.bool, **kw
        )
        self.option_terminated = torch.zeros(
            (t_steps, n_envs), dtype=torch.bool, **kw
        )
        self.option_router_log_probs = torch.zeros(
            (t_steps, n_envs), dtype=torch.float32, **kw
        )
        self.episodic_key = torch.zeros(
            (t_steps, n_envs, self.episodic_memory_dim),
            dtype=torch.float32,
            **kw,
        )
        self.episodic_action_ids = torch.zeros(
            (t_steps, n_envs, self.episodic_memory_top_k),
            dtype=torch.int16,
            **kw,
        )
        self.episodic_weights = torch.zeros(
            (t_steps, n_envs, self.episodic_memory_top_k),
            dtype=torch.float32,
            **kw,
        )
        self.episodic_values = torch.zeros(
            (t_steps, n_envs, self.episodic_memory_top_k),
            dtype=torch.float32,
            **kw,
        )
        self.episodic_max_sim = torch.zeros(
            (t_steps, n_envs), dtype=torch.float32, **kw
        )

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
        self.successor_target = torch.zeros(
            (t_steps, n_envs, 8), dtype=torch.float32, **kw
        )
        self.successor_mask = torch.zeros(
            (t_steps, n_envs), dtype=torch.bool, **kw
        )
        # One-step public transition targets for the play-only world model.
        # ``world_model_valid`` is filled online during collection and excludes
        # terminal steps and non-done practice-snapshot rewrites.
        self.world_model_target = torch.zeros(
            (t_steps, n_envs, 12), dtype=torch.float32, **kw
        )
        self.world_model_mask = torch.zeros(
            (t_steps, n_envs), dtype=torch.bool, **kw
        )
        self.world_model_valid = torch.zeros(
            (t_steps, n_envs), dtype=torch.bool, **kw
        )
        # Completed rollout-local segments used by the RUDDER contribution
        # adapter.  These host columns hold no observations or private state.
        self.rudder_return_target = torch.zeros(
            (t_steps, n_envs), dtype=torch.float32, **kw
        )
        self.rudder_return_mask = torch.zeros(
            (t_steps, n_envs), dtype=torch.bool, **kw
        )
        self.rudder_centered_contribution = torch.zeros(
            (t_steps, n_envs), dtype=torch.float32, **kw
        )
        # Behavior snapshot values for clipped logged-action Q(lambda).  The
        # target Q/V columns are produced by the model's Polyak target copies;
        # they are detached before PPO target construction.
        self.logged_q_lambda_target_value = torch.zeros(
            (t_steps, n_envs), dtype=torch.float32, **kw
        )
        self.logged_q_lambda_target_v = torch.zeros(
            (t_steps, n_envs), dtype=torch.float32, **kw
        )
        # [v3 · 金钱规划] 12 步后的钱（dollars/25），给 aux 头第 3 个输出用（复用 fut_mask）
        self.money_target = torch.zeros((t_steps, n_envs), dtype=torch.float32, **kw)
        # [v3.1 · 自模仿 SIL] 这一步属于「最终赢了的那一局」吗（用于回放自己的成功）
        self.ep_won_step = torch.zeros((t_steps, n_envs), dtype=torch.bool, **kw)
        # [v3.1 · 长视野辅助头] 本局最终底注/8（广播到该局每一步）+ 有效掩码
        self.ante_target = torch.zeros((t_steps, n_envs), dtype=torch.float32, **kw)
        self.ante_mask = torch.zeros((t_steps, n_envs), dtype=torch.bool, **kw)
        # [v4·无尽价值] 0=清Ante9, 1=清Ante10, 2=额外底注/2,
        # 3=胜后轮数/6, 4=胜后最大分数比/2
        self.endless_target = torch.zeros((t_steps, n_envs, 5), dtype=torch.float32, **kw)
        self.endless_mask = torch.zeros((t_steps, n_envs), dtype=torch.bool, **kw)
        # Completed *real* episode final ante, broadcast to every step in it.
        # Practice/reroll snapshots remain masked during rollout collection.
        self.hindsight_final_ante = torch.zeros(
            (t_steps, n_envs), dtype=torch.float32, **kw
        )
        self.hindsight_mask = torch.zeros(
            (t_steps, n_envs), dtype=torch.bool, **kw
        )
        # [v3.1 · 第 9 次修订] 这一步的动作是「强制探索」注入的吗（反事实 BC 用）
        self.forced = torch.zeros((t_steps, n_envs), dtype=torch.bool, **kw)
        # [v3.3 · 老师蒸馏 DAgger] 这一步的动作是**老师**代选的（该 env 由老师驱动）
        self.teacher_env = torch.zeros((t_steps, n_envs), dtype=torch.bool, **kw)


def build_local_trajectory_windows(
    buf: Any,
    indices: torch.Tensor,
    *,
    history_len: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Gather detached public history windows for arbitrary PPO samples.

    ``indices`` are time-major flat indices into ``RolloutBuffer``.  A prior
    token is valid only when every transition between it and the current
    decision is a real non-terminal action transition.  ``world_model_valid``
    also marks reroll-practice snapshot rewrites as boundaries, preventing
    unrelated restored states from leaking into the local trajectory.
    """
    if history_len <= 0:
        raise ValueError("local trajectory history_len must be positive")
    if buf.local_trajectory_latent_dim <= 0:
        raise ValueError("rollout buffer has no local trajectory latents")
    idx = indices.to(device="cpu", dtype=torch.long).reshape(-1)
    n_envs = int(buf.n_envs)
    t_idx = torch.div(idx, n_envs, rounding_mode="floor")
    n_idx = idx.remainder(n_envs)
    b = int(idx.numel())
    d_model = int(buf.local_trajectory_latent_dim)

    prev_cls = torch.zeros(
        (b, history_len, d_model), dtype=torch.float32
    )
    prev_actions = torch.zeros((b, history_len), dtype=torch.long)
    prev_rewards = torch.zeros((b, history_len), dtype=torch.float32)
    prev_phases = torch.zeros((b, history_len), dtype=torch.long)
    prev_valid = torch.zeros((b, history_len), dtype=torch.bool)

    for pos in range(history_len):
        step_back = history_len - pos
        src_t = t_idx - step_back
        safe_t = src_t.clamp_min(0)
        valid = src_t >= 0
        for gap in range(step_back):
            boundary_t = (t_idx - (gap + 1)).clamp_min(0)
            valid = valid & buf.world_model_valid[boundary_t, n_idx]
        valid = valid & (src_t < int(buf.t_steps))

        prev_cls[:, pos] = buf.local_trajectory_latent[safe_t, n_idx]
        prev_actions[:, pos] = torch.where(
            valid, buf.actions[safe_t, n_idx], torch.zeros_like(prev_actions[:, pos])
        )
        prev_rewards[:, pos] = torch.where(
            valid, buf.rewards[safe_t, n_idx], torch.zeros_like(prev_rewards[:, pos])
        )
        phase_onehot = buf.global_feats[safe_t, n_idx, :7]
        phase_route = BalatroEntityNet._phase_action_route(phase_onehot)
        prev_phases[:, pos] = torch.where(
            valid, phase_route, torch.full_like(phase_route, -1)
        )
        prev_valid[:, pos] = valid

    return {
        "local_trajectory_prev_cls": prev_cls.to(device, non_blocking=True),
        "local_trajectory_prev_actions": prev_actions.to(device, non_blocking=True),
        "local_trajectory_prev_rewards": prev_rewards.to(device, non_blocking=True),
        "local_trajectory_prev_phases": prev_phases.to(device, non_blocking=True),
        "local_trajectory_prev_valid": prev_valid.to(device, non_blocking=True),
    }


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


SUCCESSOR_FEATURE_NAMES: tuple[str, ...] = (
    "future_return_div10",
    "window_reward_sum_div5",
    "future_dollars_div25",
    "future_ante_div8",
    "future_blind_progress",
    "future_remaining_chips_log",
    "future_hands_left",
    "future_discards_left",
)


def build_successor_targets(
    returns: torch.Tensor,
    rewards: torch.Tensor,
    global_feats: torch.Tensor,
    dones: torch.Tensor,
    horizon: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build K=8 public horizon targets aligned with future-readout masks."""
    if horizon < 1:
        raise ValueError("successor horizon must be positive")
    if (
        returns.ndim != 2
        or rewards.shape != returns.shape
        or dones.shape != returns.shape
    ):
        raise ValueError("returns/rewards/dones must share shape (T, N)")
    if global_feats.ndim != 3 or global_feats.shape[:2] != returns.shape:
        raise ValueError("global_feats must have shape (T, N, D_GLOBAL)")
    t_steps, n_envs = returns.shape
    target = torch.zeros(
        (t_steps, n_envs, len(SUCCESSOR_FEATURE_NAMES)),
        dtype=torch.float32,
        device=global_feats.device,
    )
    mask = torch.zeros(
        (t_steps, n_envs), dtype=torch.bool, device=global_feats.device
    )
    if t_steps <= horizon:
        return target, mask
    window = t_steps - horizon
    done_window = torch.zeros(
        (window, n_envs), dtype=torch.bool, device=global_feats.device
    )
    for k in range(horizon):
        done_window |= dones[k : k + window].to(
            device=global_feats.device, dtype=torch.bool
        )
    reward_sum = torch.zeros(
        (window, n_envs), dtype=torch.float32, device=global_feats.device
    )
    for k in range(horizon):
        reward_sum += torch.nan_to_num(
            rewards[k : k + window].to(
                device=global_feats.device, dtype=torch.float32
            ),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
    future_returns = torch.nan_to_num(
        returns[horizon : horizon + window].to(
            device=global_feats.device, dtype=torch.float32
        ),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    future_global = torch.nan_to_num(
        global_feats[horizon : horizon + window].float(),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    values = torch.stack(
        (
            future_returns / 10.0,
            reward_sum / 5.0,
            future_global[:, :, 28],
            future_global[:, :, 8],
            future_global[:, :, 16],
            future_global[:, :, 17],
            future_global[:, :, 18],
            future_global[:, :, 19],
        ),
        dim=-1,
    )
    valid = ~done_window
    target[:window] = values * valid.unsqueeze(-1).to(values.dtype)
    mask[:window] = valid
    return target, mask


PUBLIC_WORLD_MODEL_FEATURE_NAMES: tuple[str, ...] = (
    "ante_delta",
    "chips_log_delta",
    "blind_progress_delta",
    "remaining_chips_log_delta",
    "hands_left_delta",
    "discards_left_delta",
    "hand_size_delta",
    "joker_count_delta",
    "consumable_count_delta",
    "dollars_symlog_delta",
    "dollars_linear_delta",
    "growth_phi_delta",
)
PUBLIC_WORLD_MODEL_GLOBAL_INDICES: tuple[int, ...] = (
    8,
    15,
    16,
    17,
    18,
    19,
    22,
    23,
    25,
    27,
    28,
    301,
)
HINDSIGHT_GOAL_VALUES: tuple[float, ...] = (8.0, 9.0, 10.0)


def build_hindsight_goal_targets(
    final_ante: torch.Tensor, valid: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build binary goal-reach labels for Ante 8/9/10 hindsight relabeling.

    ``final_ante`` and ``valid`` are per-decision values broadcast from a
    completed real episode.  Practice snapshots are excluded by ``valid`` in
    the rollout collector.  Non-finite labels are masked and zeroed.
    """
    if final_ante.shape != valid.shape:
        raise ValueError("final_ante and valid must have the same shape")
    ante = torch.nan_to_num(
        final_ante.float(), nan=0.0, posinf=0.0, neginf=0.0
    )
    usable = valid.bool() & torch.isfinite(final_ante.float())
    goals = torch.tensor(
        HINDSIGHT_GOAL_VALUES,
        device=final_ante.device,
        dtype=torch.float32,
    )
    labels = (ante.unsqueeze(-1) >= goals).float()
    labels = labels * usable.unsqueeze(-1).float()
    return labels, usable


def build_world_model_targets(
    global_feats: torch.Tensor,
    dones: torch.Tensor,
    transition_valid: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build one-step public-state deltas from consecutive rollout states.

    For transition ``t -> t+1``, a label is valid only when the action did not
    terminate the episode and the environment was not rewritten to a practice
    snapshot.  The final rollout row has no stored successor and stays masked.
    """
    if global_feats.ndim != 3:
        raise ValueError("global_feats must have shape (T, N, D_GLOBAL)")
    t_steps, n_envs, _ = global_feats.shape
    if dones.shape != (t_steps, n_envs) or transition_valid.shape != (
        t_steps,
        n_envs,
    ):
        raise ValueError("dones and transition_valid must match (T, N)")
    target = torch.zeros(
        (t_steps, n_envs, len(PUBLIC_WORLD_MODEL_GLOBAL_INDICES)),
        dtype=torch.float32,
        device=global_feats.device,
    )
    mask = torch.zeros(
        (t_steps, n_envs), dtype=torch.bool, device=global_feats.device
    )
    if t_steps <= 1:
        return target, mask

    clean = torch.nan_to_num(
        global_feats.float(), nan=0.0, posinf=0.0, neginf=0.0
    )
    indices = torch.tensor(
        PUBLIC_WORLD_MODEL_GLOBAL_INDICES,
        dtype=torch.long,
        device=global_feats.device,
    )
    current = clean[:-1].index_select(-1, indices)
    following = clean[1:].index_select(-1, indices)
    delta = (following - current).clamp(-4.0, 4.0)
    valid = (
        transition_valid[:-1].to(device=global_feats.device, dtype=torch.bool)
        & ~dones[:-1].to(device=global_feats.device, dtype=torch.bool)
    )
    target[:-1] = delta * valid.unsqueeze(-1).to(delta.dtype)
    mask[:-1] = valid
    return target, mask


def build_inverse_dynamics_transition_inputs(
    latents: torch.Tensor,
    dones: torch.Tensor,
    transition_valid: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Align public CLS latents with the immediate non-terminal successor.

    The inverse-dynamics target is the selected play action that produced
    ``t -> t+1``.  ``transition_valid`` is the online mask also used by the
    public world model; it excludes terminal transitions and practice-snapshot
    rewrites before the next row is stored.  The final rollout row has no
    successor and is always masked.
    """
    if latents.ndim != 3:
        raise ValueError("inverse-dynamics latents must have shape (T, N, D)")
    t_steps, n_envs, latent_dim = latents.shape
    if dones.shape != (t_steps, n_envs) or transition_valid.shape != (
        t_steps,
        n_envs,
    ):
        raise ValueError("dones and transition_valid must match (T, N)")
    successor = torch.zeros(
        (t_steps, n_envs, latent_dim),
        dtype=torch.float32,
        device=latents.device,
    )
    mask = torch.zeros(
        (t_steps, n_envs), dtype=torch.bool, device=latents.device
    )
    if latent_dim <= 0 or t_steps <= 1:
        return successor, mask
    clean = torch.nan_to_num(
        latents.float(), nan=0.0, posinf=0.0, neginf=0.0
    )
    valid = (
        transition_valid[:-1].to(device=latents.device, dtype=torch.bool)
        & ~dones[:-1].to(device=latents.device, dtype=torch.bool)
    )
    successor[:-1] = clean[1:] * valid.unsqueeze(-1).to(clean.dtype)
    mask[:-1] = valid
    return successor, mask


def build_logged_q_lambda_targets(
    buf: RolloutBuffer,
    cfg: TrainConfig,
    current_log_probs: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Build clipped logged-action Q(lambda) SARSA targets.

    This is deliberately the conservative logged-action Q(lambda) version,
    not a max-Retrace operator.  For a behavior snapshot target ``Q_t`` and
    ``V_t`` the reverse recursion is

        ratio_t = clamp(exp(logpi(a_t|s_t) - logmu(a_t|s_t)), 0, ratio_clip)
        c_t     = trace_lambda * ratio_t          (play actions only)
        F_t     = reward_t + gamma*(1-done_t)*V_{t+1} - Q_t
                  + gamma*(1-done_t)*c_t*F_{t+1}
        target_t = clamp(Q_t + F_t, -target_clip, +target_clip)

    The synchronous launcher calls this before any PPO update, where the
    behavior policy and current pre-update policy are the same snapshot, so
    ``ratio_t == 1``.  The optional log-prob arguments keep the clamp explicit
    and testable for future off-policy use.  The Q/V bootstrap columns are
    themselves Polyak target-head outputs, not online values.
    """
    if cfg.logged_q_lambda_dim <= 0:
        raise ValueError("logged Q(lambda) target builder requires dim > 0")
    rewards = buf.rewards.to(dtype=torch.float32)
    dones = buf.dones.to(dtype=torch.bool)
    actions = buf.actions.to(dtype=torch.long)
    masks = buf.action_mask.to(dtype=torch.bool)
    target_q = torch.nan_to_num(
        buf.logged_q_lambda_target_value.to(dtype=torch.float32),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    target_v = torch.nan_to_num(
        buf.logged_q_lambda_target_v.to(dtype=torch.float32),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    if (rewards.shape != dones.shape) or (rewards.shape != target_q.shape):
        raise ValueError("logged Q(lambda) buffer tensors must share (T, N)")
    t_steps, n_envs = rewards.shape
    if masks.shape[:2] != (t_steps, n_envs):
        raise ValueError("logged Q(lambda) action mask shape mismatch")
    safe_act = actions.clamp(0, 636)
    legal_selected = masks.gather(
        -1, safe_act.unsqueeze(-1)
    ).squeeze(-1)
    valid_play = (actions >= 0) & (actions < 637) & legal_selected

    if current_log_probs is None:
        ratio = torch.ones_like(target_q)
    else:
        cur = current_log_probs.to(dtype=torch.float32)
        if cur.shape != target_q.shape:
            raise ValueError("logged Q(lambda) current log-probs shape mismatch")
        ratio = torch.exp(
            (cur - buf.log_probs.to(dtype=torch.float32)).clamp(-20.0, 20.0)
        )
    ratio = torch.nan_to_num(
        ratio, nan=0.0, posinf=float(cfg.logged_q_lambda_ratio_clip), neginf=0.0
    )
    ratio_capped = ratio.clamp(0.0, float(cfg.logged_q_lambda_ratio_clip))
    ratio_clipped = (ratio > float(cfg.logged_q_lambda_ratio_clip)).float()
    trace_coef = float(cfg.logged_q_lambda_trace) * ratio_capped
    trace_coef = torch.where(
        valid_play, trace_coef, torch.zeros_like(trace_coef)
    )

    gamma = float(cfg.gamma)
    target_clip = float(cfg.logged_q_lambda_target_clip)
    targets = torch.zeros_like(target_q)
    valid_target = torch.zeros_like(target_q, dtype=torch.bool)
    clip_hits = torch.zeros_like(target_q)
    tail_next = torch.zeros_like(target_q)

    for t in range(t_steps - 1, -1, -1):
        done_t = dones[t]
        has_stored_successor = t < (t_steps - 1)
        if not has_stored_successor and not bool(done_t.all()):
            # A rollout boundary with non-terminal envs has no stored V(s_T).
            # Leave the terminal row masked and cut the trace at the boundary.
            tail = torch.where(
                done_t,
                rewards[t] - target_q[t],
                torch.zeros_like(target_q[t]),
            )
            raw = target_q[t] + tail
            row_valid = valid_play[t] & done_t
        else:
            v_next = torch.zeros_like(target_v[t])
            if has_stored_successor:
                v_next = torch.where(
                    done_t,
                    torch.zeros_like(target_v[t]),
                    target_v[t + 1],
                )
            continuation = (~done_t).to(dtype=torch.float32)
            residual = rewards[t] + gamma * continuation * v_next - target_q[t]
            tail = residual + gamma * continuation * trace_coef[t] * tail_next
            raw = target_q[t] + tail
            row_valid = valid_play[t] & torch.isfinite(raw)
        targets[t] = torch.where(
            row_valid,
            raw.clamp(-target_clip, target_clip),
            torch.zeros_like(raw),
        )
        valid_target[t] = row_valid
        clip_hits[t] = (
            row_valid & (raw.abs() > target_clip)
        ).to(dtype=torch.float32)
        tail_next = tail

    count = int(valid_target.sum().item())
    denom = max(count, 1)
    finite_targets = targets[valid_target]
    target_mean = float(finite_targets.mean().item()) if count else 0.0
    target_std = (
        float(finite_targets.std(unbiased=False).item()) if count > 1 else 0.0
    )
    info = {
        "ratio_mean": float(ratio[valid_play].mean().item())
        if bool(valid_play.any()) else 0.0,
        "ratio_clipped_fraction": float(
            (ratio_clipped * valid_play.float()).sum().item() / max(int(valid_play.sum().item()), 1)
        ),
        "target_clip_fraction": float(clip_hits.sum().item() / denom),
        "target_valid_fraction": float(valid_target.float().mean().item()),
        "target_mean": target_mean,
        "target_std": target_std,
    }
    return targets, valid_target, info


def build_rudder_credit_targets(
    rewards: torch.Tensor,
    dones: torch.Tensor,
    transition_valid: torch.Tensor,
    target_clip: float = 20.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build completed rollout-local episode-segment RUDDER targets.

    The implementation is intentionally limited to segments that both start and
    finish inside one rollout buffer.  A non-terminal invalid transition (a
    practice snapshot restore or other synthetic rewrite) discards the pending
    segment, while a real ``done`` completes it.  Every live position in a
    completed segment receives that segment's total raw reward as the prefix
    return-prediction target.
    """
    if rewards.ndim != 2 or tuple(dones.shape) != tuple(rewards.shape):
        raise ValueError("RUDDER rewards/dones must share shape (T,N)")
    if tuple(transition_valid.shape) != tuple(rewards.shape):
        raise ValueError("RUDDER transition_valid must have shape (T,N)")
    t_steps, n_envs = rewards.shape
    rew = torch.nan_to_num(
        rewards.detach().float().cpu(), nan=0.0, posinf=0.0, neginf=0.0
    )
    done_b = dones.detach().to(dtype=torch.bool).cpu()
    valid_b = transition_valid.detach().to(dtype=torch.bool).cpu()
    targets = torch.zeros((t_steps, n_envs), dtype=torch.float32)
    mask = torch.zeros((t_steps, n_envs), dtype=torch.bool)
    starts = torch.zeros((t_steps, n_envs), dtype=torch.bool)
    seg_ids = torch.zeros((t_steps, n_envs), dtype=torch.long)
    next_seg_id = 0
    cap = float(target_clip)
    if not np.isfinite(cap) or cap <= 0.0:
        raise ValueError("RUDDER target_clip must be finite and positive")

    for n in range(n_envs):
        pending_positions: list[int] = []
        pending_return = 0.0
        for t in range(t_steps):
            new_segment = (
                t == 0
                or bool(done_b[t - 1, n])
                or not bool(valid_b[t - 1, n])
            )
            if new_segment:
                starts[t, n] = True
                pending_positions = []
                pending_return = 0.0

            done_t = bool(done_b[t, n])
            valid_t = bool(valid_b[t, n])
            if done_t or valid_t:
                pending_positions.append(t)
                pending_return += float(rew[t, n].item())

            if not done_t and not valid_t:
                # Synthetic/snapshot boundary: no completed real segment.
                pending_positions = []
                pending_return = 0.0
                continue

            if done_t and pending_positions:
                segment_return = max(-cap, min(cap, pending_return))
                for pos in pending_positions:
                    targets[pos, n] = float(segment_return)
                    mask[pos, n] = True
                    seg_ids[pos, n] = next_seg_id
                next_seg_id += 1
                pending_positions = []
                pending_return = 0.0

    return targets, mask, starts, seg_ids


def prepare_rudder_credit_rewards(
    model: Any,
    buf: RolloutBuffer,
    cfg: Any,
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Populate RUDDER targets and return reward-reweighted GAE inputs."""
    target, mask, starts, seg_ids = build_rudder_credit_targets(
        buf.rewards,
        buf.dones,
        buf.world_model_valid,
        target_clip=float(cfg.rudder_credit_target_clip),
    )
    buf.rudder_return_target.copy_(target)
    buf.rudder_return_mask.copy_(mask)
    buf.rudder_centered_contribution.zero_()
    raw_rewards = torch.nan_to_num(
        buf.rewards.float(), nan=0.0, posinf=0.0, neginf=0.0
    )
    if not bool(mask.any()):
        return raw_rewards, {
            "alpha": 0.0,
            "return_loss": 0.0,
            "contribution_abs": 0.0,
            "segment_count": 0.0,
            "valid_fraction": 0.0,
        }

    raw_model = _unwrap_model(model)
    with torch.no_grad():
        _, centered, return_loss = raw_model.rudder_credit_sequence(
            buf.global_feats.to(device),
            buf.actions.to(device),
            target.to(device),
            mask.to(device),
            starts.to(device),
            seg_ids.to(device),
        )
        alpha = torch.tanh(raw_model.rudder_credit_alpha.detach().float())
        centered_cpu = centered.detach().float().cpu() * mask.float()
        if float(alpha.item()) == 0.0:
            reweighted = raw_rewards.clone()
        else:
            reweighted = torch.nan_to_num(
                raw_rewards + float(alpha.item()) * centered_cpu,
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
        buf.rudder_centered_contribution.copy_(centered_cpu)
        info = {
            "alpha": float(alpha.item()),
            "return_loss": float(return_loss.item()),
            "contribution_abs": float(centered_cpu[mask].abs().mean().item()),
            "segment_count": float((mask & starts).sum().item()),
            "valid_fraction": float(mask.float().mean().item()),
        }
    return reweighted, info


def build_temporal_cpc_targets(
    latents: torch.Tensor,
    dones: torch.Tensor,
    horizon: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Align public CLS latents with the state H steps later, inside episodes."""
    if horizon < 1:
        raise ValueError("temporal CPC horizon must be positive")
    if latents.ndim != 3:
        raise ValueError("temporal CPC latents must have shape (T, N, D)")
    if dones.shape != latents.shape[:2]:
        raise ValueError("temporal CPC dones must have shape (T, N)")
    t_steps, n_envs, latent_dim = latents.shape
    target = torch.zeros(
        (t_steps, n_envs, latent_dim),
        dtype=torch.float32,
        device=latents.device,
    )
    mask = torch.zeros(
        (t_steps, n_envs), dtype=torch.bool, device=latents.device
    )
    if latent_dim <= 0 or t_steps <= horizon:
        return target, mask
    window = t_steps - horizon
    done_window = torch.zeros(
        (window, n_envs), dtype=torch.bool, device=latents.device
    )
    for k in range(horizon):
        done_window |= dones[k : k + window].to(
            device=latents.device, dtype=torch.bool
        )
    future = torch.nan_to_num(
        latents[horizon : horizon + window].to(
            device=latents.device, dtype=torch.float32
        ),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    valid = ~done_window
    target[:window] = future * valid.unsqueeze(-1).to(future.dtype)
    mask[:window] = valid
    return target, mask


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
    flat_temporal_mem = (
        buf.temporal_memory.reshape(total_b, cfg.temporal_memory_dim)
        if cfg.temporal_memory_dim > 0
        else None
    )
    flat_selective_ssm = (
        buf.selective_ssm_memory.reshape(total_b, cfg.selective_ssm_memory_dim)
        if cfg.selective_ssm_memory_dim > 0
        else None
    )
    flat_associative = (
        buf.associative_delta_memory.reshape(
            total_b,
            cfg.associative_delta_memory_dim,
            2 * cfg.associative_delta_memory_dim,
        )
        if cfg.associative_delta_memory_dim > 0
        else None
    )
    flat_option_id = buf.option_id.reshape(total_b)
    flat_option_eligible = buf.option_eligible.reshape(total_b)
    flat_option_selected = buf.option_selected.reshape(total_b)
    flat_option_terminated = buf.option_terminated.reshape(total_b)
    flat_option_old_lp = buf.option_router_log_probs.reshape(total_b)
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
    flat_endless_t = buf.endless_target.reshape(total_b, 5)
    flat_endless_m = buf.endless_mask.reshape(total_b)
    flat_hindsight_ante = buf.hindsight_final_ante.reshape(total_b)
    flat_hindsight_mask = buf.hindsight_mask.reshape(total_b)
    # [v2] future-readout 目标（12 步后的 returns）
    flat_fut_t = buf.fut_target.reshape(total_b)
    flat_fut_m = buf.fut_mask.reshape(total_b)
    flat_succ_t = buf.successor_target.reshape(total_b, -1)
    flat_succ_m = buf.successor_mask.reshape(total_b)
    flat_world_t = buf.world_model_target.reshape(total_b, -1)
    flat_world_m = buf.world_model_mask.reshape(total_b)
    if cfg.episodic_success_memory:
        flat_episodic_action_ids = buf.episodic_action_ids.reshape(
            total_b, buf.episodic_memory_top_k
        )
        flat_episodic_weights = buf.episodic_weights.reshape(
            total_b, buf.episodic_memory_top_k
        )
        flat_episodic_values = buf.episodic_values.reshape(
            total_b, buf.episodic_memory_top_k
        )
        flat_episodic_max_sim = buf.episodic_max_sim.reshape(total_b)
    else:
        flat_episodic_action_ids = None
        flat_episodic_weights = None
        flat_episodic_values = None
        flat_episodic_max_sim = None
    if cfg.temporal_cpc_dim > 0:
        cpc_target_buf, cpc_mask_buf = build_temporal_cpc_targets(
            buf.temporal_cpc_latent,
            buf.dones,
            cfg.temporal_cpc_horizon,
        )
        cpc_latent_width = int(buf.temporal_cpc_latent.shape[-1])
        flat_cpc_cur = buf.temporal_cpc_latent.reshape(
            total_b, cpc_latent_width
        )
        flat_cpc_target = cpc_target_buf.reshape(total_b, cpc_latent_width)
        flat_cpc_mask = cpc_mask_buf.reshape(total_b)
    else:
        flat_cpc_cur = None
        flat_cpc_target = None
        flat_cpc_mask = None
    if cfg.inverse_dynamics_dim > 0:
        inv_next_buf, inv_mask_buf = build_inverse_dynamics_transition_inputs(
            buf.temporal_cpc_latent,
            buf.dones,
            buf.world_model_valid,
        )
        inv_latent_width = int(buf.temporal_cpc_latent.shape[-1])
        flat_inv_cur = buf.temporal_cpc_latent.reshape(
            total_b, inv_latent_width
        )
        flat_inv_next = inv_next_buf.reshape(total_b, inv_latent_width)
        flat_inv_mask = inv_mask_buf.reshape(total_b)
    else:
        flat_inv_cur = None
        flat_inv_next = None
        flat_inv_mask = None
    if cfg.logged_q_lambda_dim > 0:
        q_target_buf, q_target_mask_buf, q_target_info = (
            build_logged_q_lambda_targets(buf, cfg)
        )
        flat_logged_q_target = q_target_buf.reshape(total_b)
        flat_logged_q_mask = q_target_mask_buf.reshape(total_b)
    else:
        flat_logged_q_target = None
        flat_logged_q_mask = None
        q_target_info = {
            "ratio_mean": 0.0,
            "ratio_clipped_fraction": 0.0,
            "target_clip_fraction": 0.0,
            "target_valid_fraction": 0.0,
            "target_mean": 0.0,
            "target_std": 0.0,
        }
    if cfg.rudder_credit_dim > 0:
        rudder_target_cpu, rudder_mask_cpu, rudder_starts_cpu, rudder_ids_cpu = (
            build_rudder_credit_targets(
                buf.rewards,
                buf.dones,
                buf.world_model_valid,
                target_clip=float(cfg.rudder_credit_target_clip),
            )
        )
        flat_rudder_centered = buf.rudder_centered_contribution.reshape(total_b)
        flat_rudder_mask = rudder_mask_cpu.reshape(total_b)
    else:
        rudder_target_cpu = None
        rudder_mask_cpu = None
        rudder_starts_cpu = None
        rudder_ids_cpu = None
        flat_rudder_centered = None
        flat_rudder_mask = None
    flat_mon_t = buf.money_target.reshape(total_b)

    model.train()
    mb = min(cfg.minibatch_size, total_b)
    micro = min(cfg.microbatch_size, mb)
    pg_losses: list[float] = []
    v_losses: list[float] = []
    aux_losses: list[float] = []
    fut_losses: list[float] = []
    succ_losses: list[float] = []
    succ_feature_batches: list[torch.Tensor] = []
    world_losses: list[float] = []
    world_feature_batches: list[torch.Tensor] = []
    inverse_losses: list[float] = []
    inverse_accs: list[float] = []
    inverse_top5s: list[float] = []
    inverse_confidences: list[float] = []
    inverse_entropies: list[float] = []
    inverse_u_cur_norms: list[float] = []
    inverse_u_next_norms: list[float] = []
    cpc_losses: list[float] = []
    cpc_accs: list[float] = []
    cpc_pos_cos: list[float] = []
    quantile_losses: list[float] = []
    quantile_baseline_losses: list[float] = []
    quantile_cal_errors: list[float] = []
    quantile_tail_widths: list[float] = []
    logged_q_losses: list[float] = []
    logged_q_v_losses: list[float] = []
    logged_q_adv_stds: list[float] = []
    logged_q_residual_means: list[float] = []
    logged_q_residual_abs: list[float] = []
    rudder_return_losses: list[float] = []
    rudder_alpha_losses: list[float] = []
    rudder_alpha_corrs: list[float] = []
    hindsight_losses: list[float] = []
    hindsight_q_losses: list[float] = []
    hindsight_v_losses: list[float] = []
    hindsight_brier_batches: list[torch.Tensor] = []
    hindsight_adv_std_batches: list[torch.Tensor] = []
    hindsight_pos_batches: list[torch.Tensor] = []
    diffusion_refiner_losses: list[float] = []
    autoregressive_subset_losses: list[float] = []
    autoregressive_subset_size_entropies: list[float] = []
    autoregressive_subset_pointer_entropies: list[float] = []
    masked_entity_reconstruction_losses: list[float] = []
    masked_entity_reconstruction_vicreg_losses: list[float] = []
    masked_entity_reconstruction_mask_fractions: list[float] = []
    masked_entity_reconstruction_hand_losses: list[float] = []
    masked_entity_reconstruction_joker_losses: list[float] = []
    masked_entity_reconstruction_other_losses: list[float] = []
    option_router_losses: list[float] = []
    option_termination_losses: list[float] = []
    option_termination_probs: list[float] = []
    option_switch_rates: list[float] = []
    money_losses: list[float] = []
    bc_losses: list[float] = []
    ante_losses: list[float] = []
    endless_losses: list[float] = []
    sil_losses: list[float] = []
    cf_losses: list[float] = []
    ent_tac_list: list[float] = []
    ent_mac_list: list[float] = []
    kls: list[float] = []
    clip_fracs: list[float] = []
    temporal_norms: list[float] = []
    temporal_updates: list[float] = []
    temporal_saturations: list[float] = []
    temporal_retentions: list[float] = []
    selective_norms: list[float] = []
    selective_updates: list[float] = []
    selective_saturations: list[float] = []
    selective_retentions: list[float] = []
    associative_norms: list[float] = []
    associative_updates: list[float] = []
    associative_saturations: list[float] = []
    associative_retentions: list[float] = []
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
            mb_succ_sum = 0.0
            mb_world_sum = 0.0
            mb_inverse_sum = 0.0
            mb_inverse_acc_sum = 0.0
            mb_inverse_top5_sum = 0.0
            mb_inverse_conf_sum = 0.0
            mb_inverse_ent_sum = 0.0
            mb_inverse_u_cur_sum = 0.0
            mb_inverse_u_next_sum = 0.0
            mb_inverse_valid_count = 0.0
            mb_cpc_sum = 0.0
            mb_cpc_acc_sum = 0.0
            mb_cpc_pos_sum = 0.0
            mb_cpc_count = 0.0
            mb_quantile_sum = 0.0
            mb_quantile_base_sum = 0.0
            mb_quantile_cal_sum = 0.0
            mb_quantile_width_sum = 0.0
            mb_logged_q_sum = 0.0
            mb_logged_q_v_sum = 0.0
            mb_logged_q_adv_std_sum = 0.0
            mb_logged_q_res_mean_sum = 0.0
            mb_logged_q_res_abs_sum = 0.0
            mb_hindsight_sum = 0.0
            mb_hindsight_q_sum = 0.0
            mb_hindsight_v_sum = 0.0
            mb_diffusion_sum = 0.0
            mb_autoregressive_sum = 0.0
            mb_autoregressive_size_entropy_sum = 0.0
            mb_autoregressive_pointer_entropy_sum = 0.0
            mb_mera_reconstruction_sum = 0.0
            mb_mera_vicreg_sum = 0.0
            mb_mera_mask_fraction_sum = 0.0
            mb_mera_hand_loss_sum = 0.0
            mb_mera_joker_loss_sum = 0.0
            mb_mera_other_loss_sum = 0.0
            mb_option_router_sum = 0.0
            mb_option_term_sum = 0.0
            mb_option_term_prob_sum = 0.0
            mb_option_switch_sum = 0.0
            mb_money_sum = 0.0
            mb_bc_sum = 0.0
            mb_ante_sum = 0.0
            mb_endless_sum = 0.0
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
            mb_temporal_norm_sum = 0.0
            mb_temporal_update_sum = 0.0
            mb_temporal_saturation_sum = 0.0
            mb_temporal_retention_sum = 0.0
            mb_selective_norm_sum = 0.0
            mb_selective_update_sum = 0.0
            mb_selective_saturation_sum = 0.0
            mb_selective_retention_sum = 0.0
            mb_associative_norm_sum = 0.0
            mb_associative_update_sum = 0.0
            mb_associative_saturation_sum = 0.0
            mb_associative_retention_sum = 0.0
            mb_did_backward = False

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

                temporal_in = None
                temporal_next = None
                selective_in = None
                selective_next = None
                associative_in = None
                associative_next = None
                successor_pred = None
                world_model_pred = None
                inverse_action_embed = None
                logged_q_online = None
                logged_q_public_v = None
                quantile_play = None
                quantile_baseline = None
                option_router_logits = None
                option_termination_logits = None
                hindsight_goal_q = None
                hindsight_goal_v = None
                diffusion_bit_logits = None
                diffusion_bit_targets = None
                diffusion_top_indices = None
                autoregressive_subset_log_q = None
                autoregressive_subset_size_probs = None
                autoregressive_subset_pointer_entropy = None
                mera_prediction = None
                mera_target = None
                mera_mask = None
                mera_vicreg = None
                model_kwargs: dict[str, Any] = {}
                if flat_temporal_mem is not None:
                    temporal_in = flat_temporal_mem[idx].to(
                        device, non_blocking=True
                    )
                    model_kwargs["temporal_memory"] = temporal_in
                    model_kwargs["return_temporal_memory"] = True
                if flat_selective_ssm is not None:
                    selective_in = flat_selective_ssm[idx].to(
                        device, non_blocking=True
                    )
                    model_kwargs["selective_ssm_state"] = selective_in
                    model_kwargs["return_selective_ssm_state"] = True
                if flat_associative is not None:
                    associative_in = flat_associative[idx].to(
                        device, non_blocking=True
                    )
                    model_kwargs["associative_delta_memory"] = associative_in
                    model_kwargs["return_associative_delta_memory"] = True
                if cfg.successor_future_dim > 0:
                    model_kwargs["return_successor"] = True
                if cfg.public_world_model_dim > 0:
                    model_kwargs["return_world_model"] = True
                if cfg.quantile_risk_dim > 0:
                    model_kwargs["return_quantile_risk"] = True
                if cfg.option_critic_options > 0:
                    model_kwargs["option_id"] = flat_option_id[idx].to(
                        device, non_blocking=True
                    )
                    model_kwargs["option_force_id"] = True
                    model_kwargs["return_option_critic"] = True
                if cfg.inverse_dynamics_dim > 0:
                    model_kwargs["return_inverse_dynamics_action_embed"] = True
                if cfg.logged_q_lambda_dim > 0:
                    model_kwargs["return_logged_q_lambda"] = True
                if cfg.episodic_success_memory:
                    assert flat_episodic_action_ids is not None
                    assert flat_episodic_weights is not None
                    assert flat_episodic_values is not None
                    assert flat_episodic_max_sim is not None
                    model_kwargs["episodic_action_ids"] = flat_episodic_action_ids[idx].to(
                        device, non_blocking=True
                    )
                    model_kwargs["episodic_weights"] = flat_episodic_weights[idx].to(
                        device, non_blocking=True
                    )
                    model_kwargs["episodic_values"] = flat_episodic_values[idx].to(
                        device, non_blocking=True
                    )
                    model_kwargs["episodic_max_sim"] = flat_episodic_max_sim[idx].to(
                        device, non_blocking=True
                    )
                    model_kwargs["episodic_top_k"] = buf.episodic_memory_top_k
                if cfg.local_trajectory_dim > 0:
                    model_kwargs.update(
                        build_local_trajectory_windows(
                            buf,
                            idx,
                            history_len=cfg.local_trajectory_window - 1,
                            device=device,
                        )
                    )
                if cfg.hindsight_goal_dim > 0:
                    model_kwargs["return_hindsight_goal"] = True
                if cfg.diffusion_refiner_dim > 0:
                    model_kwargs["return_diffusion_refiner"] = True
                if cfg.autoregressive_subset_dim > 0:
                    model_kwargs["return_autoregressive_subset"] = True
                if cfg.masked_entity_reconstruction_dim > 0:
                    model_kwargs[
                        "return_masked_entity_reconstruction"
                    ] = True
                if model_kwargs:
                    model_out = model(
                        g, tv, tk, tc, ts, tf, pr, mk, pf, **model_kwargs
                    )
                    (
                        logits,
                        _,
                        _,
                        v_tac_logits,
                        v_mac_logits,
                        aux_logit,
                        future_corr,
                    ) = model_out[:7]
                    extra_idx = 7
                    if "return_temporal_memory" in model_kwargs:
                        temporal_next = model_out[extra_idx]
                        extra_idx += 1
                    if "return_selective_ssm_state" in model_kwargs:
                        selective_next = model_out[extra_idx]
                        extra_idx += 1
                    if "return_associative_delta_memory" in model_kwargs:
                        associative_next = model_out[extra_idx]
                        extra_idx += 1
                    if "return_successor" in model_kwargs:
                        successor_pred = model_out[extra_idx]
                        extra_idx += 1
                    if "return_world_model" in model_kwargs:
                        world_model_pred = model_out[extra_idx]
                        extra_idx += 1
                    if "return_quantile_risk" in model_kwargs:
                        quantile_play = model_out[extra_idx]
                        quantile_baseline = model_out[extra_idx + 1]
                        extra_idx += 2
                    if "return_option_critic" in model_kwargs:
                        option_router_logits = model_out[extra_idx]
                        option_termination_logits = model_out[extra_idx + 1]
                        # selected option / masks follow; force-id means they
                        # are deterministic copies of the behavior state.
                        extra_idx += 5
                    if "return_inverse_dynamics_action_embed" in model_kwargs:
                        inverse_action_embed = model_out[extra_idx]
                        extra_idx += 1
                    if "return_logged_q_lambda" in model_kwargs:
                        logged_q_online = model_out[extra_idx]
                        logged_q_public_v = model_out[extra_idx + 1]
                        # target Q/V are returned for rollout storage; PPO
                        # targets come from the detached buffer columns.
                        extra_idx += 4
                    if "return_hindsight_goal" in model_kwargs:
                        hindsight_goal_q = model_out[extra_idx]
                        hindsight_goal_v = model_out[extra_idx + 1]
                        extra_idx += 2
                    if "return_diffusion_refiner" in model_kwargs:
                        diffusion_bit_logits = model_out[extra_idx]
                        diffusion_bit_targets = model_out[extra_idx + 1]
                        diffusion_top_indices = model_out[extra_idx + 2]
                        extra_idx += 3
                    if "return_local_trajectory_base" in model_kwargs:
                        extra_idx += 1
                    if "return_autoregressive_subset" in model_kwargs:
                        autoregressive_subset_log_q = model_out[extra_idx]
                        autoregressive_subset_size_probs = model_out[extra_idx + 1]
                        autoregressive_subset_pointer_entropy = model_out[
                            extra_idx + 2
                        ]
                        extra_idx += 3
                    if "return_masked_entity_reconstruction" in model_kwargs:
                        mera_prediction = model_out[extra_idx]
                        mera_target = model_out[extra_idx + 1]
                        mera_mask = model_out[extra_idx + 2]
                        mera_vicreg = model_out[extra_idx + 3]
                        extra_idx += 4
                else:
                    (
                        logits,
                        _,
                        _,
                        v_tac_logits,
                        v_mac_logits,
                        aux_logit,
                        future_corr,
                    ) = model(g, tv, tk, tc, ts, tf, pr, mk, pf)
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

                if (
                    cfg.successor_future_dim > 0
                    and cfg.successor_future_coef > 0.0
                ):
                    if successor_pred is None:
                        raise RuntimeError(
                            "successor head was not returned although enabled"
                        )
                    succ_m = flat_succ_m[idx].to(device, non_blocking=True)
                    succ_m = succ_m & (act >= 0) & (act < NUM_SUBSETS)
                    if bool(succ_m.any()):
                        succ_ai = act.clamp(0, NUM_SUBSETS - 1)
                        gather_idx = succ_ai.view(-1, 1, 1).expand(
                            -1, 1, cfg.successor_future_dim
                        )
                        selected_succ = torch.gather(
                            successor_pred, 1, gather_idx
                        ).squeeze(1)
                        succ_t = flat_succ_t[idx].to(
                            device, non_blocking=True
                        )
                        succ_mf = succ_m.to(dtype=selected_succ.dtype)
                        per_action = ((selected_succ - succ_t) ** 2).mean(
                            dim=-1
                        )
                        successor_loss = (
                            per_action * succ_mf
                        ).sum() / succ_mf.sum().clamp_min(1.0)
                        per_feature = (
                            ((selected_succ - succ_t) ** 2)
                            * succ_mf.unsqueeze(-1)
                        ).sum(dim=0) / succ_mf.sum().clamp_min(1.0)
                        succ_feature_batches.append(
                            per_feature.detach().cpu().float()
                        )
                    else:
                        successor_loss = torch.zeros((), device=device)
                else:
                    successor_loss = torch.zeros((), device=device)

                if (
                    cfg.public_world_model_dim > 0
                    and cfg.public_world_model_coef > 0.0
                ):
                    if world_model_pred is None:
                        raise RuntimeError(
                            "public world model was not returned although enabled"
                        )
                    world_m = flat_world_m[idx].to(
                        device, non_blocking=True
                    )
                    world_m = world_m & (act >= 0) & (act < NUM_SUBSETS)
                    if bool(world_m.any()):
                        world_ai = act.clamp(0, NUM_SUBSETS - 1)
                        gather_idx = world_ai.view(-1, 1, 1).expand(
                            -1, 1, cfg.public_world_model_dim
                        )
                        selected_world = torch.gather(
                            world_model_pred, 1, gather_idx
                        ).squeeze(1)
                        world_t = flat_world_t[idx].to(
                            device, non_blocking=True
                        )
                        world_mf = world_m.to(dtype=selected_world.dtype)
                        per_action = (
                            (selected_world - world_t) ** 2
                        ).mean(dim=-1)
                        world_model_loss = (
                            per_action * world_mf
                        ).sum() / world_mf.sum().clamp_min(1.0)
                        per_feature = (
                            ((selected_world - world_t) ** 2)
                            * world_mf.unsqueeze(-1)
                        ).sum(dim=0) / world_mf.sum().clamp_min(1.0)
                        world_feature_batches.append(
                            per_feature.detach().cpu().float()
                        )
                    else:
                        world_model_loss = torch.zeros((), device=device)
                else:
                    world_model_loss = torch.zeros((), device=device)

                # Inverse-dynamics action representation learning.  The
                # classification target is the behavior rollout's selected
                # legal play action.  ``world_model_valid`` excludes terminal
                # and practice-rewrite transitions before the next latent is
                # used as a target.
                inverse_valid_count = 0.0
                if (
                    cfg.inverse_dynamics_dim > 0
                    and cfg.inverse_dynamics_coef > 0.0
                ):
                    if inverse_action_embed is None:
                        raise RuntimeError(
                            "inverse-dynamics action embeddings were not returned"
                        )
                    assert flat_inv_cur is not None
                    assert flat_inv_next is not None
                    assert flat_inv_mask is not None
                    act_i = act.long()
                    play_ok = (act_i >= 0) & (act_i < NUM_SUBSETS)
                    safe_play = act_i.clamp(0, NUM_SUBSETS - 1)
                    chosen_valid = mk[:, :NUM_SUBSETS].gather(
                        1, safe_play.unsqueeze(-1)
                    ).squeeze(-1).to(dtype=torch.bool)
                    inv_m = (
                        flat_inv_mask[idx].to(device=device, dtype=torch.bool)
                        & play_ok
                        & chosen_valid
                    )
                    if bool(inv_m.any()):
                        inverse_valid_count = float(inv_m.sum().item())
                        cur_lat = flat_inv_cur[idx].to(device, non_blocking=True)
                        next_lat = flat_inv_next[idx].to(device, non_blocking=True)
                        u_cur, u_next, inv_features = (
                            raw_model.inverse_dynamics_project_transition(
                                cur_lat, next_lat
                            )
                        )
                        invite_scores = torch.einsum(
                            "bd,bnd->bn",
                            inv_features,
                            inverse_action_embed.float(),
                        )
                        invite_scores = torch.nan_to_num(
                            invite_scores,
                            nan=-1e4,
                            posinf=0.0,
                            neginf=-1e4,
                        )
                        candidate_valid = mk[:, :NUM_SUBSETS].bool()
                        masked_scores = invite_scores.masked_fill(
                            ~candidate_valid, -1e4
                        )
                        labels = act_i.clamp(0, NUM_SUBSETS - 1)
                        inverse_loss = F.cross_entropy(
                            masked_scores[inv_m],
                            labels[inv_m],
                        )
                        with torch.no_grad():
                            inv_probs = torch.softmax(
                                masked_scores[inv_m].float(), dim=-1
                            )
                            inv_log_probs = torch.log(
                                inv_probs.clamp_min(1e-8)
                            )
                            inv_pred = masked_scores[inv_m].argmax(dim=-1)
                            inv_labels = labels[inv_m]
                            inv_acc = inv_pred.eq(inv_labels).float()
                            inv_top5 = masked_scores[inv_m].topk(
                                5, dim=-1
                            ).indices
                            inv_top5_acc = inv_top5.eq(
                                inv_labels.unsqueeze(-1)
                            ).any(dim=-1).float()
                            inv_conf = inv_probs.max(dim=-1).values
                            inv_entropy = -(inv_probs * inv_log_probs).sum(
                                dim=-1
                            )
                        inverse_acc_value = float(inv_acc.mean().item())
                        inverse_top5_value = float(
                            inv_top5_acc.mean().item()
                        )
                        inverse_conf_value = float(inv_conf.mean().item())
                        inverse_entropy_value = float(
                            inv_entropy.mean().item()
                        )
                        inverse_u_cur_norm = float(
                            u_cur.detach().float().norm(dim=-1).mean().item()
                        )
                        inverse_u_next_norm = float(
                            u_next.detach().float().norm(dim=-1).mean().item()
                        )
                    else:
                        inverse_loss = torch.zeros((), device=device)
                        inverse_acc_value = 0.0
                        inverse_top5_value = 0.0
                        inverse_conf_value = 0.0
                        inverse_entropy_value = 0.0
                        inverse_u_cur_norm = 0.0
                        inverse_u_next_norm = 0.0
                else:
                    inverse_loss = torch.zeros((), device=device)
                    inverse_acc_value = 0.0
                    inverse_top5_value = 0.0
                    inverse_conf_value = 0.0
                    inverse_entropy_value = 0.0
                    inverse_u_cur_norm = 0.0
                    inverse_u_next_norm = 0.0

                # Action-conditioned distributional head.  Only the selected
                # legal play action is supervised with pinball loss; the
                # public state baseline uses all selected on-policy actions.
                if cfg.quantile_risk_dim > 0 and cfg.quantile_risk_coef > 0.0:
                    if quantile_play is None or quantile_baseline is None:
                        raise RuntimeError(
                            "quantile risk outputs were not returned although enabled"
                        )
                    act_i = act.long()
                    act_ok = (act_i >= 0) & (act_i < ACTION_DIM)
                    safe_act = act_i.clamp(0, ACTION_DIM - 1)
                    chosen_valid = mk.gather(
                        1, safe_act.unsqueeze(-1)
                    ).squeeze(-1).to(dtype=torch.bool)
                    finite_ret = torch.isfinite(ret)
                    baseline_mask = (
                        chosen_valid & act_ok & onp.bool() & finite_ret
                    )
                    if bool(baseline_mask.any()):
                        q_base_pred = quantile_baseline.reshape(-1).float()
                        q_base_err = (q_base_pred - ret.float()) ** 2
                        quantile_baseline_loss = (
                            q_base_err * baseline_mask.float()
                        ).sum() / baseline_mask.float().sum().clamp_min(1.0)
                    else:
                        quantile_baseline_loss = torch.zeros((), device=device)

                    quantile_mask = baseline_mask & (safe_act < NUM_SUBSETS)
                    if bool(quantile_mask.any()):
                        play_act = safe_act.clamp(0, NUM_SUBSETS - 1)
                        gather_q = play_act.view(-1, 1, 1).expand(-1, 1, 8)
                        selected_q = torch.gather(
                            quantile_play.float(), 1, gather_q
                        ).squeeze(1)
                        tau = (
                            torch.arange(8, device=device, dtype=torch.float32)
                            + 0.5
                        ) / 8.0
                        target = ret.float().unsqueeze(-1)
                        residual = target - selected_q
                        pinball = torch.maximum(
                            tau.unsqueeze(0) * residual,
                            (tau.unsqueeze(0) - 1.0) * residual,
                        )
                        qm = quantile_mask.float().unsqueeze(-1)
                        q_den = qm.sum().clamp_min(1.0)
                        quantile_loss = (pinball * qm).sum() / q_den
                        coverage = (
                            (selected_q >= target).float() * qm
                        ).sum(dim=0) / quantile_mask.float().sum().clamp_min(1.0)
                        quantile_cal = (coverage - tau).abs().mean()
                        quantile_width = (
                            (selected_q[:, 1] - selected_q[:, 0])
                            * quantile_mask.float()
                        ).sum() / quantile_mask.float().sum().clamp_min(1.0)
                    else:
                        quantile_loss = torch.zeros((), device=device)
                        quantile_cal = torch.zeros((), device=device)
                        quantile_width = torch.zeros((), device=device)
                    mb_quantile_sum += float(quantile_loss.item()) * chunk_len
                    mb_quantile_base_sum += (
                        float(quantile_baseline_loss.item()) * chunk_len
                    )
                    mb_quantile_cal_sum += float(quantile_cal.item()) * chunk_len
                    mb_quantile_width_sum += (
                        float(quantile_width.item()) * chunk_len
                    )
                else:
                    quantile_loss = torch.zeros((), device=device)
                    quantile_baseline_loss = torch.zeros((), device=device)
                    quantile_cal = torch.zeros((), device=device)
                    quantile_width = torch.zeros((), device=device)

                if (
                    cfg.logged_q_lambda_dim > 0
                    and cfg.logged_q_lambda_coef > 0.0
                ):
                    if (
                        logged_q_online is None
                        or logged_q_public_v is None
                        or flat_logged_q_target is None
                        or flat_logged_q_mask is None
                    ):
                        raise RuntimeError(
                            "logged Q(lambda) outputs/targets were not returned "
                            "although enabled"
                        )
                    act_i = act.long()
                    safe_act = act_i.clamp(0, NUM_SUBSETS - 1)
                    legal_selected = mk.gather(
                        -1, act_i.clamp(0, ACTION_DIM - 1).unsqueeze(-1)
                    ).squeeze(-1).bool()
                    q_mask = (
                        flat_logged_q_mask[idx].to(device, non_blocking=True).bool()
                        & (act_i >= 0)
                        & (act_i < NUM_SUBSETS)
                        & legal_selected
                    )
                    q_target = flat_logged_q_target[idx].to(
                        device, non_blocking=True
                    ).float()
                    if bool(q_mask.any()):
                        q_selected = logged_q_online.float().gather(
                            1, safe_act.unsqueeze(-1)
                        ).squeeze(-1)
                        q_pred_err = q_selected - q_target
                        q_loss = F.smooth_l1_loss(
                            q_selected, q_target, reduction="none"
                        )
                        q_v_loss = F.smooth_l1_loss(
                            logged_q_public_v.float(),
                            q_target,
                            reduction="none",
                        )
                        qm = q_mask.float()
                        q_den = qm.sum().clamp_min(1.0)
                        logged_q_loss = (q_loss * qm).sum() / q_den
                        logged_q_v_loss = (q_v_loss * qm).sum() / q_den
                        logged_q_res_mean = (q_pred_err * qm).sum() / q_den
                        logged_q_res_abs = (q_pred_err.abs() * qm).sum() / q_den
                    else:
                        logged_q_loss = torch.zeros((), device=device)
                        logged_q_v_loss = torch.zeros((), device=device)
                        logged_q_res_mean = torch.zeros((), device=device)
                        logged_q_res_abs = torch.zeros((), device=device)

                    # Public Q advantage spread over all legal play candidates
                    # is a diagnostic of whether Q-V carries action information.
                    valid_adv = mk[:, :NUM_SUBSETS].bool()
                    adv_den = valid_adv.sum(dim=-1).clamp_min(1).float()
                    adv_all = logged_q_online.float() - (
                        logged_q_public_v.float().unsqueeze(-1)
                    )
                    adv_mean = (
                        adv_all * valid_adv.float()
                    ).sum(dim=-1) / adv_den
                    adv_var = (
                        (adv_all - adv_mean.unsqueeze(-1)).square()
                        * valid_adv.float()
                    ).sum(dim=-1) / adv_den
                    adv_std = adv_var.clamp_min(0.0).sqrt()
                    logged_q_adv_std = adv_std.mean()
                    mb_logged_q_sum += float(logged_q_loss.item()) * chunk_len
                    mb_logged_q_v_sum += float(logged_q_v_loss.item()) * chunk_len
                    mb_logged_q_adv_std_sum += float(logged_q_adv_std.item()) * chunk_len
                    mb_logged_q_res_mean_sum += float(logged_q_res_mean.item()) * chunk_len
                    mb_logged_q_res_abs_sum += float(logged_q_res_abs.item()) * chunk_len
                else:
                    logged_q_loss = torch.zeros((), device=device)
                    logged_q_v_loss = torch.zeros((), device=device)
                # Hindsight goal-conditioned public Q/V supervision.  Labels
                # come only from completed real episodes; practice snapshots
                # are masked during collection.  The live policy reads only
                # the current Ante-8 centered advantage through its zero gate.
                if cfg.hindsight_goal_dim > 0 and cfg.hindsight_goal_coef > 0.0:
                    if hindsight_goal_q is None or hindsight_goal_v is None:
                        raise RuntimeError(
                            "hindsight goal outputs were not returned although enabled"
                        )
                    act_i = act.long()
                    act_ok = (act_i >= 0) & (act_i < NUM_SUBSETS)
                    safe_act = act_i.clamp(0, ACTION_DIM - 1)
                    chosen_valid = mk.gather(
                        1, safe_act.unsqueeze(-1)
                    ).squeeze(-1).bool()
                    labels, ante_mask = build_hindsight_goal_targets(
                        flat_hindsight_ante[idx].to(device),
                        flat_hindsight_mask[idx].to(device),
                    )
                    row_mask = ante_mask & chosen_valid & act_ok
                    if bool(row_mask.any()):
                        selected_q = hindsight_goal_q.float().gather(
                            1,
                            safe_act.view(-1, 1, 1).expand(
                                -1, 1, len(HINDSIGHT_GOAL_VALUES)
                            ),
                        ).squeeze(1)
                        state_v = hindsight_goal_v.float()
                        mask2 = row_mask.float()
                        mask_den = mask2.sum().clamp_min(1.0)
                        hindsight_q_loss = (
                            F.binary_cross_entropy_with_logits(
                                selected_q, labels, reduction="none"
                            )
                            * mask2.unsqueeze(-1)
                        ).sum() / (mask_den * len(HINDSIGHT_GOAL_VALUES))
                        hindsight_v_loss = (
                            F.binary_cross_entropy_with_logits(
                                state_v, labels, reduction="none"
                            )
                            * mask2.unsqueeze(-1)
                        ).sum() / (mask_den * len(HINDSIGHT_GOAL_VALUES))
                        q_prob = torch.sigmoid(selected_q)
                        v_prob = torch.sigmoid(state_v)
                        hindsight_consistency = (
                            ((q_prob - v_prob) ** 2) * mask2.unsqueeze(-1)
                        ).sum() / (mask_den * len(HINDSIGHT_GOAL_VALUES))
                        hindsight_loss = (
                            0.5 * (hindsight_q_loss + hindsight_v_loss)
                            + 0.25 * hindsight_consistency
                        )

                        brier = (
                            ((q_prob - labels) ** 2) * mask2.unsqueeze(-1)
                        ).sum(dim=0) / mask_den
                        pos_rate = (labels * mask2.unsqueeze(-1)).sum(dim=0) / mask_den
                        hindsight_brier_batches.append(brier.detach().cpu())
                        hindsight_pos_batches.append(pos_rate.detach().cpu())

                        cand_mask = (
                            flat_hindsight_mask[idx].to(device).bool().unsqueeze(1)
                            & mk[:, :NUM_SUBSETS].bool()
                        ).unsqueeze(-1).float()
                        cand_adv = hindsight_goal_q.float() - state_v.unsqueeze(1)
                        cand_count = cand_mask.sum(dim=(0, 1)).clamp_min(1.0)
                        cand_mean = (cand_adv * cand_mask).sum(dim=(0, 1)) / cand_count
                        cand_var = (
                            ((cand_adv - cand_mean.view(1, 1, -1)) ** 2) * cand_mask
                        ).sum(dim=(0, 1)) / cand_count
                        hindsight_adv_std_batches.append(
                            torch.sqrt(cand_var + 1e-8).detach().cpu()
                        )
                    else:
                        hindsight_loss = torch.zeros((), device=device)
                        hindsight_q_loss = torch.zeros((), device=device)
                        hindsight_v_loss = torch.zeros((), device=device)
                    mb_hindsight_sum += float(hindsight_loss.item()) * chunk_len
                    mb_hindsight_q_sum += float(hindsight_q_loss.item()) * chunk_len
                    mb_hindsight_v_sum += float(hindsight_v_loss.item()) * chunk_len
                else:
                    hindsight_loss = torch.zeros((), device=device)
                    hindsight_q_loss = torch.zeros((), device=device)
                    hindsight_v_loss = torch.zeros((), device=device)

                # Masked discrete diffusion reconstruction.  Only selected,
                # legal on-policy play actions which are in the behavior-time
                # top-K are supervised.  The policy residual itself is centered
                # over that same top-K and starts at zero through its gate.
                if (
                    cfg.diffusion_refiner_dim > 0
                    and cfg.diffusion_refiner_coef > 0.0
                ):
                    if (
                        diffusion_bit_logits is None
                        or diffusion_bit_targets is None
                        or diffusion_top_indices is None
                    ):
                        raise RuntimeError(
                            "diffusion refiner outputs were not returned although enabled"
                        )
                    act_i = act.long()
                    act_ok = (act_i >= 0) & (act_i < NUM_SUBSETS)
                    safe_act = act_i.clamp(0, ACTION_DIM - 1)
                    chosen_valid = mk.gather(
                        1, safe_act.unsqueeze(-1)
                    ).squeeze(-1).bool()
                    matches = diffusion_top_indices == safe_act.unsqueeze(1)
                    has_slot = matches.any(dim=1)
                    slot = matches.to(torch.int64).argmax(dim=1)
                    row_ids = torch.arange(
                        chunk_len, device=device, dtype=torch.long
                    )
                    selected_logits = diffusion_bit_logits.float()[row_ids, slot]
                    selected_targets = diffusion_bit_targets.float()[row_ids, slot]
                    rec_mask = act_ok & chosen_valid & has_slot
                    if bool(rec_mask.any()):
                        rec = F.binary_cross_entropy_with_logits(
                            selected_logits,
                            selected_targets,
                            reduction="none",
                        )
                        rec = rec * rec_mask.float().unsqueeze(-1)
                        diffusion_refiner_loss = rec.sum() / (
                            rec_mask.float().sum().clamp_min(1.0)
                            * max(1, cfg.diffusion_refiner_steps)
                        )
                    else:
                        diffusion_refiner_loss = torch.zeros((), device=device)
                    mb_diffusion_sum += (
                        float(diffusion_refiner_loss.item()) * chunk_len
                    )
                else:
                    diffusion_refiner_loss = torch.zeros((), device=device)

                # Exact autoregressive play-subset policy.  The normalized
                # log q(S) is supervised only on on-policy selected legal
                # play actions; its scalar gate is trained by standard PPO.
                if (
                    cfg.autoregressive_subset_dim > 0
                    and cfg.autoregressive_subset_coef > 0.0
                ):
                    if (
                        autoregressive_subset_log_q is None
                        or autoregressive_subset_size_probs is None
                        or autoregressive_subset_pointer_entropy is None
                    ):
                        raise RuntimeError(
                            "autoregressive subset outputs were not returned "
                            "although enabled"
                        )
                    act_i = act.long()
                    act_ok = (act_i >= 0) & (act_i < NUM_SUBSETS)
                    safe_act = act_i.clamp(0, ACTION_DIM - 1)
                    chosen_valid = mk.gather(
                        1, safe_act.unsqueeze(-1)
                    ).squeeze(-1).bool()
                    ar_mask = onp.bool() & act_ok & chosen_valid
                    if bool(ar_mask.any()):
                        selected_log_q = autoregressive_subset_log_q.float().gather(
                            1, safe_act.view(-1, 1)
                        ).squeeze(-1)
                        ar_mask_f = ar_mask.float()
                        ar_den = ar_mask_f.sum().clamp_min(1.0)
                        autoregressive_subset_loss = (
                            -selected_log_q * ar_mask_f
                        ).sum() / ar_den

                        size_probs = autoregressive_subset_size_probs.float().clamp(
                            min=1e-8
                        )
                        size_entropy = -(
                            size_probs * torch.log(size_probs)
                        ).sum(dim=-1)
                        ar_size_entropy = (
                            size_entropy * ar_mask_f
                        ).sum() / ar_den
                        ar_pointer_entropy = (
                            autoregressive_subset_pointer_entropy.float()
                            .mean(dim=-1)
                            * ar_mask_f
                        ).sum() / ar_den
                    else:
                        autoregressive_subset_loss = torch.zeros(
                            (), device=device
                        )
                        ar_size_entropy = torch.zeros((), device=device)
                        ar_pointer_entropy = torch.zeros((), device=device)
                    mb_autoregressive_sum += (
                        float(autoregressive_subset_loss.item()) * chunk_len
                    )
                    mb_autoregressive_size_entropy_sum += (
                        float(ar_size_entropy.item()) * chunk_len
                    )
                    mb_autoregressive_pointer_entropy_sum += (
                        float(ar_pointer_entropy.item()) * chunk_len
                    )
                else:
                    autoregressive_subset_loss = torch.zeros((), device=device)

                # Masked Entity Reconstruction Adapter.  The branch reconstructs
                # masked public pre-trunk entity embeddings while its clean-view
                # context reaches policy logits through a zero-initialized
                # projection.  The deterministic mask needs no rollout buffer:
                # PPO rebuilds the exact same branch from the same public row.
                if (
                    cfg.masked_entity_reconstruction_dim > 0
                    and cfg.masked_entity_reconstruction_coef > 0.0
                ):
                    if (
                        mera_prediction is None
                        or mera_target is None
                        or mera_mask is None
                        or mera_vicreg is None
                    ):
                        raise RuntimeError(
                            "masked entity reconstruction outputs were not "
                            "returned although enabled"
                        )
                    pred_f = torch.nan_to_num(
                        mera_prediction.float(),
                        nan=0.0,
                        posinf=0.0,
                        neginf=0.0,
                    )
                    target_f = torch.nan_to_num(
                        mera_target.float(),
                        nan=0.0,
                        posinf=0.0,
                        neginf=0.0,
                    )
                    mask_b = mera_mask.bool()
                    per_token_loss = F.smooth_l1_loss(
                        pred_f,
                        target_f,
                        reduction="none",
                        beta=1.0,
                    ).mean(dim=-1)
                    mask_f = mask_b.float()
                    mask_count = mask_f.sum()
                    mera_reconstruction_loss = (
                        (per_token_loss * mask_f).sum()
                        / mask_count.clamp_min(1.0)
                    )

                    # VICReg prevents the predicted latent projection from
                    # collapsing to a constant while keeping reconstruction a
                    # pure auxiliary objective (no policy gradient identity).
                    z = torch.nan_to_num(
                        mera_vicreg.float()[mask_b],
                        nan=0.0,
                        posinf=0.0,
                        neginf=0.0,
                    )
                    if z.shape[0] >= 2:
                        centered = z - z.mean(dim=0, keepdim=True)
                        std = (centered.square().mean(dim=0) + 1.0e-4).sqrt()
                        variance_loss = F.relu(1.0 - std).mean()
                        covariance = (centered.t() @ centered) / float(
                            z.shape[0] - 1
                        )
                        diagonal = torch.diag(
                            torch.diagonal(covariance)
                        )
                        covariance_loss = (
                            (covariance - diagonal).square().sum()
                            / float(max(1, z.shape[-1]))
                        )
                        mera_vicreg_loss = variance_loss + 0.04 * covariance_loss
                    else:
                        mera_vicreg_loss = torch.zeros((), device=device)
                    mera_loss = (
                        mera_reconstruction_loss + 0.1 * mera_vicreg_loss
                    )

                    token_slots = int(pred_f.shape[1])
                    hand_zone = torch.zeros(
                        token_slots, device=device, dtype=torch.bool
                    )
                    hand_zone[: min(10, token_slots)] = True
                    joker_zone = torch.zeros_like(hand_zone)
                    joker_zone[16 : min(28, token_slots)] = True
                    other_zone = ~(hand_zone | joker_zone)
                    hand_mask = mask_f * hand_zone.unsqueeze(0).float()
                    joker_mask = mask_f * joker_zone.unsqueeze(0).float()
                    other_mask = mask_f * other_zone.unsqueeze(0).float()
                    mera_hand_loss = (
                        (per_token_loss * hand_mask).sum()
                        / hand_mask.sum().clamp_min(1.0)
                    )
                    mera_joker_loss = (
                        (per_token_loss * joker_mask).sum()
                        / joker_mask.sum().clamp_min(1.0)
                    )
                    mera_other_loss = (
                        (per_token_loss * other_mask).sum()
                        / other_mask.sum().clamp_min(1.0)
                    )
                    valid_entity_count = tv[:, :token_slots].bool().float().sum()
                    mera_mask_fraction = mask_count / valid_entity_count.clamp_min(
                        1.0
                    )
                    mb_mera_reconstruction_sum += (
                        float(mera_reconstruction_loss.item()) * chunk_len
                    )
                    mb_mera_vicreg_sum += (
                        float(mera_vicreg_loss.item()) * chunk_len
                    )
                    mb_mera_mask_fraction_sum += (
                        float(mera_mask_fraction.item()) * chunk_len
                    )
                    mb_mera_hand_loss_sum += (
                        float(mera_hand_loss.item()) * chunk_len
                    )
                    mb_mera_joker_loss_sum += (
                        float(mera_joker_loss.item()) * chunk_len
                    )
                    mb_mera_other_loss_sum += (
                        float(mera_other_loss.item()) * chunk_len
                    )
                else:
                    mera_loss = torch.zeros((), device=device)

                if cfg.option_critic_options > 0:
                    if option_router_logits is None or option_termination_logits is None:
                        raise RuntimeError(
                            "option critic outputs were not returned although enabled"
                        )
                    router_mask = (
                        flat_option_selected[idx].to(device, non_blocking=True)
                        & onp.bool()
                    )
                    if bool(router_mask.any()):
                        router_logp = F.log_softmax(
                            option_router_logits.float(), dim=-1
                        )
                        chosen = flat_option_id[idx].to(device).long()
                        new_option_lp = router_logp.gather(
                            -1, chosen.unsqueeze(-1)
                        ).squeeze(-1)
                        old_option_lp = flat_option_old_lp[idx].to(device)
                        opt_log_ratio = (new_option_lp - old_option_lp).clamp(
                            -20.0, 20.0
                        )
                        opt_ratio = opt_log_ratio.exp()
                        opt_s1 = opt_ratio * adv
                        opt_s2 = opt_ratio.clamp(
                            1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps
                        ) * adv
                        option_router_loss = (
                            -torch.min(opt_s1, opt_s2) * router_mask.float()
                        ).sum() / router_mask.float().sum().clamp_min(1.0)
                        option_switch_rate = flat_option_terminated[idx].to(
                            device, non_blocking=True
                        ).float().mean()
                    else:
                        option_router_loss = torch.zeros((), device=device)
                        option_switch_rate = torch.zeros((), device=device)

                    term_mask = (
                        flat_option_eligible[idx].to(device, non_blocking=True)
                        & onp.bool()
                    )
                    if bool(term_mask.any()):
                        p_term = torch.sigmoid(
                            option_termination_logits.float()
                        )
                        # Option-Critic termination direction: positive
                        # advantage prefers continuation, negative advantage
                        # prefers termination.  This is the gradient of
                        # A * (1-p_term) with A detached as the critic baseline.
                        option_termination_loss = (
                            -adv.detach()
                            * (1.0 - p_term)
                            * term_mask.float()
                        ).sum() / term_mask.float().sum().clamp_min(1.0)
                        option_termination_prob = (
                            (p_term * term_mask.float()).sum()
                            / term_mask.float().sum().clamp_min(1.0)
                        )
                    else:
                        option_termination_loss = torch.zeros((), device=device)
                        option_termination_prob = torch.zeros((), device=device)
                else:
                    option_router_loss = torch.zeros((), device=device)
                    option_termination_loss = torch.zeros((), device=device)
                    option_termination_prob = torch.zeros((), device=device)
                    option_switch_rate = torch.zeros((), device=device)
                mb_option_router_sum += float(option_router_loss.item()) * chunk_len
                mb_option_term_sum += float(option_termination_loss.item()) * chunk_len
                mb_option_term_prob_sum += (
                    float(option_termination_prob.item()) * chunk_len
                )
                mb_option_switch_sum += float(option_switch_rate.item()) * chunk_len

                if (
                    cfg.temporal_cpc_dim > 0
                    and cfg.temporal_cpc_coef > 0.0
                    and flat_cpc_cur is not None
                    and flat_cpc_target is not None
                    and flat_cpc_mask is not None
                ):
                    cpc_valid = flat_cpc_mask[idx].to(device, non_blocking=True)
                    cpc_m = int(cpc_valid.sum().item())
                    if cpc_m >= 2:
                        cpc_current = flat_cpc_cur[idx].to(
                            device, non_blocking=True
                        )
                        cpc_future = flat_cpc_target[idx].to(
                            device, non_blocking=True
                        )
                        _, cpc_prediction = raw_model._temporal_cpc_from_latent(
                            cpc_current[cpc_valid]
                        )
                        with torch.no_grad():
                            cpc_target_context, _ = (
                                raw_model._temporal_cpc_from_latent(
                                    cpc_future[cpc_valid]
                                )
                            )
                        q = F.normalize(cpc_prediction.float(), dim=-1)
                        k = F.normalize(cpc_target_context.float(), dim=-1)
                        cpc_logits = torch.matmul(q, k.transpose(0, 1))
                        cpc_logits = cpc_logits / max(
                            float(cfg.temporal_cpc_temperature), 1e-4
                        )
                        cpc_labels = torch.arange(
                            cpc_m, device=cpc_logits.device
                        )
                        cpc_loss = F.cross_entropy(cpc_logits, cpc_labels)
                        with torch.no_grad():
                            cpc_acc = (
                                cpc_logits.argmax(dim=-1) == cpc_labels
                            ).float().mean()
                            cpc_pos = (q * k).sum(dim=-1).mean()
                        mb_cpc_acc_sum += float(cpc_acc.item()) * cpc_m
                        mb_cpc_pos_sum += float(cpc_pos.item()) * cpc_m
                        mb_cpc_count += float(cpc_m)
                    else:
                        cpc_loss = torch.zeros((), device=device)
                else:
                    cpc_loss = torch.zeros((), device=device)

                # RUDDER delayed-reward credit.  Return targets and centered
                # contributions are built from completed rollout-local
                # segments.  The full recurrent prefix pass is evaluated once
                # on the first microbatch of the first PPO epoch; alpha starts
                # at zero, so the GAE rewards used above are bitwise unchanged
                # until the contribution head and alpha have been updated.
                rudder_return_loss = torch.zeros((), device=device)
                rudder_alpha_loss = torch.zeros((), device=device)
                if (
                    cfg.rudder_credit_dim > 0
                    and _epoch == 0
                    and start == 0
                    and m_start == 0
                ):
                    if (
                        rudder_target_cpu is None
                        or rudder_mask_cpu is None
                        or rudder_starts_cpu is None
                        or rudder_ids_cpu is None
                    ):
                        raise RuntimeError("RUDDER targets were not prepared")
                    _, _, rudder_return_loss = raw_model.rudder_credit_sequence(
                        buf.global_feats.to(device),
                        buf.actions.to(device),
                        rudder_target_cpu.to(device),
                        rudder_mask_cpu.to(device),
                        rudder_starts_cpu.to(device),
                        rudder_ids_cpu.to(device),
                    )
                    alpha_eff = torch.tanh(
                        raw_model.rudder_credit_alpha.float()
                    )
                    corr_value = 0.0
                    if (
                        flat_rudder_mask is not None
                        and flat_rudder_centered is not None
                        and bool(flat_rudder_mask.any())
                    ):
                        adv_full = flat_adv.detach().float()
                        c_full = flat_rudder_centered.detach().float()
                        a_live = adv_full[flat_rudder_mask]
                        c_live = c_full[flat_rudder_mask]
                        a_norm = a_live / a_live.square().mean().sqrt().clamp_min(
                            1e-6
                        )
                        c_norm = c_live / c_live.square().mean().sqrt().clamp_min(
                            1e-6
                        )
                        corr_value = float(
                            (a_norm * c_norm).mean().clamp(-5.0, 5.0).item()
                        )
                    corr_t = torch.tensor(
                        corr_value, device=device, dtype=torch.float32
                    )
                    rudder_alpha_loss = (
                        -corr_t * alpha_eff
                        + float(cfg.rudder_credit_alpha_reg)
                        * alpha_eff.square()
                    )
                    rudder_return_losses.append(
                        float(rudder_return_loss.detach().item())
                    )
                    rudder_alpha_losses.append(
                        float(rudder_alpha_loss.detach().item())
                    )
                    rudder_alpha_corrs.append(corr_value)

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

                # [v4·无尽价值] 完整网络在真通关后继续打到 Ante 上限，学习
                # 清 Ante9/10 概率、额外底注、胜后轮数与分数余量。
                if (
                    cfg.endless_aux_coef > 0.0
                    and aux_logit.dim() > 1
                    and aux_logit.shape[-1] >= 9
                ):
                    em = flat_endless_m[idx].to(device, non_blocking=True)
                    et = flat_endless_t[idx].to(device, non_blocking=True)
                    if bool(em.any()):
                        emf = em.float()
                        den = emf.sum().clamp(min=1.0)
                        c9 = F.binary_cross_entropy_with_logits(
                            aux_logit[:, 4], et[:, 0], reduction="none"
                        )
                        c10 = F.binary_cross_entropy_with_logits(
                            aux_logit[:, 5], et[:, 1], reduction="none"
                        )
                        extra_l = F.smooth_l1_loss(aux_logit[:, 6], et[:, 2], reduction="none")
                        rounds_l = F.smooth_l1_loss(aux_logit[:, 7], et[:, 3], reduction="none")
                        margin_l = F.smooth_l1_loss(aux_logit[:, 8], et[:, 4], reduction="none")
                        endless_loss = (
                            (c9 + c10 + extra_l + rounds_l + margin_l) * emf
                        ).sum() / den
                    else:
                        endless_loss = torch.zeros((), device=device)
                else:
                    endless_loss = torch.zeros((), device=device)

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
                    + cfg.successor_future_coef * successor_loss
                    + cfg.public_world_model_coef * world_model_loss
                    + cfg.inverse_dynamics_coef * inverse_loss
                    + cfg.logged_q_lambda_coef
                    * (logged_q_loss + 0.1 * logged_q_v_loss)
                    + cfg.rudder_credit_coef
                    * (rudder_return_loss + rudder_alpha_loss)
                    + cfg.temporal_cpc_coef * cpc_loss
                    + cfg.quantile_risk_coef
                    * (quantile_loss + 0.1 * quantile_baseline_loss)
                    + cfg.hindsight_goal_coef * hindsight_loss
                    + cfg.diffusion_refiner_coef * diffusion_refiner_loss
                    + cfg.autoregressive_subset_coef
                    * autoregressive_subset_loss
                    + cfg.masked_entity_reconstruction_coef * mera_loss
                    + cfg.option_critic_coef
                    * (option_router_loss + option_termination_loss)
                    + cfg.money_coef * money_loss
                    + bc_coef * bc_loss
                    + cfg.ante_aux_coef * ante_loss
                    + cfg.endless_aux_coef * endless_loss
                    + cfg.sil_coef * sil_loss
                    + cfg.cf_bc_coef * cf_bc_loss
                    + teacher_kl * teacher_loss
                    - rl_scale * ent_bonus
                ) * weight
                if loss.requires_grad:
                    loss.backward()
                    mb_did_backward = True

                mb_pg_sum += float(pg_loss.item()) * chunk_len
                mb_vf_sum += float(v_loss.item()) * chunk_len
                mb_aux_sum += float(aux_loss.item()) * chunk_len
                mb_fut_sum += float(future_loss.item()) * chunk_len
                mb_succ_sum += float(successor_loss.item()) * chunk_len
                mb_world_sum += float(world_model_loss.item()) * chunk_len
                mb_inverse_sum += float(inverse_loss.item()) * chunk_len
                mb_inverse_acc_sum += inverse_acc_value * inverse_valid_count
                mb_inverse_top5_sum += (
                    inverse_top5_value * inverse_valid_count
                )
                mb_inverse_conf_sum += (
                    inverse_conf_value * inverse_valid_count
                )
                mb_inverse_ent_sum += (
                    inverse_entropy_value * inverse_valid_count
                )
                mb_inverse_u_cur_sum += (
                    inverse_u_cur_norm * inverse_valid_count
                )
                mb_inverse_u_next_sum += (
                    inverse_u_next_norm * inverse_valid_count
                )
                mb_inverse_valid_count += inverse_valid_count
                mb_cpc_sum += float(cpc_loss.item()) * chunk_len
                mb_money_sum += float(money_loss.item()) * chunk_len
                mb_bc_sum += float(bc_loss.item()) * chunk_len
                mb_ante_sum += float(ante_loss.item()) * chunk_len
                mb_endless_sum += float(endless_loss.item()) * chunk_len
                mb_sil_sum += float(sil_loss.item()) * chunk_len
                mb_cf_sum += float(cf_bc_loss.item()) * chunk_len
                mb_tkl_loss_sum += float(teacher_loss.item()) * chunk_len
                if bool(tac.any()):
                    mb_tac_ent_sum += float(entropy[tac].sum().item())
                    mb_tac_cnt += int(tac.sum().item())
                if bool(mac.any()):
                    mb_mac_ent_sum += float(entropy[mac].sum().item())
                    mb_mac_cnt += int(mac.sum().item())
                if temporal_next is not None:
                    mb_temporal_norm_sum += (
                        float(temporal_next.float().norm(dim=-1).mean().item())
                        * chunk_len
                    )
                    mb_temporal_update_sum += (
                        float(
                            (temporal_next.float() - temporal_in.float())
                            .norm(dim=-1)
                            .mean()
                            .item()
                        )
                        * chunk_len
                    )
                    mb_temporal_saturation_sum += (
                        float(
                            (temporal_next.float().abs() > 0.9)
                            .float()
                            .mean()
                            .item()
                        )
                        * chunk_len
                    )
                    mb_temporal_retention_sum += (
                        float(
                            F.cosine_similarity(
                                temporal_next.float(),
                                temporal_in.float(),
                                dim=-1,
                                eps=1e-8,
                            )
                            .mean()
                            .item()
                        )
                        * chunk_len
                    )
                if selective_next is not None:
                    mb_selective_norm_sum += (
                        float(selective_next.float().norm(dim=-1).mean().item())
                        * chunk_len
                    )
                    mb_selective_update_sum += (
                        float(
                            (selective_next.float() - selective_in.float())
                            .norm(dim=-1)
                            .mean()
                            .item()
                        )
                        * chunk_len
                    )
                    mb_selective_saturation_sum += (
                        float(
                            (selective_next.float().abs() > 8.0)
                            .float()
                            .mean()
                            .item()
                        )
                        * chunk_len
                    )
                    mb_selective_retention_sum += (
                        float(
                            F.cosine_similarity(
                                selective_next.float(),
                                selective_in.float(),
                                dim=-1,
                                eps=1e-8,
                            )
                            .mean()
                            .item()
                        )
                        * chunk_len
                    )
                if associative_next is not None:
                    assoc_next_flat = associative_next.float().reshape(
                        associative_next.shape[0], -1
                    )
                    assoc_prev_flat = associative_in.float().reshape(
                        associative_in.shape[0], -1
                    )
                    mb_associative_norm_sum += (
                        float(assoc_next_flat.norm(dim=-1).mean().item())
                        * chunk_len
                    )
                    mb_associative_update_sum += (
                        float(
                            (assoc_next_flat - assoc_prev_flat)
                            .norm(dim=-1)
                            .mean()
                            .item()
                        )
                        * chunk_len
                    )
                    mb_associative_saturation_sum += (
                        float(
                            (assoc_next_flat.abs() > 8.0)
                            .float()
                            .mean()
                            .item()
                        )
                        * chunk_len
                    )
                    mb_associative_retention_sum += (
                        float(
                            F.cosine_similarity(
                                assoc_next_flat,
                                assoc_prev_flat,
                                dim=-1,
                                eps=1e-8,
                            )
                            .mean()
                            .item()
                        )
                        * chunk_len
                    )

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

            if mb_did_backward:
                torch.nn.utils.clip_grad_norm_(raw_model.parameters(), cfg.max_grad_norm)
                opt_muon.step()
                opt_adam.step()
                ema.update(raw_model)

            pg_losses.append(mb_pg_sum / mb_len)
            v_losses.append(mb_vf_sum / mb_len)
            aux_losses.append(mb_aux_sum / mb_len)
            fut_losses.append(mb_fut_sum / mb_len)
            succ_losses.append(mb_succ_sum / mb_len)
            world_losses.append(mb_world_sum / mb_len)
            inverse_losses.append(mb_inverse_sum / mb_len)
            cpc_losses.append(mb_cpc_sum / mb_len)
            quantile_losses.append(mb_quantile_sum / mb_len)
            quantile_baseline_losses.append(mb_quantile_base_sum / mb_len)
            quantile_cal_errors.append(mb_quantile_cal_sum / mb_len)
            quantile_tail_widths.append(mb_quantile_width_sum / mb_len)
            logged_q_losses.append(mb_logged_q_sum / mb_len)
            logged_q_v_losses.append(mb_logged_q_v_sum / mb_len)
            logged_q_adv_stds.append(mb_logged_q_adv_std_sum / mb_len)
            logged_q_residual_means.append(mb_logged_q_res_mean_sum / mb_len)
            logged_q_residual_abs.append(mb_logged_q_res_abs_sum / mb_len)
            hindsight_losses.append(mb_hindsight_sum / mb_len)
            hindsight_q_losses.append(mb_hindsight_q_sum / mb_len)
            hindsight_v_losses.append(mb_hindsight_v_sum / mb_len)
            diffusion_refiner_losses.append(mb_diffusion_sum / mb_len)
            autoregressive_subset_losses.append(
                mb_autoregressive_sum / mb_len
            )
            autoregressive_subset_size_entropies.append(
                mb_autoregressive_size_entropy_sum / mb_len
            )
            autoregressive_subset_pointer_entropies.append(
                mb_autoregressive_pointer_entropy_sum / mb_len
            )
            masked_entity_reconstruction_losses.append(
                mb_mera_reconstruction_sum / mb_len
            )
            masked_entity_reconstruction_vicreg_losses.append(
                mb_mera_vicreg_sum / mb_len
            )
            masked_entity_reconstruction_mask_fractions.append(
                mb_mera_mask_fraction_sum / mb_len
            )
            masked_entity_reconstruction_hand_losses.append(
                mb_mera_hand_loss_sum / mb_len
            )
            masked_entity_reconstruction_joker_losses.append(
                mb_mera_joker_loss_sum / mb_len
            )
            masked_entity_reconstruction_other_losses.append(
                mb_mera_other_loss_sum / mb_len
            )
            option_router_losses.append(mb_option_router_sum / mb_len)
            option_termination_losses.append(mb_option_term_sum / mb_len)
            option_termination_probs.append(mb_option_term_prob_sum / mb_len)
            option_switch_rates.append(mb_option_switch_sum / mb_len)
            if mb_cpc_count > 0.0:
                cpc_accs.append(mb_cpc_acc_sum / mb_cpc_count)
                cpc_pos_cos.append(mb_cpc_pos_sum / mb_cpc_count)
            if mb_inverse_valid_count > 0.0:
                inverse_accs.append(mb_inverse_acc_sum / mb_inverse_valid_count)
                inverse_top5s.append(
                    mb_inverse_top5_sum / mb_inverse_valid_count
                )
                inverse_confidences.append(
                    mb_inverse_conf_sum / mb_inverse_valid_count
                )
                inverse_entropies.append(
                    mb_inverse_ent_sum / mb_inverse_valid_count
                )
                inverse_u_cur_norms.append(
                    mb_inverse_u_cur_sum / mb_inverse_valid_count
                )
                inverse_u_next_norms.append(
                    mb_inverse_u_next_sum / mb_inverse_valid_count
                )
            money_losses.append(mb_money_sum / mb_len)
            bc_losses.append(mb_bc_sum / mb_len)
            ante_losses.append(mb_ante_sum / mb_len)
            endless_losses.append(mb_endless_sum / mb_len)
            sil_losses.append(mb_sil_sum / mb_len)
            cf_losses.append(mb_cf_sum / mb_len)
            tkl_losses.append(mb_tkl_loss_sum / mb_len)
            tkl_raw_list.append(mb_tkl_raw_sum / mb_len)
            tkl_cnt += mb_tkl_cnt
            tkl_agree_sum += mb_agree_sum
            kls.append(approx_kl)
            clip_fracs.append(mb_clip_sum / mb_len)
            if flat_temporal_mem is not None:
                temporal_norms.append(mb_temporal_norm_sum / mb_len)
                temporal_updates.append(mb_temporal_update_sum / mb_len)
                temporal_saturations.append(mb_temporal_saturation_sum / mb_len)
                temporal_retentions.append(mb_temporal_retention_sum / mb_len)
            if flat_selective_ssm is not None:
                selective_norms.append(mb_selective_norm_sum / mb_len)
                selective_updates.append(mb_selective_update_sum / mb_len)
                selective_saturations.append(
                    mb_selective_saturation_sum / mb_len
                )
                selective_retentions.append(
                    mb_selective_retention_sum / mb_len
                )
            if flat_associative is not None:
                associative_norms.append(mb_associative_norm_sum / mb_len)
                associative_updates.append(mb_associative_update_sum / mb_len)
                associative_saturations.append(
                    mb_associative_saturation_sum / mb_len
                )
                associative_retentions.append(
                    mb_associative_retention_sum / mb_len
                )
            if mb_tac_cnt > 0:
                ent_tac_list.append(mb_tac_ent_sum / mb_tac_cnt)
            if mb_mac_cnt > 0:
                ent_mac_list.append(mb_mac_ent_sum / mb_mac_cnt)

        if early_stopped:
            break

    if cfg.logged_q_lambda_dim > 0:
        raw_model.sync_logged_q_lambda_target(
            cfg.logged_q_lambda_target_ema
        )

    result = {
        "pg_loss": float(np.mean(pg_losses)) if pg_losses else 0.0,
        "v_loss": float(np.mean(v_losses)) if v_losses else 0.0,
        "aux_loss": float(np.mean(aux_losses)) if aux_losses else 0.0,
        "future_loss": float(np.mean(fut_losses)) if fut_losses else 0.0,
        "money_loss": float(np.mean(money_losses)) if money_losses else 0.0,
        "bc_loss": float(np.mean(bc_losses)) if bc_losses else 0.0,
        "ante_loss": float(np.mean(ante_losses)) if ante_losses else 0.0,
        "endless_loss": float(np.mean(endless_losses)) if endless_losses else 0.0,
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
        "successor_loss": float(np.mean(succ_losses)) if succ_losses else 0.0,
        "world_model_loss": float(np.mean(world_losses)) if world_losses else 0.0,
        "inverse_dynamics_loss": (
            float(np.mean(inverse_losses)) if inverse_losses else 0.0
        ),
        "inverse_dynamics_acc": (
            float(np.mean(inverse_accs)) if inverse_accs else 0.0
        ),
        "inverse_dynamics_top5": (
            float(np.mean(inverse_top5s)) if inverse_top5s else 0.0
        ),
        "inverse_dynamics_confidence": (
            float(np.mean(inverse_confidences))
            if inverse_confidences
            else 0.0
        ),
        "inverse_dynamics_entropy": (
            float(np.mean(inverse_entropies)) if inverse_entropies else 0.0
        ),
        "inverse_dynamics_u_cur_norm": (
            float(np.mean(inverse_u_cur_norms))
            if inverse_u_cur_norms
            else 0.0
        ),
        "inverse_dynamics_u_next_norm": (
            float(np.mean(inverse_u_next_norms))
            if inverse_u_next_norms
            else 0.0
        ),
        "logged_q_lambda_loss": (
            float(np.mean(logged_q_losses)) if logged_q_losses else 0.0
        ),
        "logged_q_lambda_baseline_loss": (
            float(np.mean(logged_q_v_losses)) if logged_q_v_losses else 0.0
        ),
        "logged_q_lambda_target_mean": float(q_target_info["target_mean"]),
        "logged_q_lambda_target_std": float(q_target_info["target_std"]),
        "logged_q_lambda_target_clip_fraction": float(
            q_target_info["target_clip_fraction"]
        ),
        "logged_q_lambda_target_valid_fraction": float(
            q_target_info["target_valid_fraction"]
        ),
        "logged_q_lambda_ratio_mean": float(q_target_info["ratio_mean"]),
        "logged_q_lambda_ratio_clipped_fraction": float(
            q_target_info["ratio_clipped_fraction"]
        ),
        "logged_q_lambda_advantage_std": (
            float(np.mean(logged_q_adv_stds)) if logged_q_adv_stds else 0.0
        ),
        "logged_q_lambda_residual_mean": (
            float(np.mean(logged_q_residual_means))
            if logged_q_residual_means
            else 0.0
        ),
        "logged_q_lambda_residual_abs": (
            float(np.mean(logged_q_residual_abs))
            if logged_q_residual_abs
            else 0.0
        ),
        "rudder_credit_alpha": (
            float(
                torch.tanh(raw_model.rudder_credit_alpha.detach().float())
                .item()
            )
            if cfg.rudder_credit_dim > 0
            else 0.0
        ),
        "rudder_credit_return_loss": (
            float(np.mean(rudder_return_losses))
            if rudder_return_losses
            else 0.0
        ),
        "rudder_credit_alpha_loss": (
            float(np.mean(rudder_alpha_losses))
            if rudder_alpha_losses
            else 0.0
        ),
        "rudder_credit_alpha_corr": (
            float(np.mean(rudder_alpha_corrs))
            if rudder_alpha_corrs
            else 0.0
        ),
        "rudder_credit_contribution_abs": (
            float(
                buf.rudder_centered_contribution[
                    buf.rudder_return_mask
                ].abs().mean().item()
            )
            if cfg.rudder_credit_dim > 0
            and bool(buf.rudder_return_mask.any())
            else 0.0
        ),
        "rudder_credit_valid_fraction": (
            float(buf.rudder_return_mask.float().mean().item())
            if cfg.rudder_credit_dim > 0
            else 0.0
        ),
        "rudder_credit_segment_count": (
            float(
                (
                    buf.rudder_return_mask
                    & build_rudder_credit_targets(
                        buf.rewards,
                        buf.dones,
                        buf.world_model_valid,
                        target_clip=float(cfg.rudder_credit_target_clip),
                    )[2]
                )
                .sum()
                .item()
            )
            if cfg.rudder_credit_dim > 0
            else 0.0
        ),
        "quantile_risk_loss": (
            float(np.mean(quantile_losses)) if quantile_losses else 0.0
        ),
        "quantile_risk_baseline_loss": (
            float(np.mean(quantile_baseline_losses))
            if quantile_baseline_losses
            else 0.0
        ),
        "quantile_risk_cal_error": (
            float(np.mean(quantile_cal_errors))
            if quantile_cal_errors
            else 0.0
        ),
        "quantile_risk_tail_width": (
            float(np.mean(quantile_tail_widths))
            if quantile_tail_widths
            else 0.0
        ),
        "hindsight_loss": (
            float(np.mean(hindsight_losses)) if hindsight_losses else 0.0
        ),
        "hindsight_q_loss": (
            float(np.mean(hindsight_q_losses)) if hindsight_q_losses else 0.0
        ),
        "hindsight_v_loss": (
            float(np.mean(hindsight_v_losses)) if hindsight_v_losses else 0.0
        ),
        "diffusion_refiner_loss": (
            float(np.mean(diffusion_refiner_losses))
            if diffusion_refiner_losses
            else 0.0
        ),
        "autoregressive_subset_loss": (
            float(np.mean(autoregressive_subset_losses))
            if autoregressive_subset_losses
            else 0.0
        ),
        "autoregressive_subset_size_entropy": (
            float(np.mean(autoregressive_subset_size_entropies))
            if autoregressive_subset_size_entropies
            else 0.0
        ),
        "autoregressive_subset_pointer_entropy": (
            float(np.mean(autoregressive_subset_pointer_entropies))
            if autoregressive_subset_pointer_entropies
            else 0.0
        ),
        "masked_entity_reconstruction_loss": (
            float(np.mean(masked_entity_reconstruction_losses))
            if masked_entity_reconstruction_losses
            else 0.0
        ),
        "masked_entity_reconstruction_vicreg_loss": (
            float(np.mean(masked_entity_reconstruction_vicreg_losses))
            if masked_entity_reconstruction_vicreg_losses
            else 0.0
        ),
        "masked_entity_reconstruction_mask_fraction": (
            float(np.mean(masked_entity_reconstruction_mask_fractions))
            if masked_entity_reconstruction_mask_fractions
            else 0.0
        ),
        "masked_entity_reconstruction_hand_loss": (
            float(np.mean(masked_entity_reconstruction_hand_losses))
            if masked_entity_reconstruction_hand_losses
            else 0.0
        ),
        "masked_entity_reconstruction_joker_loss": (
            float(np.mean(masked_entity_reconstruction_joker_losses))
            if masked_entity_reconstruction_joker_losses
            else 0.0
        ),
        "masked_entity_reconstruction_other_loss": (
            float(np.mean(masked_entity_reconstruction_other_losses))
            if masked_entity_reconstruction_other_losses
            else 0.0
        ),
        "option_router_loss": (
            float(np.mean(option_router_losses))
            if option_router_losses
            else 0.0
        ),
        "option_termination_loss": (
            float(np.mean(option_termination_losses))
            if option_termination_losses
            else 0.0
        ),
        "option_termination_prob": (
            float(np.mean(option_termination_probs))
            if option_termination_probs
            else 0.0
        ),
        "option_switch_rate": (
            float(np.mean(option_switch_rates))
            if option_switch_rates
            else 0.0
        ),
        "temporal_cpc_loss": float(np.mean(cpc_losses)) if cpc_losses else 0.0,
        "temporal_cpc_acc": float(np.mean(cpc_accs)) if cpc_accs else 0.0,
        "temporal_cpc_pos_cos": float(np.mean(cpc_pos_cos)) if cpc_pos_cos else 0.0,
        "temporal_memory_norm": float(np.mean(temporal_norms)) if temporal_norms else 0.0,
        "temporal_memory_update_norm": (
            float(np.mean(temporal_updates)) if temporal_updates else 0.0
        ),
        "temporal_memory_saturation": (
            float(np.mean(temporal_saturations)) if temporal_saturations else 0.0
        ),
        "temporal_memory_retention_cos": (
            float(np.mean(temporal_retentions)) if temporal_retentions else 0.0
        ),
        "local_trajectory_out_l2": (
            float(raw_model.local_trajectory_out.weight.detach().norm().item())
            if cfg.local_trajectory_dim > 0
            else 0.0
        ),
        "selective_ssm_norm": float(np.mean(selective_norms)) if selective_norms else 0.0,
        "selective_ssm_update_norm": (
            float(np.mean(selective_updates)) if selective_updates else 0.0
        ),
        "selective_ssm_saturation": (
            float(np.mean(selective_saturations)) if selective_saturations else 0.0
        ),
        "selective_ssm_retention_cos": (
            float(np.mean(selective_retentions)) if selective_retentions else 0.0
        ),
        "associative_memory_norm": (
            float(np.mean(associative_norms)) if associative_norms else 0.0
        ),
        "associative_memory_update_norm": (
            float(np.mean(associative_updates))
            if associative_updates
            else 0.0
        ),
        "associative_memory_saturation": (
            float(np.mean(associative_saturations))
            if associative_saturations
            else 0.0
        ),
        "associative_memory_retention_cos": (
            float(np.mean(associative_retentions))
            if associative_retentions
            else 0.0
        ),
        "early_stop": 1.0 if early_stopped else 0.0,
    }
    if succ_feature_batches:
        feature_means = torch.stack(succ_feature_batches).mean(dim=0)
        for name, value in zip(SUCCESSOR_FEATURE_NAMES, feature_means):
            result[f"successor_feature_loss_{name}"] = float(value.item())
    if world_feature_batches:
        feature_means = torch.stack(world_feature_batches).mean(dim=0)
        for name, value in zip(PUBLIC_WORLD_MODEL_FEATURE_NAMES, feature_means):
            result[f"world_model_feature_loss_{name}"] = float(value.item())
    if hindsight_brier_batches:
        brier_means = torch.stack(hindsight_brier_batches).mean(dim=0)
        pos_means = torch.stack(hindsight_pos_batches).mean(dim=0)
        std_means = torch.stack(hindsight_adv_std_batches).mean(dim=0)
        for goal, brier, pos, adv_std in zip(
            HINDSIGHT_GOAL_VALUES, brier_means, pos_means, std_means
        ):
            tag = str(int(goal))
            result[f"hindsight_brier_goal_{tag}"] = float(brier.item())
            result[f"hindsight_pos_rate_goal_{tag}"] = float(pos.item())
            result[f"hindsight_adv_std_goal_{tag}"] = float(adv_std.item())
    utility = getattr(raw_model, "successor_future_play_utility", None)
    if isinstance(utility, torch.Tensor):
        result["successor_utility_l2"] = float(utility.detach().float().norm().item())
        result["successor_bias_abs"] = float(
            raw_model.successor_future_play_bias.detach().float().abs().item()
        )
    world_utility = getattr(raw_model, "public_world_model_utility", None)
    if isinstance(world_utility, torch.Tensor):
        result["world_model_utility_l2"] = float(
            world_utility.detach().float().norm().item()
        )
        result["world_model_bias_abs"] = float(
            raw_model.public_world_model_bias.detach().float().abs().item()
        )
    replanning_gate = getattr(
        raw_model, "q_guided_replanning_gate", None
    )
    if isinstance(replanning_gate, torch.Tensor):
        result["q_guided_replanning_gate"] = float(
            torch.tanh(replanning_gate.detach().float()).item()
        )
        score_l2 = sum(
            float(p.detach().float().norm().item())
            for name, p in raw_model.named_parameters()
            if name.startswith("q_guided_replanning_score.")
        )
        result["q_guided_replanning_score_l2"] = score_l2
    cpc_out = getattr(raw_model, "temporal_cpc_out", None)
    if isinstance(cpc_out, torch.nn.Linear):
        result["temporal_cpc_out_l2"] = float(
            cpc_out.weight.detach().float().norm().item()
        )
    inverse_gate = getattr(raw_model, "inverse_dynamics_gate", None)
    if isinstance(inverse_gate, torch.Tensor):
        result["inverse_dynamics_gate"] = float(
            torch.tanh(inverse_gate.detach().float()).item()
        )
        result["inverse_dynamics_action_embed_l2"] = float(
            raw_model.inverse_dynamics_action_proj.weight.detach()
            .float()
            .norm()
            .item()
        )
        result["inverse_dynamics_inv_proj_l2"] = float(
            raw_model.inverse_dynamics_inv_proj[0].weight.detach()
            .float()
            .norm()
            .item()
        )
    logged_q_gate = getattr(raw_model, "logged_q_lambda_gate", None)
    if isinstance(logged_q_gate, torch.Tensor):
        result["logged_q_lambda_gate"] = float(
            torch.tanh(logged_q_gate.detach().float()).item()
        )
        result["logged_q_lambda_out_l2"] = float(
            raw_model.logged_q_lambda_q_head[-1]
            .weight.detach().float().norm().item()
        )
        result["logged_q_lambda_v_l2"] = float(
            raw_model.logged_q_lambda_v_head.weight.detach().float().norm().item()
        )
    quantile_gate = getattr(raw_model, "quantile_risk_gate", None)
    if isinstance(quantile_gate, torch.Tensor):
        result["quantile_risk_gate"] = float(
            torch.tanh(quantile_gate.detach().float()).item()
        )
        result["quantile_risk_out_l2"] = float(
            raw_model.quantile_risk_play_head[-1]
            .weight.detach().float().norm().item()
        )
    assoc_lambda = getattr(
        raw_model, "associative_delta_lambda_logit", None
    )
    if isinstance(assoc_lambda, torch.Tensor):
        result["associative_memory_lambda_mean"] = float(
            torch.sigmoid(assoc_lambda.detach().float()).mean().item()
        )
        assoc_out = getattr(raw_model, "associative_delta_out", None)
        if isinstance(assoc_out, torch.nn.Linear):
            result["associative_memory_out_l2"] = float(
                assoc_out.weight.detach().float().norm().item()
            )
    hindsight_gate = getattr(raw_model, "hindsight_goal_gate", None)
    if isinstance(hindsight_gate, torch.Tensor):
        gate_values = torch.tanh(hindsight_gate.detach().float())
        for goal, value in zip(HINDSIGHT_GOAL_VALUES, gate_values):
            result[f"hindsight_goal_gate_{int(goal)}"] = float(value.item())
        result["hindsight_goal_gate_l2"] = float(gate_values.norm().item())
    diffusion_gate = getattr(raw_model, "diffusion_refiner_gate", None)
    if isinstance(diffusion_gate, torch.Tensor):
        result["diffusion_refiner_gate"] = float(
            torch.tanh(diffusion_gate.detach().float()).mean().item()
        )
    autoregressive_gate = getattr(
        raw_model, "autoregressive_subset_gate", None
    )
    if isinstance(autoregressive_gate, torch.Tensor):
        result["autoregressive_subset_gate"] = float(
            torch.tanh(autoregressive_gate.detach().float()).item()
        )
    mera_out = getattr(
        raw_model, "masked_entity_reconstruction_policy_out", None
    )
    if isinstance(mera_out, torch.nn.Linear):
        result["masked_entity_reconstruction_out_l2"] = float(
            mera_out.weight.detach().float().norm().item()
        )
    return result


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
        if cfg.endless_train and cfg.post_win_reward_coef > 0.0:
            # [v4 fix] 无尽模式会把回报推过 9.0：打完 8 底注 ≈9.04，之后每清一个胜后底注
            # 再 +≈0.73（盲/底注 milestone 0.57 + 分数余量 0.06 + 胜后奖励系数），
            # 最多 (post_win_ante_cap - 8) 级 ⇒ cap=10 时上界 ≈10.5。
            # 老代码值域仍写 9.0 ⇒ hl_gauss_probs 直接把目标 clamp 掉，值头学不到尾部。
            v_max = max(
                v_max,
                # round(…, 6)：9.04 + 0.73*2 + 1.0 的浮点结果是 11.499999999999998，
                # 直接写进 model_config 会让续训时 `{'value_max': (11.5, 11.499999999999998)}` 判不一致。
                round(9.04 + _per_ante_reward(cfg) * max(0, int(cfg.post_win_ante_cap) - 8) + 1.0, 6),
            )
    elif cfg.reward_mode == "milestone":
        v_min, v_max = -0.5, 8.2
    else:
        v_min, v_max = -0.2, 1.2
    # 显式覆盖优先（NULL = 自动值）
    if cfg.value_min is not None:
        v_min = float(cfg.value_min)
    if cfg.value_max is not None:
        v_max = float(cfg.value_max)
    return float(v_min), float(v_max)


def _per_ante_reward(cfg: Any) -> float:
    """每多打一个底注大约多拿多少回报（milestone_ante + 胜后奖励），用于估算回报上界。

    0.57 = 小盲 0.10 + 大盲 0.10 + Boss (0.10 + 0.15) + 过底注 0.12；
    0.06 = 3 个盲注各 0.02 的分数余量（env 里 log2 项已 clamp 到 ≤1）；
    再加胜后奖励 `post_win_reward_coef`（每级 +1×系数）。
    """
    return 0.57 + 0.06 + max(0.0, float(cfg.post_win_reward_coef))


# [v4 · 冻结审计] `BalatroEntityNet` 里「只为某个损失/基线服务」的参数前缀；剩下的都算
# 共享主干（embedding / blocks / norm / priv_proj / boss_emb …）。
_OUTPUT_HEADS = (
    "meta_head.",
    "target_ctrl_head.",
    "buy_shop_head.",
    "voucher_head.",
    "booster_head.",
    "pack_head.",
    "sell_joker_head.",
    "consumable_head.",
    "target_card_head.",
    "swap_joker_head.",
    "swap_hand_head.",
    "v_tac_head.",
    "v_mac_head.",
    "aux_head.",
    "future_play.",
    "future_disc.",
    "fut_",
    "autoregressive_subset_",
    "successor_future_",
    "public_world_model_",
    "q_guided_replanning_",
    "inverse_dynamics_",
    "logged_q_lambda_",
    "quantile_risk_",
    "play_sub_proj.",
    "play_prev_proj.",
    "play_cls_proj.",
    "play_out.",
    "play_attn_gate",
    "disc_sub_proj.",
    "disc_kept_proj.",
    "disc_cls_proj.",
    "disc_out.",
    "disc_attn_gate",
)


def post_win_ante_gain(
    last_ante: int, ante_now: int, won_reached: bool, ante_cap: int
) -> tuple[int, int]:
    """胜后（通关 ante 8 之后）奖励的级数，返回 `(级数, 新的 last_ante)`。

    [v4 fix] `--post-win-ante-cap` 以前是个死参数（只在 TrainConfig 里定义、在 argparse
    里传参，0 处使用）⇒ 胜后奖励会一路给到 ante 12、13… 现在它真的封顶：

    - 只有已经通关（`won_reached`）之后才记胜后进度；通关那一下把 `last_ante` 归位到 9
      （通关 = 过完 ante 8 的 Boss），免得把通关本身重复算成胜后进度。
    - 只有 ante 上升、且 `ante_now <= cap + 1` 才给奖励 ⇒ `cap=10` 时最多两级
      （进 ante 10 / 进 ante 11），与 aux 的 endless 标签 `min(2, ep_ante-9)` 对齐。
    """
    if won_reached and last_ante < 9:
        last_ante = 9
    gained = 0
    if won_reached and ante_now > last_ante and ante_now <= int(ante_cap) + 1:
        gained = min(2, ante_now - last_ante)
    return gained, ante_now


def frozen_loss_report(
    cfg: Any, model: "torch.nn.Module", prefixes: tuple[str, ...]
) -> list[str]:
    """列出「系数非 0 但梯度无处可去」的损失项（v4 审计修复）。

    只有 `--trainable-prefixes` 冻住一部分参数时才可能发生：v4 长链只训 7 个宏观动作头
    时，`aux_coef / future_coef / money_coef / ante_aux_coef / endless_aux_coef` 与
    `v_loss` 照样算得出数、照样写进 metrics.jsonl，但它们的参数（aux_head / fut_* /
    v_tac_head / v_mac_head）和共享主干全被冻在初始值上 ⇒ 那些数只是噪声，模型并没有在
    学「无尽价值 / 未来价值 / 胜率」这些目标。返回需要提示的条目（空列表 = 全部有效）。
    """
    names = [name for name, _ in model.named_parameters()]
    trainable = {name for name in names if any(name.startswith(p) for p in prefixes)}
    # 主干（非输出头）只要有一块是活的，任何损失都能顺梯度影响主干
    backbone_live = any(n in trainable for n in names if not n.startswith(_OUTPUT_HEADS))

    def _live(head_prefixes: tuple[str, ...]) -> bool:
        if backbone_live:
            return True
        return any(n in trainable for n in names if n.startswith(head_prefixes))

    inert: list[str] = []
    for field, head_prefixes in (
        ("aux_coef", ("aux_head.",)),
        (
            "future_coef",
            (
                "fut_",
                "future_play.",
                "future_disc.",
                "successor_future_",
                "public_world_model_",
                "quantile_risk_",
    "hindsight_goal_",
            ),
        ),
        ("successor_future_coef", ("successor_future_",)),
        ("public_world_model_coef", ("public_world_model_",)),
        ("inverse_dynamics_coef", ("inverse_dynamics_",)),
        ("logged_q_lambda_coef", ("logged_q_lambda_",)),
        ("rudder_credit_coef", ("rudder_credit_",)),
        ("temporal_cpc_coef", ("temporal_cpc_",)),
        ("quantile_risk_coef", ("quantile_risk_",)),
        ("hindsight_goal_coef", ("hindsight_goal_",)),
        ("diffusion_refiner_coef", ("diffusion_refiner_",)),
        ("option_critic_coef", ("option_critic_",)),
        ("autoregressive_subset_coef", ("autoregressive_subset_",)),
        (
            "masked_entity_reconstruction_coef",
            ("masked_entity_reconstruction_",),
        ),
        ("money_coef", ("aux_head.",)),
        ("ante_aux_coef", ("aux_head.",)),
        ("endless_aux_coef", ("aux_head.",)),
    ):
        coef = float(getattr(cfg, field, 0.0) or 0.0)
        if coef > 0.0 and not _live(head_prefixes):
            inert.append(f"{field}={coef:g}")
    if not _live(("v_tac_head.", "v_mac_head.")):
        inert.append("v_loss(v_tac/v_mac 冻结：优势仍用旧基线)")
    return inert


def train(cfg: TrainConfig) -> dict[str, float]:
    """Run the full Two-Timescale SMDP PPO training loop."""
    if int(cfg.selective_ssm_memory_dim) < 0:
        raise ValueError("selective_ssm_memory_dim must be non-negative")
    if cfg.temporal_memory_dim > 0 and int(cfg.selective_ssm_memory_dim) > 0:
        raise ValueError(
            "temporal_memory_dim and selective_ssm_memory_dim are mutually exclusive"
        )
    if int(cfg.associative_delta_memory_dim) < 0:
        raise ValueError("associative_delta_memory_dim must be non-negative")
    if int(cfg.associative_delta_memory_dim) > 0 and (
        cfg.temporal_memory_dim > 0 or int(cfg.selective_ssm_memory_dim) > 0
    ):
        raise ValueError(
            "associative_delta_memory_dim is mutually exclusive with "
            "temporal_memory_dim and selective_ssm_memory_dim"
        )
    if int(cfg.associative_delta_memory_dim) > 0 and cfg.async_rollout:
        raise ValueError(
            "associative delta memory requires synchronous rollout so every "
            "stored pre-step matrix aligns with one behavior policy snapshot"
        )
    if int(cfg.selective_ssm_memory_dim) > 0 and cfg.async_rollout:
        raise ValueError(
            "selective SSM memory requires synchronous rollout so each stored "
            "pre-step state aligns with one behavior policy snapshot"
        )
    if int(cfg.option_critic_options) not in (0, 4):
        raise ValueError("option_critic_options must be 0 or 4")
    if float(cfg.option_critic_coef) < 0.0:
        raise ValueError("option_critic_coef must be non-negative")
    if int(cfg.option_critic_options) > 0 and cfg.async_rollout:
        raise ValueError(
            "option critic requires synchronous rollout so the carried option "
            "and router behavior log-prob stay aligned with one policy snapshot"
        )
    if cfg.temporal_memory_dim > 0 and cfg.async_rollout:
        raise ValueError(
            "temporal_memory currently requires synchronous rollout so the "
            "per-environment pre-step state stays aligned with one policy snapshot"
        )
    if int(cfg.local_trajectory_dim) < 0:
        raise ValueError("local_trajectory_dim must be non-negative")
    if int(cfg.local_trajectory_dim) > 0 and cfg.async_rollout:
        raise ValueError(
            "local trajectory transformer requires synchronous rollout so "
            "its behavior token window aligns with one policy snapshot"
        )
    if cfg.temporal_cpc_dim > 0 and cfg.async_rollout:
        raise ValueError(
            "temporal CPC requires synchronous rollout so every stored public "
            "latent aligns with the same behavior policy snapshot"
        )
    if cfg.episodic_success_memory and cfg.async_rollout:
        raise ValueError(
            "episodic success memory requires synchronous rollout so saved "
            "retrieval and the fixed bank snapshot share one behavior policy"
        )
    if cfg.hindsight_goal_dim > 0 and cfg.async_rollout:
        raise ValueError(
            "hindsight goal advantage requires synchronous rollout so completed "
            "episode labels and behavior states share one policy snapshot"
        )
    if cfg.episodic_memory_top_k < 1:
        raise ValueError("episodic_memory_top_k must be positive")
    if cfg.episodic_memory_capacity < cfg.episodic_memory_top_k:
        raise ValueError(
            "episodic_memory_capacity must be at least episodic_memory_top_k"
        )
    if cfg.temporal_cpc_dim < 0:
        raise ValueError("temporal_cpc_dim must be non-negative")
    if cfg.temporal_cpc_horizon < 1:
        raise ValueError("temporal_cpc_horizon must be positive")
    if cfg.temporal_cpc_coef < 0.0:
        raise ValueError("temporal_cpc_coef must be non-negative")
    if cfg.quantile_risk_dim < 0:
        raise ValueError("quantile_risk_dim must be non-negative")
    if cfg.quantile_risk_coef < 0.0:
        raise ValueError("quantile_risk_coef must be non-negative")
    if int(cfg.masked_entity_reconstruction_dim) < 0:
        raise ValueError(
            "masked_entity_reconstruction_dim must be non-negative"
        )
    if int(cfg.masked_entity_reconstruction_heads) <= 0:
        raise ValueError(
            "masked_entity_reconstruction_heads must be positive"
        )
    if int(cfg.masked_entity_reconstruction_dim) > 0 and (
        int(cfg.masked_entity_reconstruction_dim)
        % int(cfg.masked_entity_reconstruction_heads)
        != 0
    ):
        raise ValueError(
            "masked_entity_reconstruction_heads must divide "
            "masked_entity_reconstruction_dim"
        )
    if not 0.0 < float(cfg.masked_entity_reconstruction_ratio) < 1.0:
        raise ValueError(
            "masked_entity_reconstruction_ratio must be in (0, 1)"
        )
    if float(cfg.masked_entity_reconstruction_coef) < 0.0:
        raise ValueError(
            "masked_entity_reconstruction_coef must be non-negative"
        )
    if int(cfg.logged_q_lambda_dim) < 0:
        raise ValueError("logged_q_lambda_dim must be non-negative")
    if int(cfg.logged_q_lambda_dim) not in (0, 64):
        raise ValueError("logged_q_lambda_dim must be 0 or the fixed 64")
    if float(cfg.logged_q_lambda_coef) < 0.0:
        raise ValueError("logged_q_lambda_coef must be non-negative")
    if not (0.0 <= float(cfg.logged_q_lambda_trace) <= 1.0):
        raise ValueError("logged_q_lambda_trace must be in [0, 1]")
    if float(cfg.logged_q_lambda_ratio_clip) <= 0.0:
        raise ValueError("logged_q_lambda_ratio_clip must be positive")
    if float(cfg.logged_q_lambda_target_clip) <= 0.0:
        raise ValueError("logged_q_lambda_target_clip must be positive")
    if int(cfg.rudder_credit_dim) < 0:
        raise ValueError("rudder_credit_dim must be non-negative")
    if int(cfg.rudder_credit_dim) not in (0, 32):
        raise ValueError("rudder_credit_dim must be 0 or the fixed 32")
    if float(cfg.rudder_credit_coef) < 0.0:
        raise ValueError("rudder_credit_coef must be non-negative")
    if float(cfg.rudder_credit_target_clip) <= 0.0:
        raise ValueError("rudder_credit_target_clip must be positive")
    if float(cfg.rudder_credit_alpha_reg) < 0.0:
        raise ValueError("rudder_credit_alpha_reg must be non-negative")
    if not (0.0 <= float(cfg.logged_q_lambda_target_ema) <= 1.0):
        raise ValueError("logged_q_lambda_target_ema must be in [0, 1]")
    if cfg.logged_q_lambda_dim > 0 and cfg.async_rollout:
        raise ValueError(
            "logged Q(lambda) requires synchronous rollout so stored target "
            "values align with one behavior snapshot"
        )
    if int(cfg.autoregressive_subset_dim) < 0:
        raise ValueError("autoregressive_subset_dim must be non-negative")
    if int(cfg.autoregressive_subset_dim) not in (0, 32):
        raise ValueError("autoregressive_subset_dim must be 0 or the fixed 32")
    if float(cfg.autoregressive_subset_coef) < 0.0:
        raise ValueError("autoregressive_subset_coef must be non-negative")
    if cfg.hindsight_goal_dim < 0:
        raise ValueError("hindsight_goal_dim must be non-negative")
    if cfg.hindsight_goal_coef < 0.0:
        raise ValueError("hindsight_goal_coef must be non-negative")
    if cfg.diffusion_refiner_dim < 0:
        raise ValueError("diffusion_refiner_dim must be non-negative")
    if cfg.diffusion_refiner_top_k < 2 or cfg.diffusion_refiner_top_k > NUM_SUBSETS:
        raise ValueError("diffusion_refiner_top_k must be in [2, NUM_SUBSETS]")
    if not 1 <= cfg.diffusion_refiner_steps <= HAND_WINDOW:
        raise ValueError(
            "diffusion_refiner_steps must be in [1, HAND_WINDOW]"
        )
    if cfg.diffusion_refiner_coef < 0.0:
        raise ValueError("diffusion_refiner_coef must be non-negative")
    if cfg.node_action_trees < 0:
        raise ValueError("node_action_trees must be non-negative")
    if cfg.node_action_trees not in (0, 8):
        raise ValueError("node_action_trees must be 0 or the fixed 8")
    if cfg.node_action_trees > 0 and cfg.node_action_depth != 4:
        raise ValueError("node_action_depth must be the fixed 4")
    if cfg.temporal_cpc_temperature <= 0.0:
        raise ValueError("temporal_cpc_temperature must be positive")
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
    # [v4 fix] 值域打一行日志：续训对不上 model_config 时能立刻看出来是哪边改了
    print(
        f"[value] HL-Gauss 值域=[{v_min:g}, {v_max:g}] "
        f"(reward_mode={cfg.reward_mode}, endless={cfg.endless_train}, "
        f"cap={cfg.post_win_ante_cap}, post_win_coef={cfg.post_win_reward_coef:g})",
        flush=True,
    )
    if cfg.endless_train:
        # [v4 fix] 无尽模式会把回报推过 HL-Gauss 值域上界（值域是 model_config 的一部分，
        # 中途改会续训失败）。这里把估算上界打出来：9.04 = 8 底注(0.57+0.06 余量 ×8) 打满
        # + 4.0 通关；每多打一个底注再多 ~0.63 + post_win_reward_coef。
        _levels = max(0, int(cfg.post_win_ante_cap) - 8)
        _bound = 9.04 + _per_ante_reward(cfg) * float(_levels)
        if _bound > float(v_max) + 0.05:
            print(
                f"[v4 warn] endless 回报上界 ≈ {_bound:.2f} > 值域上界 {v_max:g}"
                f"（cap={cfg.post_win_ante_cap} ⇒ 胜后最多 {_levels} 级）："
                f"超出的目标会被 hl_gauss_probs clamp 掉，值头/aux 的尾部学不到。"
                f"自动值域已经会覆盖这个上界；这行说明 --value-max 被显式设小了，"
                f"或者你在续训一个老 model_config（值域不能中途改）。",
                flush=True,
            )
    mcfg = ModelConfig(
        d_model=cfg.d_model,
        n_layers=cfg.n_layers,
        n_heads=cfg.n_heads,
        d_ff=cfg.d_ff,
        d_subset=cfg.d_subset,
        value_min=v_min,
        value_max=v_max,
        # [v4 fix · warm start] None ⇒ 保持默认 64；显式给值就按它建（换值域时按 bin 宽不变算）
        **({"num_value_bins": int(cfg.value_bins)} if cfg.value_bins else {}),
        pool_max=bool(cfg.pool_max),  # [v3.3] 结构开关（model_config 的一部分 ⇒ 中途不能改）
        gated_set_statistics=bool(cfg.gated_set_statistics),
        sub_attn=bool(cfg.sub_attn),
        sub_attn_learned_qkv=bool(cfg.sub_attn_learned_qkv),
        sub_attn_slot_gates=bool(cfg.sub_attn_slot_gates),
        sub_attn_post_fusion=bool(cfg.sub_attn_post_fusion),
        sub_attn_dual_injection=bool(cfg.sub_attn_dual_injection),
        sub_attn_learnable_temp=bool(cfg.sub_attn_learnable_temp),
        lora_rank=int(cfg.lora_rank),
        lora_alpha=float(cfg.lora_alpha),
        lora_targets=str(cfg.lora_targets),
        adapter_dim=int(cfg.adapter_dim),
        adapter_targets=str(cfg.adapter_targets),
        ia3_enabled=bool(cfg.ia3_enabled),
        dora_rank=int(cfg.dora_rank),
        dora_alpha=float(cfg.dora_alpha),
        dora_targets=str(cfg.dora_targets),
        gated_residual=bool(cfg.gated_residual),
        gated_residual_targets=str(cfg.gated_residual_targets),
        extra_zero_block=bool(cfg.extra_zero_block),
        phase_residual_gating=bool(cfg.phase_residual_gating),
        history_adapter_dim=int(cfg.history_adapter_dim),
        candidate_attn_queries=int(cfg.candidate_attn_queries),
        top_candidate_attn_k=int(cfg.top_candidate_attn_k),
        pairwise_difference_dim=int(cfg.pairwise_difference_dim),
        pairwise_difference_top_k=int(cfg.pairwise_difference_top_k),
        shared_candidate_projection_dim=int(cfg.shared_candidate_projection_dim),
        counterfactual_compare_dim=int(cfg.counterfactual_compare_dim),
        counterfactual_future=bool(cfg.counterfactual_future),
        candidate_isab_dim=int(cfg.candidate_isab_dim),
        candidate_isab_inducing=int(cfg.candidate_isab_inducing),
        slot_attention_slots=int(cfg.slot_attention_slots),
        slot_attention_iterations=int(cfg.slot_attention_iterations),
        play_recurrent_refine_dim=int(cfg.play_recurrent_refine_dim),
        phase_mlp_expert_dim=int(cfg.phase_mlp_expert_dim),
        phase_film_routes=int(cfg.phase_film_routes),
        phase_film_trunk_dim=int(cfg.phase_film_trunk_dim),
        mixture_of_depths=bool(cfg.mixture_of_depths),
        mod_capacity=float(cfg.mod_capacity),
        mod_max_skips=int(cfg.mod_max_skips),
        phase_logit_residual_dim=int(cfg.phase_logit_residual_dim),
        phase_head_lora_rank=int(cfg.phase_head_lora_rank),
        phase_head_lora_alpha=float(cfg.phase_head_lora_alpha),
        phase_critic_residual_dim=int(cfg.phase_critic_residual_dim),
        card_subset_value_dim=int(cfg.card_subset_value_dim),
        extra_parallel_attn_heads=int(cfg.extra_parallel_attn_heads),
        attention_head_gate=bool(cfg.attention_head_gate),
        hierarchical_family_gate=bool(cfg.hierarchical_family_gate),
        availability_family_router=bool(cfg.availability_family_router),
        family_evidence_router=bool(cfg.family_evidence_router),
        family_entity_attn=bool(cfg.family_entity_attn),
        card_role_head_dim=int(cfg.card_role_head_dim),
        card_role_future_dim=int(cfg.card_role_future_dim),
        play_card_joker_graph_dim=int(cfg.play_card_joker_graph_dim),
        pointer_subset_dim=int(cfg.pointer_subset_dim),
        subset_pair_interaction_dim=int(cfg.subset_pair_interaction_dim),
        subset_hypergraph_dim=int(cfg.subset_hypergraph_dim),
        play_preview_film_dim=int(cfg.play_preview_film_dim),
        preview_threshold_utility_dim=int(cfg.preview_threshold_utility_dim),
        public_risk_dueling_dim=int(cfg.public_risk_dueling_dim),
        preview_moe_dim=int(cfg.preview_moe_dim),
        successor_future_dim=int(cfg.successor_future_dim),
        public_world_model_dim=int(cfg.public_world_model_dim),
        q_guided_replanning_dim=int(cfg.q_guided_replanning_dim),
        q_guided_replanning_horizon=int(cfg.q_guided_replanning_horizon),
        q_guided_replanning_top_k=int(cfg.q_guided_replanning_top_k),
        q_guided_replanning_temperature=float(
            cfg.q_guided_replanning_temperature
        ),
        q_guided_replanning_gamma=float(cfg.q_guided_replanning_gamma),
        inverse_dynamics_dim=int(cfg.inverse_dynamics_dim),
        logged_q_lambda_dim=int(cfg.logged_q_lambda_dim),
        rudder_credit_dim=int(cfg.rudder_credit_dim),
        episodic_success_memory=bool(cfg.episodic_success_memory),
        temporal_cpc_dim=int(cfg.temporal_cpc_dim),
        quantile_risk_dim=int(cfg.quantile_risk_dim),
        hindsight_goal_dim=int(cfg.hindsight_goal_dim),
        diffusion_refiner_dim=int(cfg.diffusion_refiner_dim),
        diffusion_refiner_top_k=int(cfg.diffusion_refiner_top_k),
        diffusion_refiner_steps=int(cfg.diffusion_refiner_steps),
        node_action_trees=int(cfg.node_action_trees),
        node_action_depth=int(cfg.node_action_depth),
        causal_subset_energy_dim=int(cfg.causal_subset_energy_dim),
        autoregressive_subset_dim=int(cfg.autoregressive_subset_dim),
        tt_subset_bond=int(cfg.tt_subset_bond),
        loo_counterfactual_dim=int(cfg.loo_counterfactual_dim),
        hyperbolic_geometry_dim=int(cfg.hyperbolic_geometry_dim),
        task_hypernetwork_dim=int(cfg.task_hypernetwork_dim),
        subset_cardinality_calibration=bool(cfg.subset_cardinality_calibration),
        entity_pair_bias=bool(cfg.entity_pair_bias),
        public_win_family_slope=bool(cfg.public_win_family_slope),
        shared_ac_adapter_dim=int(cfg.shared_ac_adapter_dim),
        hand_summary_dim=int(cfg.hand_summary_dim),
        hand_summary_film=bool(cfg.hand_summary_film),
        cross_layer_highway_dim=int(cfg.cross_layer_highway_dim),
        cross_layer_memory_dim=int(cfg.cross_layer_memory_dim),
        temporal_memory_dim=int(cfg.temporal_memory_dim),
        selective_ssm_memory_dim=int(cfg.selective_ssm_memory_dim),
        local_trajectory_dim=int(cfg.local_trajectory_dim),
        local_trajectory_window=int(cfg.local_trajectory_window),
        local_trajectory_heads=int(cfg.local_trajectory_heads),
        local_trajectory_layers=int(cfg.local_trajectory_layers),
        masked_entity_reconstruction_dim=int(
            cfg.masked_entity_reconstruction_dim
        ),
        masked_entity_reconstruction_heads=int(
            cfg.masked_entity_reconstruction_heads
        ),
        masked_entity_reconstruction_ratio=float(
            cfg.masked_entity_reconstruction_ratio
        ),
        associative_delta_memory_dim=int(cfg.associative_delta_memory_dim),
        option_critic_options=int(cfg.option_critic_options),
        trunk_soft_moe_dim=int(cfg.trunk_soft_moe_dim),
        swiglu_residual_dim=int(cfg.swiglu_residual_dim),
        hyper_connection_streams=int(cfg.hyper_connection_streams),
        raw_entity_pma_skip_dim=int(cfg.raw_entity_pma_skip_dim),
    )
    raw_model = BalatroEntityNet(mcfg).to(device)
    if cfg.trainable_prefixes:
        prefixes = tuple(
            value.strip() for value in cfg.trainable_prefixes.split(",") if value.strip()
        )
        trainable_names = []
        for name, parameter in raw_model.named_parameters():
            enabled = any(name.startswith(prefix) for prefix in prefixes)
            parameter.requires_grad_(enabled)
            if enabled:
                trainable_names.append(name)
        if not trainable_names:
            raise SystemExit(f"no parameters matched --trainable-prefixes {prefixes}")
        print(
            f"[freeze] trainable prefixes={prefixes} params={len(trainable_names)}",
            flush=True,
        )
        # [v4 fix] 把「系数非 0 却通不到任何可训参数」的损失点名，别把它们的日志当学习信号
        _inert = frozen_loss_report(cfg, raw_model, prefixes)
        if _inert:
            print(
                "[freeze warn] 这些损失/基线在当前冻结下没有梯度（metrics 里只是噪声）："
                + ", ".join(_inert)
                + f"；想让它们真学起来，把对应前缀（如 aux_head.）加进 --trainable-prefixes",
                flush=True,
            )
    elif cfg.lora_rank > 0:
        # Local-only structural research: keep all pretrained parameters frozen
        # and expose only the newly injected attention adapters to PPO.
        trainable_names = []
        for name, parameter in raw_model.named_parameters():
            enabled = "lora_" in name or (
                bool(cfg.gated_residual) and "residual_gate" in name
            )
            parameter.requires_grad_(enabled)
            if enabled:
                trainable_names.append(name)
        print(
            f"[lora] rank={cfg.lora_rank} alpha={cfg.lora_alpha:g} "
            f"targets={cfg.lora_targets} trainable tensors={len(trainable_names)} "
            f"params={sum(raw_model.get_parameter(name).numel() for name in trainable_names)}",
            flush=True,
        )
    elif cfg.adapter_dim > 0:
        # Local-only non-LoRA structural control: freeze every pretrained
        # parameter and train only the sequential bottleneck adapters.
        trainable_names = []
        for name, parameter in raw_model.named_parameters():
            enabled = "adapter_" in name
            parameter.requires_grad_(enabled)
            if enabled:
                trainable_names.append(name)
        print(
            f"[adapter] dim={cfg.adapter_dim} targets={cfg.adapter_targets} "
            f"trainable tensors={len(trainable_names)} "
            f"params={sum(raw_model.get_parameter(name).numel() for name in trainable_names)}",
            flush=True,
        )
    elif cfg.ia3_enabled:
        # Local-only non-LoRA structural control: train only the activation
        # rescaling vectors (K, V and feed-forward hidden units).
        trainable_names = []
        for name, parameter in raw_model.named_parameters():
            enabled = "ia3_" in name
            parameter.requires_grad_(enabled)
            if enabled:
                trainable_names.append(name)
        print(
            f"[ia3] trainable tensors={len(trainable_names)} "
            f"params={sum(raw_model.get_parameter(name).numel() for name in trainable_names)}",
            flush=True,
        )
    elif cfg.dora_rank > 0:
        # Local-only DoRA control: train only magnitude and low-rank direction.
        trainable_names = []
        for name, parameter in raw_model.named_parameters():
            enabled = "dora_" in name
            parameter.requires_grad_(enabled)
            if enabled:
                trainable_names.append(name)
        print(
            f"[dora] rank={cfg.dora_rank} alpha={cfg.dora_alpha:g} "
            f"targets={cfg.dora_targets} trainable tensors={len(trainable_names)} "
            f"params={sum(raw_model.get_parameter(name).numel() for name in trainable_names)}",
            flush=True,
        )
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
        max_free_moves=cfg.max_free_moves,
        reward_mode=cfg.reward_mode,
        zero_previews=cfg.zero_previews,
        auto_reset=True,
        endless=cfg.endless_train,
        max_steps=10000 if cfg.endless_train else cfg.max_steps_per_ep,
        growth_shaping=cfg.growth_shaping,
        score_margin_coef=cfg.score_margin_coef,
    )
    buf = RolloutBuffer(
        cfg.rollout_steps,
        cfg.num_envs,
        pin_memory=(device.type == "cuda"),
        temporal_memory_dim=cfg.temporal_memory_dim,
        selective_ssm_memory_dim=cfg.selective_ssm_memory_dim,
        associative_delta_memory_dim=cfg.associative_delta_memory_dim,
        temporal_cpc_latent_dim=(
            cfg.d_model
            if (cfg.temporal_cpc_dim > 0 or cfg.inverse_dynamics_dim > 0)
            else 0
        ),
        local_trajectory_latent_dim=(
            cfg.d_model if cfg.local_trajectory_dim > 0 else 0
        ),
        episodic_memory_dim=(
            int(cfg.d_subset) if cfg.episodic_success_memory else 0
        ),
        episodic_memory_top_k=(
            cfg.episodic_memory_top_k if cfg.episodic_success_memory else 0
        ),
        logged_q_lambda_dim=cfg.logged_q_lambda_dim,
    )
    episodic_bank: EpisodicSuccessBank | None = None
    if cfg.episodic_success_memory:
        episodic_bank = EpisodicSuccessBank(
            capacity=cfg.episodic_memory_capacity,
            key_dim=int(cfg.d_subset),
        )
        if cfg.resume and "ckpt" in locals():
            assert isinstance(ckpt, dict)
            episodic_bank.load_payload(ckpt.get("episodic_success_bank"))
        print(
            f"[episodic] capacity={episodic_bank.capacity} top_k={cfg.episodic_memory_top_k} "
            f"entries={episodic_bank.size} writes={episodic_bank.write_count}",
            flush=True,
        )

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
    env_won_reached = np.zeros(cfg.num_envs, dtype=np.bool_)
    env_win_round = np.zeros(cfg.num_envs, dtype=np.float32)
    env_post_win_margin = np.zeros(cfg.num_envs, dtype=np.float32)
    env_last_ante = np.ones(cfg.num_envs, dtype=np.int32)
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
    # Exclude synthetic practice/reroll trajectories from hindsight labels.
    hindsight_synthetic_episode = np.zeros(cfg.num_envs, dtype=np.bool_)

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
    temporal_memory = torch.zeros(
        (cfg.num_envs, cfg.temporal_memory_dim),
        dtype=torch.float32,
        device=device,
    )
    selective_ssm_state = torch.zeros(
        (cfg.num_envs, cfg.selective_ssm_memory_dim),
        dtype=torch.float32,
        device=device,
    )
    associative_memory_dim = int(cfg.associative_delta_memory_dim)
    associative_memory = torch.zeros(
        (
            cfg.num_envs,
            associative_memory_dim,
            2 * associative_memory_dim,
        ),
        dtype=torch.float32,
        device=device,
    )
    option_state = torch.full(
        (cfg.num_envs,), -1, dtype=torch.long, device=device
    )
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
        nonlocal batch, prev_phase, temporal_memory, selective_ssm_state, option_state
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
        won_reached = env_won_reached
        win_round_at = env_win_round
        post_win_margin = env_post_win_margin
        last_ante = env_last_ante

        episodic_bank_snapshot: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        if cfg.episodic_success_memory:
            assert episodic_bank is not None
            episodic_bank_snapshot = episodic_bank.snapshot(device)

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
                buf_in.temporal_memory[t].copy_(temporal_memory.cpu())
                buf_in.selective_ssm_memory[t].copy_(selective_ssm_state.cpu())
                buf_in.associative_delta_memory[t].copy_(associative_memory.cpu())
                buf_in.option_eligible[t].copy_((option_state >= 0).cpu())

                g = buf_in.global_feats[t].to(device, non_blocking=True)
                tv = buf_in.tok_valid[t].to(device, non_blocking=True)
                tk = buf_in.tok_kind[t].to(device, non_blocking=True)
                tc = buf_in.tok_center[t].to(device, non_blocking=True)
                ts = buf_in.tok_slot[t].to(device, non_blocking=True)
                tf = buf_in.tok_feats[t].to(device, non_blocking=True)
                pr = buf_in.play_previews[t].to(device, non_blocking=True)
                mk = buf_in.action_mask[t].to(device, non_blocking=True)
                pf = buf_in.priv_feats[t].to(device, non_blocking=True)

                temporal_memory_next = None
                selective_ssm_state_next = None
                associative_memory_next = None
                temporal_cpc_latent_next = None
                option_selected_next = None
                option_selected_mask_next = None
                option_terminated_mask_next = None
                option_router_logits_next = None
                episodic_key_next = None
                episodic_action_ids_next = None
                episodic_weights_next = None
                episodic_values_next = None
                episodic_max_sim_next = None
                logged_q_target_q_next = None
                logged_q_target_v_next = None
                local_trajectory_base_next = None
                rollout_kwargs: dict[str, Any] = {}
                if cfg.temporal_memory_dim > 0:
                    rollout_kwargs["temporal_memory"] = temporal_memory
                    rollout_kwargs["return_temporal_memory"] = True
                if cfg.selective_ssm_memory_dim > 0:
                    rollout_kwargs["selective_ssm_state"] = selective_ssm_state
                    rollout_kwargs["return_selective_ssm_state"] = True
                if cfg.associative_delta_memory_dim > 0:
                    rollout_kwargs["associative_delta_memory"] = associative_memory
                    rollout_kwargs["return_associative_delta_memory"] = True
                if cfg.temporal_cpc_dim > 0 or cfg.inverse_dynamics_dim > 0:
                    rollout_kwargs["return_temporal_cpc_latent"] = True
                if cfg.option_critic_options > 0:
                    rollout_kwargs["option_id"] = option_state
                    rollout_kwargs["option_sample"] = True
                    rollout_kwargs["return_option_critic"] = True
                if cfg.episodic_success_memory:
                    assert episodic_bank_snapshot is not None
                    (
                        rollout_kwargs["episodic_bank_keys"],
                        rollout_kwargs["episodic_bank_actions"],
                        rollout_kwargs["episodic_bank_values"],
                    ) = episodic_bank_snapshot
                    rollout_kwargs["episodic_top_k"] = cfg.episodic_memory_top_k
                    rollout_kwargs["return_episodic_retrieval"] = True
                if cfg.logged_q_lambda_dim > 0:
                    rollout_kwargs["return_logged_q_lambda"] = True
                if cfg.local_trajectory_dim > 0:
                    flat_current = (
                        torch.arange(cfg.num_envs, dtype=torch.long)
                        + t * cfg.num_envs
                    )
                    rollout_kwargs.update(
                        build_local_trajectory_windows(
                            buf_in,
                            flat_current,
                            history_len=cfg.local_trajectory_window - 1,
                            device=device,
                        )
                    )
                    rollout_kwargs["return_local_trajectory_base"] = True
                if rollout_kwargs:
                    rollout_out = model_in(
                        g, tv, tk, tc, ts, tf, pr, mk, pf, **rollout_kwargs
                    )
                    logits, v_tac, v_mac = rollout_out[:3]
                    extra_index = 7
                    if cfg.temporal_memory_dim > 0:
                        temporal_memory_next = rollout_out[extra_index]
                        extra_index += 1
                    if cfg.selective_ssm_memory_dim > 0:
                        selective_ssm_state_next = rollout_out[extra_index]
                        extra_index += 1
                    if cfg.associative_delta_memory_dim > 0:
                        associative_memory_next = rollout_out[extra_index]
                        extra_index += 1
                    if cfg.temporal_cpc_dim > 0 or cfg.inverse_dynamics_dim > 0:
                        temporal_cpc_latent_next = rollout_out[extra_index]
                        extra_index += 1
                    if cfg.episodic_success_memory:
                        episodic_key_next = rollout_out[extra_index]
                        episodic_action_ids_next = rollout_out[extra_index + 1]
                        episodic_weights_next = rollout_out[extra_index + 2]
                        episodic_values_next = rollout_out[extra_index + 3]
                        episodic_max_sim_next = rollout_out[extra_index + 4]
                        extra_index += 5
                    if cfg.option_critic_options > 0:
                        option_router_logits_next = rollout_out[extra_index]
                        option_termination_logits_next = rollout_out[extra_index + 1]
                        option_selected_next = rollout_out[extra_index + 2]
                        option_selected_mask_next = rollout_out[extra_index + 3]
                        option_terminated_mask_next = rollout_out[extra_index + 4]
                        extra_index += 5
                    if cfg.logged_q_lambda_dim > 0:
                        # Q extras are appended after every pre-existing
                        # structure: online Q/V, then target Q/V.
                        _online_q_unused = rollout_out[extra_index]
                        _online_v_unused = rollout_out[extra_index + 1]
                        logged_q_target_q_next = rollout_out[extra_index + 2]
                        logged_q_target_v_next = rollout_out[extra_index + 3]
                        extra_index += 4
                    if cfg.local_trajectory_dim > 0:
                        local_trajectory_base_next = rollout_out[extra_index]
                        extra_index += 1
                else:
                    logits, v_tac, v_mac, _, _, _, _ = model_in(
                        g, tv, tk, tc, ts, tf, pr, mk, pf
                    )
                if temporal_cpc_latent_next is not None:
                    buf_in.temporal_cpc_latent[t].copy_(
                        temporal_cpc_latent_next.detach().cpu()
                    )
                if option_selected_next is not None:
                    router_logp = F.log_softmax(
                        option_router_logits_next.float(), dim=-1
                    )
                    chosen_logp = router_logp.gather(
                        -1, option_selected_next.long().unsqueeze(-1)
                    ).squeeze(-1)
                    chosen_logp = torch.where(
                        option_selected_mask_next.bool(),
                        chosen_logp,
                        torch.zeros_like(chosen_logp),
                    )
                    buf_in.option_id[t].copy_(option_selected_next.long().cpu())
                    buf_in.option_selected[t].copy_(
                        option_selected_mask_next.bool().cpu()
                    )
                    buf_in.option_terminated[t].copy_(
                        option_terminated_mask_next.bool().cpu()
                    )
                    buf_in.option_router_log_probs[t].copy_(chosen_logp.cpu())
                if episodic_key_next is not None:
                    assert episodic_action_ids_next is not None
                    assert episodic_weights_next is not None
                    assert episodic_values_next is not None
                    assert episodic_max_sim_next is not None
                    buf_in.episodic_key[t].copy_(episodic_key_next.detach().cpu())
                    buf_in.episodic_action_ids[t].copy_(
                        episodic_action_ids_next.detach().cpu().to(torch.int16)
                    )
                    buf_in.episodic_weights[t].copy_(
                        episodic_weights_next.detach().cpu()
                    )
                    buf_in.episodic_values[t].copy_(
                        episodic_values_next.detach().cpu()
                    )
                    buf_in.episodic_max_sim[t].copy_(
                        episodic_max_sim_next.detach().cpu()
                    )
                if local_trajectory_base_next is not None:
                    buf_in.local_trajectory_latent[t].copy_(
                        local_trajectory_base_next.detach().cpu()
                    )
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
                if (
                    logged_q_target_q_next is not None
                    and logged_q_target_v_next is not None
                ):
                    safe_act_q = act.clamp(0, 636)
                    q_selected = logged_q_target_q_next.gather(
                        -1, safe_act_q.unsqueeze(-1)
                    ).squeeze(-1)
                    legal_play_q = (
                        (act >= 0)
                        & (act < 637)
                        & mk.gather(-1, safe_act_q.unsqueeze(-1)).squeeze(-1).bool()
                    )
                    q_selected = torch.where(
                        legal_play_q,
                        q_selected,
                        logged_q_target_v_next,
                    )
                    buf_in.logged_q_lambda_target_value[t].copy_(
                        q_selected.detach().cpu()
                    )
                    buf_in.logged_q_lambda_target_v[t].copy_(
                        logged_q_target_v_next.detach().cpu()
                    )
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
                if cfg.endless_train:
                    _ante_after = np.rint(batch.global_feats[:, 8] * 8.0).astype(np.int32)
                    for _i in range(cfg.num_envs):
                        if not won_reached[_i] and bool(batch.ep_won[_i]):
                            won_reached[_i] = True
                            win_round_at[_i] = float(batch.ep_rounds[_i])
                        if won_reached[_i] and int(_ante_after[_i]) > 8:
                            post_win_margin[_i] = max(
                                post_win_margin[_i], float(batch.global_feats[_i, 16])
                            )
                done = batch.terminated | batch.truncated
                if temporal_memory_next is not None:
                    temporal_memory.copy_(
                        _reset_temporal_memory_on_done(
                            temporal_memory_next, done
                        )
                    )
                if selective_ssm_state_next is not None:
                    selective_ssm_state.copy_(
                        _reset_temporal_memory_on_done(
                            selective_ssm_state_next, done
                        )
                    )
                if associative_memory_next is not None:
                    associative_memory.copy_(
                        _reset_associative_memory_on_done(
                            associative_memory_next, done
                        )
                    )
                if option_selected_next is not None:
                    done_t = torch.from_numpy(done).to(device=device)
                    option_state.copy_(
                        torch.where(
                            done_t,
                            torch.full_like(option_selected_next, -1),
                            option_selected_next.long(),
                        )
                    )
                    done_cpu = torch.from_numpy(~done)
                    buf_in.option_eligible[t].copy_(
                        buf_in.option_eligible[t] & done_cpu
                    )
                _rew = batch.rewards
                if cfg.endless_train and cfg.post_win_reward_coef > 0.0:
                    _ante_now_r = np.rint(batch.global_feats[:, 8] * 8.0).astype(np.int32)
                    for _i in range(cfg.num_envs):
                        _gained_i, last_ante[_i] = post_win_ante_gain(
                            int(last_ante[_i]),
                            int(_ante_now_r[_i]),
                            bool(won_reached[_i]),
                            int(cfg.post_win_ante_cap),
                        )
                        if _gained_i:
                            _rew[_i] = float(_rew[_i]) + cfg.post_win_reward_coef * float(_gained_i)
                if _vbonus is not None:
                    _rew = _rew + _vbonus
                if _nbonus is not None:
                    _rew = _rew + _nbonus
                buf_in.rewards[t].copy_(torch.from_numpy(_rew))
                buf_in.dones[t].copy_(torch.from_numpy(done))
                # One-step world-model labels are valid only when the next
                # observation will be the direct result of this action.  Done
                # envs and non-done practice rewrites are masked below/in the
                # reroll-practice branch before the next iteration stores t+1.
                if (
                    cfg.public_world_model_dim > 0
                    or cfg.inverse_dynamics_dim > 0
                    or cfg.local_trajectory_dim > 0
                    or cfg.rudder_credit_dim > 0
                ):
                    buf_in.world_model_valid[t].copy_(
                        torch.from_numpy(~done.astype(np.bool_))
                    )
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
                            if sid_i == 0 and not bool(hindsight_synthetic_episode[i]):
                                buf_in.hindsight_final_ante[_s0:_s1, i] = float(
                                    batch.ep_ante[i]
                                )
                                buf_in.hindsight_mask[_s0:_s1, i] = True
                            if cfg.endless_train:
                                _ep_ante = int(round(float(batch.ep_ante[i])))
                                _extra = max(0, min(2, _ep_ante - 9)) if won_i else 0
                                _post_rounds = (
                                    max(0.0, float(batch.ep_rounds[i]) - float(win_round_at[i]))
                                    if won_i else 0.0
                                )
                                _post_margin = float(post_win_margin[i]) if won_i else 0.0
                                buf_in.endless_target[_s0:_s1, i, 0] = float(won_i and _ep_ante >= 10)
                                buf_in.endless_target[_s0:_s1, i, 1] = float(won_i and _ep_ante >= 11)
                                buf_in.endless_target[_s0:_s1, i, 2] = float(_extra) / 2.0
                                buf_in.endless_target[_s0:_s1, i, 3] = min(6.0, _post_rounds) / 6.0
                                buf_in.endless_target[_s0:_s1, i, 4] = min(2.0, _post_margin) / 2.0
                                buf_in.endless_mask[_s0:_s1, i] = True
                        ep_start[i] = _s1
                        won_reached[i] = False
                        win_round_at[i] = 0.0
                        post_win_margin[i] = 0.0
                        last_ante[i] = 1
                        hindsight_synthetic_episode[i] = False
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
                                hindsight_synthetic_episode[i] = True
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
                                    hindsight_synthetic_episode[i] = True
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
                                    hindsight_synthetic_episode[i] = True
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
                            temporal_memory[i].zero_()
                            selective_ssm_state[i].zero_()
                            associative_memory[i].zero_()
                            option_state[i] = -1
                            if (
                                cfg.public_world_model_dim > 0
                                or cfg.inverse_dynamics_dim > 0
                                or cfg.local_trajectory_dim > 0
                                or cfg.rudder_credit_dim > 0
                            ):
                                buf_in.world_model_valid[t, i] = False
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
            local_bootstrap_kwargs: dict[str, Any] = {}
            if cfg.local_trajectory_dim > 0:
                flat_after = (
                    torch.arange(cfg.num_envs, dtype=torch.long)
                    + cfg.rollout_steps * cfg.num_envs
                )
                local_bootstrap_kwargs = build_local_trajectory_windows(
                    buf_in,
                    flat_after,
                    history_len=cfg.local_trajectory_window - 1,
                    device=device,
                )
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
                temporal_memory=temporal_memory if cfg.temporal_memory_dim > 0 else None,
                selective_ssm_state=(
                    selective_ssm_state
                    if cfg.selective_ssm_memory_dim > 0
                    else None
                ),
                **local_bootstrap_kwargs,
                associative_delta_memory=(
                    associative_memory
                    if cfg.associative_delta_memory_dim > 0
                    else None
                ),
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
        _roll_buf_next = RolloutBuffer(
            cfg.rollout_steps,
            cfg.num_envs,
            pin_memory=(device.type == "cuda"),
            temporal_memory_dim=cfg.temporal_memory_dim,
            selective_ssm_memory_dim=cfg.selective_ssm_memory_dim,
            associative_delta_memory_dim=cfg.associative_delta_memory_dim,
            temporal_cpc_latent_dim=(
                cfg.d_model
                if (cfg.temporal_cpc_dim > 0 or cfg.inverse_dynamics_dim > 0)
                else 0
            ),
            local_trajectory_latent_dim=(
                cfg.d_model if cfg.local_trajectory_dim > 0 else 0
            ),
            episodic_memory_dim=(
                int(cfg.d_subset) if cfg.episodic_success_memory else 0
            ),
            episodic_memory_top_k=(
                cfg.episodic_memory_top_k if cfg.episodic_success_memory else 0
            ),
            logged_q_lambda_dim=cfg.logged_q_lambda_dim,
        )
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

            gae_rewards = buf.rewards
            if cfg.rudder_credit_dim > 0:
                gae_rewards, _rudder_prepare_info = prepare_rudder_credit_rewards(
                    model, buf, cfg, device
                )
            advantages, returns = compute_two_timescale_gae(
                gae_rewards,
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
            if cfg.successor_future_dim > 0:
                _succ_t, _succ_m = build_successor_targets(
                    returns,
                    buf.rewards,
                    buf.global_feats,
                    buf.dones,
                    _H,
                )
                buf.successor_target.copy_(_succ_t)
                buf.successor_mask.copy_(_succ_m)
            if cfg.public_world_model_dim > 0:
                _world_t, _world_m = build_world_model_targets(
                    buf.global_feats,
                    buf.dones,
                    buf.world_model_valid,
                )
                buf.world_model_target.copy_(_world_t)
                buf.world_model_mask.copy_(_world_m)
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

            episodic_writes = 0
            if episodic_bank is not None:
                # Write only after this update's PPO pass: its behavior retrieval
                # came from the fixed pre-rollout bank and cannot see new wins.
                episodic_writes = append_won_episodes_to_bank(buf, episodic_bank)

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
            if episodic_bank is not None:
                rec["episodic_bank_size"] = float(episodic_bank.size)
                rec["episodic_bank_writes"] = float(episodic_writes)
                rec["episodic_bank_total_writes"] = float(episodic_bank.write_count)
                rec["episodic_gate_l2"] = float(
                    raw_model.episodic_success_gate[-1].weight.norm().item()
                )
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
                episodic_eval_bank = (
                    episodic_bank.snapshot(device)
                    if episodic_bank is not None
                    else None
                )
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
                            episodic_bank=episodic_eval_bank,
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
                        episodic_bank=episodic_eval_bank,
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
                        extra=_ckpt_extra(
                            best_eval_ante,
                            evals_since_improve,
                            lr_scale,
                            episodic_bank=episodic_bank,
                        ),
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
                    extra=_ckpt_extra(
                        best_eval_ante,
                        evals_since_improve,
                        lr_scale,
                        episodic_bank=episodic_bank,
                    ),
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
            extra=_ckpt_extra(
                best_eval_ante,
                evals_since_improve,
                lr_scale,
                episodic_bank=episodic_bank,
            ),
        )
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
        signal.signal(signal.SIGINT, prev_sigint)

    return last_metrics


def _bak_path(path: Path) -> Path:
    """`latest.pt` -> `latest.bak.pt`（上一个完好副本）。"""
    return path.with_name(f"{path.stem}.bak{path.suffix}")


def _ckpt_extra(
    best_eval_ante: float,
    evals_since_improve: int,
    lr_scale: float,
    *,
    episodic_bank: EpisodicSuccessBank | None = None,
) -> dict[str, Any]:
    """[断电可续补丁] 额外持久化：plateau/eval 状态 + RNG 状态。

    没有这些，续训后无法复现、LR 会跳回满值、平局会被误判为 improved。
    """
    extra = {
        "best_eval_ante": best_eval_ante,
        "evals_since_improve": evals_since_improve,
        "lr_scale": lr_scale,
        "rng_torch": torch.get_rng_state(),
        "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "rng_numpy": np.random.get_state(),
    }
    extra.update(episodic_bank_extra(episodic_bank))
    return extra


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


_ZERO_INIT_NUMERIC_UPGRADES = frozenset(
    {
        "candidate_attn_queries",
        "shared_candidate_projection_dim",
        "counterfactual_compare_dim",
        "card_role_future_dim",
        "play_card_joker_graph_dim",
        "phase_film_routes",
        "phase_logit_residual_dim",
        "play_preview_film_dim",
        "candidate_isab_dim",
        "slot_attention_slots",
        "play_recurrent_refine_dim",
        "temporal_memory_dim",
        "selective_ssm_memory_dim",
        "local_trajectory_dim",
        "associative_delta_memory_dim",
        "option_critic_options",
        "trunk_soft_moe_dim",
        "swiglu_residual_dim",
        "hyper_connection_streams",
        "phase_film_trunk_dim",
        "raw_entity_pma_skip_dim",
        "preview_threshold_utility_dim",
        "public_risk_dueling_dim",
        "successor_future_dim",
        "public_world_model_dim",
        "q_guided_replanning_dim",
        "inverse_dynamics_dim",
        "logged_q_lambda_dim",
        "rudder_credit_dim",
        "temporal_cpc_dim",
        "quantile_risk_dim",
        "causal_subset_energy_dim",
        "autoregressive_subset_dim",
        "masked_entity_reconstruction_dim",
        "tt_subset_bond",
        "loo_counterfactual_dim",
        "hyperbolic_geometry_dim",
        "hindsight_goal_dim",
        "diffusion_refiner_dim",
        "node_action_trees",
        "task_hypernetwork_dim",
    }
)
_ZERO_INIT_BOOLEAN_UPGRADES = frozenset(
    {
        "family_evidence_router",
        "counterfactual_future",
        "mixture_of_depths",
        "gated_set_statistics",
        "episodic_success_memory",
    }
)


def _zero_init_resume_upgrades(
    saved_mcfg: dict[str, Any],
    mcfg: ModelConfig,
    mismatch: dict[str, tuple[Any, Any]],
) -> dict[str, tuple[Any, Any]]:
    """Allow only disabled -> enabled function-preserving local branches.

    These branches create parameters absent from an older checkpoint and keep
    their zero-output initialization in ``load_state_dict_compat``.  A saved
    checkpoint that already enabled the branch (for example 2 -> 4 attention
    queries) is deliberately not accepted by this helper: changing that shape
    is not function preserving and must remain fail-closed.
    """
    upgraded: dict[str, tuple[Any, Any]] = {}
    current = asdict(mcfg)
    for key in list(mismatch):
        saved = saved_mcfg.get(key)
        new = current.get(key)
        numeric_upgrade = (
            key in _ZERO_INIT_NUMERIC_UPGRADES
            and saved == 0
            and isinstance(new, int)
            and not isinstance(new, bool)
            and new > 0
        )
        boolean_upgrade = (
            key in _ZERO_INIT_BOOLEAN_UPGRADES
            and saved is False
            and new is True
        )
        if numeric_upgrade or boolean_upgrade:
            upgraded[key] = (saved, new)
            mismatch.pop(key, None)
    return upgraded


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
        # Function-preserving subset-width expansion is an intentional local
        # structural warm start (64 -> 128): load_state_dict_compat copies the
        # old block and zero-pads every new input/output column.  All other
        # model-config changes still fail closed.
        saved_subset = saved_mcfg.get("d_subset")
        if (
            saved_subset is not None
            and int(saved_subset) < int(mcfg.d_subset)
        ):
            mismatch.pop("d_subset", None)
        # Existing checkpoint + zero-initialized subset-attention gates is
        # also an intentional function-preserving warm start.
        if saved_mcfg.get("sub_attn") is False and bool(mcfg.sub_attn):
            mismatch.pop("sub_attn", None)
        zero_init_upgrades = _zero_init_resume_upgrades(
            saved_mcfg, mcfg, mismatch
        )
        if zero_init_upgrades:
            print(
                "[resume] 允许零初始化结构升级: "
                + ", ".join(
                    f"{k}:{old}->{new}"
                    for k, (old, new) in sorted(zero_init_upgrades.items())
                ),
                flush=True,
            )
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
    p.add_argument("--d-subset", type=int, default=64)
    p.add_argument("--lr-muon", type=float, default=1.0e-3)
    p.add_argument("--lr-adam", type=float, default=5.0e-4)
    p.add_argument("--vf-coef", type=float, default=1.0)
    p.add_argument("--aux-coef", type=float, default=0.25)  # [v2] outcome 辅助头损失系数
    p.add_argument("--future-coef", type=float, default=0.05)  # [v2] future-readout 损失系数
    # [v3.3] future-readout 视界（步）。12 = 原值；调大 = 逐动作价值读数看得更远（更像 Q(s,a)）
    p.add_argument("--future-h", type=int, default=12)
    p.add_argument("--successor-future-dim", type=int, default=0)
    p.add_argument("--successor-future-coef", type=float, default=0.0)
    p.add_argument("--public-world-model-dim", type=int, default=0)
    p.add_argument("--public-world-model-coef", type=float, default=0.0)
    p.add_argument("--q-guided-replanning-dim", type=int, default=0)
    p.add_argument("--q-guided-replanning-horizon", type=int, default=3)
    p.add_argument("--q-guided-replanning-top-k", type=int, default=16)
    p.add_argument("--q-guided-replanning-temperature", type=float, default=1.0)
    p.add_argument("--q-guided-replanning-gamma", type=float, default=0.8)
    p.add_argument("--inverse-dynamics-dim", type=int, default=0)
    p.add_argument("--inverse-dynamics-coef", type=float, default=0.0)
    p.add_argument("--logged-q-lambda-dim", type=int, default=0)
    p.add_argument("--logged-q-lambda-coef", type=float, default=0.0)
    p.add_argument("--logged-q-lambda-trace", type=float, default=0.95)
    p.add_argument("--logged-q-lambda-ratio-clip", type=float, default=1.0)
    p.add_argument("--logged-q-lambda-target-clip", type=float, default=10.0)
    p.add_argument("--logged-q-lambda-target-ema", type=float, default=0.9)
    p.add_argument("--rudder-credit-dim", type=int, default=0)
    p.add_argument("--rudder-credit-coef", type=float, default=0.0)
    p.add_argument("--rudder-credit-target-clip", type=float, default=20.0)
    p.add_argument("--rudder-credit-alpha-reg", type=float, default=0.1)
    p.add_argument("--episodic-success-memory", action="store_true")
    p.add_argument("--episodic-memory-top-k", type=int, default=8)
    p.add_argument("--episodic-memory-capacity", type=int, default=2048)
    p.add_argument("--temporal-cpc-dim", type=int, default=0)
    p.add_argument("--temporal-cpc-horizon", type=int, default=12)
    p.add_argument("--temporal-cpc-coef", type=float, default=0.0)
    p.add_argument("--temporal-cpc-temperature", type=float, default=0.07)
    p.add_argument("--quantile-risk-dim", type=int, default=0)
    p.add_argument("--quantile-risk-coef", type=float, default=0.0)
    p.add_argument("--hindsight-goal-dim", type=int, default=0)
    p.add_argument("--hindsight-goal-coef", type=float, default=0.0)
    p.add_argument("--diffusion-refiner-dim", type=int, default=0)
    p.add_argument("--diffusion-refiner-top-k", type=int, default=32)
    p.add_argument("--diffusion-refiner-steps", type=int, default=2)
    p.add_argument("--diffusion-refiner-coef", type=float, default=0.0)
    p.add_argument("--node-action-trees", type=int, default=0)
    p.add_argument("--node-action-depth", type=int, default=4)
    # [v3.3] 结构：子集 mean+max 池化（零新增参数，但与 pool_max=False 的 ckpt 不通用）
    p.add_argument("--pool-max", action="store_true")
    p.add_argument("--gated-set-statistics", action="store_true")
    # [v3.3] 结构：子集内小注意力（+2 个标量 gate 参数）
    p.add_argument("--sub-attn", action="store_true")
    p.add_argument("--sub-attn-learned-qkv", action="store_true")
    p.add_argument("--sub-attn-slot-gates", action="store_true")
    p.add_argument("--sub-attn-post-fusion", action="store_true")
    p.add_argument("--sub-attn-dual-injection", action="store_true")
    p.add_argument("--sub-attn-learnable-temp", action="store_true")
    # Local-only structural research: low-rank adapters on attention qkv/proj.
    p.add_argument("--lora-rank", type=int, default=0)
    p.add_argument("--lora-alpha", type=float, default=0.0)
    p.add_argument("--lora-targets", default="qkv+proj")
    p.add_argument("--adapter-dim", type=int, default=0)
    p.add_argument("--adapter-targets", default="attn+mlp")
    p.add_argument("--ia3", action="store_true")
    p.add_argument("--dora-rank", type=int, default=0)
    p.add_argument("--dora-alpha", type=float, default=0.0)
    p.add_argument("--dora-targets", default="qkv+proj")
    p.add_argument("--gated-residual", action="store_true")
    p.add_argument("--gated-residual-targets", default="attn+mlp")
    p.add_argument("--extra-zero-block", action="store_true")
    p.add_argument("--phase-residual-gating", action="store_true")
    p.add_argument("--history-adapter-dim", type=int, default=0)
    p.add_argument("--candidate-attn-queries", type=int, default=0)
    p.add_argument("--top-candidate-attn-k", type=int, default=0)
    p.add_argument("--pairwise-difference-dim", type=int, default=0)
    p.add_argument("--pairwise-difference-top-k", type=int, default=16)
    p.add_argument("--shared-candidate-projection-dim", type=int, default=0)
    p.add_argument("--counterfactual-compare-dim", type=int, default=0)
    p.add_argument("--counterfactual-future", action="store_true")
    p.add_argument("--candidate-isab-dim", type=int, default=0)
    p.add_argument("--candidate-isab-inducing", type=int, default=8)
    p.add_argument("--slot-attention-slots", type=int, default=0)
    p.add_argument("--slot-attention-iterations", type=int, default=2)
    p.add_argument("--play-recurrent-refine-dim", type=int, default=0)
    p.add_argument("--phase-mlp-expert-dim", type=int, default=0)
    p.add_argument("--phase-film-routes", type=int, default=0)
    p.add_argument("--phase-film-trunk-dim", type=int, default=0)
    p.add_argument("--mixture-of-depths", action="store_true")
    p.add_argument("--mod-capacity", type=float, default=0.25)
    p.add_argument("--mod-max-skips", type=int, default=1)
    p.add_argument("--phase-logit-residual-dim", type=int, default=0)
    p.add_argument("--phase-head-lora-rank", type=int, default=0)
    p.add_argument("--phase-head-lora-alpha", type=float, default=0.0)
    p.add_argument("--phase-critic-residual-dim", type=int, default=0)
    p.add_argument("--card-subset-value-dim", type=int, default=0)
    p.add_argument("--extra-parallel-attn-heads", type=int, default=0)
    p.add_argument("--attention-head-gate", action="store_true")
    p.add_argument("--hierarchical-family-gate", action="store_true")
    p.add_argument("--availability-family-router", action="store_true")
    p.add_argument("--family-evidence-router", action="store_true")
    p.add_argument("--family-entity-attn", action="store_true")
    p.add_argument("--card-role-head-dim", type=int, default=0)
    p.add_argument("--card-role-future-dim", type=int, default=0)
    p.add_argument("--play-card-joker-graph-dim", type=int, default=0)
    p.add_argument("--pointer-subset-dim", type=int, default=0)
    p.add_argument("--subset-pair-interaction-dim", type=int, default=0)
    p.add_argument("--subset-hypergraph-dim", type=int, default=0)
    p.add_argument("--play-preview-film-dim", type=int, default=0)
    p.add_argument("--preview-threshold-utility-dim", type=int, default=0)
    p.add_argument("--public-risk-dueling-dim", type=int, default=0)
    p.add_argument("--preview-moe-dim", type=int, default=0)
    p.add_argument("--causal-subset-energy-dim", type=int, default=0)
    p.add_argument("--autoregressive-subset-dim", type=int, default=0)
    p.add_argument("--autoregressive-subset-coef", type=float, default=0.0)
    p.add_argument("--masked-entity-reconstruction-dim", type=int, default=0)
    p.add_argument("--masked-entity-reconstruction-heads", type=int, default=4)
    p.add_argument("--masked-entity-reconstruction-ratio", type=float, default=0.15)
    p.add_argument("--masked-entity-reconstruction-coef", type=float, default=0.0)
    p.add_argument("--tt-subset-bond", type=int, default=0)
    p.add_argument("--loo-counterfactual-dim", type=int, default=0)
    p.add_argument("--hyperbolic-geometry-dim", type=int, default=0)
    p.add_argument("--task-hypernetwork-dim", type=int, default=0)
    p.add_argument("--subset-cardinality-calibration", action="store_true")
    p.add_argument("--entity-pair-bias", action="store_true")
    p.add_argument("--public-win-family-slope", action="store_true")
    p.add_argument("--shared-ac-adapter-dim", type=int, default=0)
    p.add_argument("--hand-summary-dim", type=int, default=0)
    p.add_argument("--hand-summary-film", action="store_true")
    p.add_argument("--cross-layer-highway-dim", type=int, default=0)
    p.add_argument("--cross-layer-memory-dim", type=int, default=0)
    p.add_argument("--temporal-memory-dim", type=int, default=0)
    p.add_argument("--selective-ssm-memory-dim", type=int, default=0)
    p.add_argument("--local-trajectory-dim", type=int, default=0)
    p.add_argument("--local-trajectory-window", type=int, default=8)
    p.add_argument("--local-trajectory-heads", type=int, default=4)
    p.add_argument("--local-trajectory-layers", type=int, default=2)
    p.add_argument("--associative-delta-memory-dim", type=int, default=0)
    p.add_argument("--option-critic-options", type=int, default=0)
    p.add_argument("--option-critic-coef", type=float, default=0.0)
    p.add_argument("--trunk-soft-moe-dim", type=int, default=0)
    p.add_argument("--swiglu-residual-dim", type=int, default=0)
    p.add_argument("--hyper-connection-streams", type=int, default=0)
    p.add_argument("--raw-entity-pma-skip-dim", type=int, default=0)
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
    p.add_argument("--endless-train", action="store_true")
    p.add_argument("--post-win-ante-cap", type=int, default=10)
    p.add_argument("--endless-aux-coef", type=float, default=0.0)
    p.add_argument("--post-win-reward-coef", type=float, default=0.0)
    # [v4 fix] HL-Gauss 值域覆盖（不给 = 按 reward_mode / endless 自动算）
    p.add_argument("--value-min", type=float, default=None)
    p.add_argument("--value-max", type=float, default=None)
    p.add_argument("--value-bins", type=int, default=None)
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
    p.add_argument("--trainable-prefixes", type=str, default="")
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
        d_subset=args.d_subset,
        lr_muon=args.lr_muon,
        lr_adam=args.lr_adam,
        vf_coef=args.vf_coef,
        aux_coef=args.aux_coef,
        future_coef=args.future_coef,
        future_h=args.future_h,
        successor_future_dim=args.successor_future_dim,
        successor_future_coef=args.successor_future_coef,
        public_world_model_dim=args.public_world_model_dim,
        public_world_model_coef=args.public_world_model_coef,
        q_guided_replanning_dim=args.q_guided_replanning_dim,
        q_guided_replanning_horizon=args.q_guided_replanning_horizon,
        q_guided_replanning_top_k=args.q_guided_replanning_top_k,
        q_guided_replanning_temperature=args.q_guided_replanning_temperature,
        q_guided_replanning_gamma=args.q_guided_replanning_gamma,
        inverse_dynamics_dim=args.inverse_dynamics_dim,
        inverse_dynamics_coef=args.inverse_dynamics_coef,
        logged_q_lambda_dim=args.logged_q_lambda_dim,
        logged_q_lambda_coef=args.logged_q_lambda_coef,
        logged_q_lambda_trace=args.logged_q_lambda_trace,
        logged_q_lambda_ratio_clip=args.logged_q_lambda_ratio_clip,
        logged_q_lambda_target_clip=args.logged_q_lambda_target_clip,
        logged_q_lambda_target_ema=args.logged_q_lambda_target_ema,
        rudder_credit_dim=args.rudder_credit_dim,
        rudder_credit_coef=args.rudder_credit_coef,
        rudder_credit_target_clip=args.rudder_credit_target_clip,
        rudder_credit_alpha_reg=args.rudder_credit_alpha_reg,
        episodic_success_memory=bool(args.episodic_success_memory),
        episodic_memory_top_k=args.episodic_memory_top_k,
        episodic_memory_capacity=args.episodic_memory_capacity,
        temporal_cpc_dim=args.temporal_cpc_dim,
        temporal_cpc_horizon=args.temporal_cpc_horizon,
        temporal_cpc_coef=args.temporal_cpc_coef,
        temporal_cpc_temperature=args.temporal_cpc_temperature,
        quantile_risk_dim=args.quantile_risk_dim,
        quantile_risk_coef=args.quantile_risk_coef,
        hindsight_goal_dim=args.hindsight_goal_dim,
        hindsight_goal_coef=args.hindsight_goal_coef,
        diffusion_refiner_dim=args.diffusion_refiner_dim,
        diffusion_refiner_top_k=args.diffusion_refiner_top_k,
        diffusion_refiner_steps=args.diffusion_refiner_steps,
        diffusion_refiner_coef=args.diffusion_refiner_coef,
        node_action_trees=args.node_action_trees,
        node_action_depth=args.node_action_depth,
        pool_max=bool(args.pool_max),
        gated_set_statistics=bool(args.gated_set_statistics),
        sub_attn=bool(args.sub_attn),
        sub_attn_learned_qkv=bool(args.sub_attn_learned_qkv),
        sub_attn_slot_gates=bool(args.sub_attn_slot_gates),
        sub_attn_post_fusion=bool(args.sub_attn_post_fusion),
        sub_attn_dual_injection=bool(args.sub_attn_dual_injection),
        sub_attn_learnable_temp=bool(args.sub_attn_learnable_temp),
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_targets=args.lora_targets,
        adapter_dim=args.adapter_dim,
        adapter_targets=args.adapter_targets,
        ia3_enabled=bool(args.ia3),
        dora_rank=args.dora_rank,
        dora_alpha=args.dora_alpha,
        dora_targets=args.dora_targets,
        gated_residual=bool(args.gated_residual),
        gated_residual_targets=args.gated_residual_targets,
        extra_zero_block=bool(args.extra_zero_block),
        phase_residual_gating=bool(args.phase_residual_gating),
        history_adapter_dim=args.history_adapter_dim,
        candidate_attn_queries=args.candidate_attn_queries,
        top_candidate_attn_k=args.top_candidate_attn_k,
        pairwise_difference_dim=args.pairwise_difference_dim,
        pairwise_difference_top_k=args.pairwise_difference_top_k,
        shared_candidate_projection_dim=args.shared_candidate_projection_dim,
        counterfactual_compare_dim=args.counterfactual_compare_dim,
        counterfactual_future=bool(args.counterfactual_future),
        candidate_isab_dim=args.candidate_isab_dim,
        candidate_isab_inducing=args.candidate_isab_inducing,
        slot_attention_slots=args.slot_attention_slots,
        slot_attention_iterations=args.slot_attention_iterations,
        play_recurrent_refine_dim=args.play_recurrent_refine_dim,
        phase_mlp_expert_dim=args.phase_mlp_expert_dim,
        phase_film_routes=args.phase_film_routes,
        phase_film_trunk_dim=args.phase_film_trunk_dim,
        mixture_of_depths=bool(args.mixture_of_depths),
        mod_capacity=float(args.mod_capacity),
        mod_max_skips=int(args.mod_max_skips),
        phase_logit_residual_dim=args.phase_logit_residual_dim,
        phase_head_lora_rank=args.phase_head_lora_rank,
        phase_head_lora_alpha=args.phase_head_lora_alpha,
        phase_critic_residual_dim=args.phase_critic_residual_dim,
        card_subset_value_dim=args.card_subset_value_dim,
        extra_parallel_attn_heads=args.extra_parallel_attn_heads,
        attention_head_gate=bool(args.attention_head_gate),
        hierarchical_family_gate=bool(args.hierarchical_family_gate),
        availability_family_router=bool(args.availability_family_router),
        family_evidence_router=bool(args.family_evidence_router),
        family_entity_attn=bool(args.family_entity_attn),
        card_role_head_dim=args.card_role_head_dim,
        card_role_future_dim=args.card_role_future_dim,
        play_card_joker_graph_dim=args.play_card_joker_graph_dim,
        pointer_subset_dim=args.pointer_subset_dim,
        subset_pair_interaction_dim=args.subset_pair_interaction_dim,
        subset_hypergraph_dim=args.subset_hypergraph_dim,
        play_preview_film_dim=args.play_preview_film_dim,
        preview_threshold_utility_dim=args.preview_threshold_utility_dim,
        public_risk_dueling_dim=args.public_risk_dueling_dim,
        preview_moe_dim=args.preview_moe_dim,
        causal_subset_energy_dim=args.causal_subset_energy_dim,
        autoregressive_subset_dim=args.autoregressive_subset_dim,
        autoregressive_subset_coef=args.autoregressive_subset_coef,
        masked_entity_reconstruction_dim=args.masked_entity_reconstruction_dim,
        masked_entity_reconstruction_heads=args.masked_entity_reconstruction_heads,
        masked_entity_reconstruction_ratio=args.masked_entity_reconstruction_ratio,
        masked_entity_reconstruction_coef=args.masked_entity_reconstruction_coef,
        tt_subset_bond=args.tt_subset_bond,
        loo_counterfactual_dim=args.loo_counterfactual_dim,
        hyperbolic_geometry_dim=args.hyperbolic_geometry_dim,
        task_hypernetwork_dim=args.task_hypernetwork_dim,
        subset_cardinality_calibration=bool(args.subset_cardinality_calibration),
        entity_pair_bias=bool(args.entity_pair_bias),
        public_win_family_slope=bool(args.public_win_family_slope),
        shared_ac_adapter_dim=args.shared_ac_adapter_dim,
        hand_summary_dim=args.hand_summary_dim,
        hand_summary_film=bool(args.hand_summary_film),
        cross_layer_highway_dim=args.cross_layer_highway_dim,
        cross_layer_memory_dim=args.cross_layer_memory_dim,
        temporal_memory_dim=args.temporal_memory_dim,
        selective_ssm_memory_dim=args.selective_ssm_memory_dim,
        local_trajectory_dim=args.local_trajectory_dim,
        local_trajectory_window=args.local_trajectory_window,
        local_trajectory_heads=args.local_trajectory_heads,
        local_trajectory_layers=args.local_trajectory_layers,
        associative_delta_memory_dim=args.associative_delta_memory_dim,
        option_critic_options=args.option_critic_options,
        option_critic_coef=args.option_critic_coef,
        trunk_soft_moe_dim=args.trunk_soft_moe_dim,
        swiglu_residual_dim=args.swiglu_residual_dim,
        hyper_connection_streams=args.hyper_connection_streams,
        raw_entity_pma_skip_dim=args.raw_entity_pma_skip_dim,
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
        trainable_prefixes=args.trainable_prefixes,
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
        endless_train=args.endless_train,
        post_win_ante_cap=args.post_win_ante_cap,
        endless_aux_coef=args.endless_aux_coef,
        post_win_reward_coef=args.post_win_reward_coef,
        value_min=args.value_min,
        value_max=args.value_max,
        value_bins=args.value_bins,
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
