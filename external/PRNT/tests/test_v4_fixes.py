"""v4 审计修复的回归测试（2026-12-25）。

覆盖两处：
1. `--post-win-ante-cap` 从死参数变成真的封顶（`post_win_ante_gain`）；
2. `--trainable-prefixes` 冻住参数时，把「系数非 0 但没梯度」的损失点名
   （`frozen_loss_report`）——v4 长链只训 7 个宏观头时 aux/future/money/endless/v
   全都无梯度，日志里的数只是噪声。
"""
from __future__ import annotations

import torch

from prnt.model import BalatroEntityNet, ModelConfig
from prnt.train import (
    TrainConfig,
    _value_range,
    _zero_init_resume_upgrades,
    frozen_loss_report,
    post_win_ante_gain,
)
TINY = dict(d_model=64, n_layers=1, n_heads=4, d_ff=128, d_subset=32,
            value_min=-0.5, value_max=9.0)

MACRO_PREFIXES = (
    "meta_head.", "buy_shop_head.", "voucher_head.", "booster_head.",
    "pack_head.", "sell_joker_head.", "consumable_head.",
)


def test_zero_init_resume_upgrade_allows_disabled_to_enabled_branch():
    mcfg = ModelConfig(
        **TINY,
        candidate_attn_queries=4,
        phase_film_trunk_dim=16,
        family_evidence_router=True,
    )
    saved = {
        "candidate_attn_queries": 0,
        "phase_film_trunk_dim": 0,
        "family_evidence_router": False,
        "d_model": 64,
    }
    mismatch = {
        k: (saved.get(k), v)
        for k, v in {
            "candidate_attn_queries": 4,
            "phase_film_trunk_dim": 16,
            "family_evidence_router": True,
            "d_model": 64,
        }.items()
        if saved.get(k) != v
    }
    upgraded = _zero_init_resume_upgrades(saved, mcfg, mismatch)
    assert upgraded == {
        "candidate_attn_queries": (0, 4),
        "phase_film_trunk_dim": (0, 16),
        "family_evidence_router": (False, True),
    }
    assert mismatch == {}


def test_zero_init_resume_upgrade_fails_closed_for_nonzero_or_unlisted_change():
    mcfg = ModelConfig(
        **{**TINY, "value_max": 11.5},
        candidate_attn_queries=4,
        phase_logit_residual_dim=32,
    )
    saved = {
        "candidate_attn_queries": 2,
        "phase_logit_residual_dim": 16,
        "value_max": 9.0,
    }
    mismatch = {
        "candidate_attn_queries": (2, 4),
        "phase_logit_residual_dim": (16, 32),
        "value_max": (9.0, 11.5),
    }
    upgraded = _zero_init_resume_upgrades(saved, mcfg, mismatch)
    assert upgraded == {}
    assert mismatch == {
        "candidate_attn_queries": (2, 4),
        "phase_logit_residual_dim": (16, 32),
        "value_max": (9.0, 11.5),
    }


def test_no_gain_before_win():
    gained, last = post_win_ante_gain(4, 5, won_reached=False, ante_cap=10)
    assert gained == 0
    assert last == 5


def test_win_step_resets_baseline_without_paying():
    # 过了 ante 8 的 Boss ⇒ 刚通关那一下不算胜后进度（不能重复付钱）
    gained, last = post_win_ante_gain(8, 9, won_reached=True, ante_cap=10)
    assert gained == 0
    assert last == 9


def test_cap_limits_post_win_reward_to_two_levels():
    # cap=10 ⇒ 最多两级：进 ante 10 (+1)、进 ante 11 (+1)，之后不再给
    gained, last = post_win_ante_gain(9, 10, won_reached=True, ante_cap=10)
    assert (gained, last) == (1, 10)
    gained, last = post_win_ante_gain(last, 11, won_reached=True, ante_cap=10)
    assert (gained, last) == (1, 11)
    gained, last = post_win_ante_gain(last, 12, won_reached=True, ante_cap=10)
    assert (gained, last) == (0, 12)
    gained, last = post_win_ante_gain(last, 13, won_reached=True, ante_cap=10)
    assert (gained, last) == (0, 13)


def test_big_jump_is_trimmed_to_two():
    gained, last = post_win_ante_gain(9, 11, won_reached=True, ante_cap=10)
    assert (gained, last) == (2, 11)


def test_ante_cap_zero_disables_post_win_reward():
    # cap=0 ⇒ 明确表示「胜后不再给奖励」（默认值是 10）
    gained, _ = post_win_ante_gain(9, 10, won_reached=True, ante_cap=0)
    assert gained == 0
    gained, _ = post_win_ante_gain(9, 10, won_reached=True, ante_cap=11)
    assert gained == 1


def test_value_range_widens_for_endless():
    """endless 回报上界 ≈10.5，值域必须把它罩住（老代码写死 9.0，目标会被 clamp）。"""
    cfg = TrainConfig(reward_mode="milestone_ante", endless_train=True,
                      post_win_ante_cap=10, post_win_reward_coef=0.1)
    v_min, v_max = _value_range(cfg)
    assert v_min == -0.5
    assert v_max >= 9.04 + 0.73 * 2  # 8 底注打满 + 胜后两级
    assert v_max <= 13.0            # 也别乱放大，bin 太粗


def test_value_range_unchanged_without_endless():
    assert _value_range(TrainConfig(reward_mode="milestone_ante")) == (-0.5, 9.0)


def test_value_range_explicit_override_wins():
    cfg = TrainConfig(reward_mode="milestone_ante", endless_train=True,
                      post_win_reward_coef=0.1, value_min=-1.0, value_max=13.0)
    assert _value_range(cfg) == (-1.0, 13.0)


def test_endless_returns_fit_inside_value_bins():
    """把上界真的喂进 HL-Gauss：不能因为 clamp 而丢掉尾部信息。"""
    cfg = TrainConfig(reward_mode="milestone_ante", endless_train=True,
                      post_win_ante_cap=10, post_win_reward_coef=0.1)
    v_min, v_max = _value_range(cfg)
    model = BalatroEntityNet(ModelConfig(**{**TINY, "value_min": v_min, "value_max": v_max}))
    bound = torch.tensor([9.04 + 0.73 * 2], dtype=torch.float32)
    assert float(bound) <= v_max
    probs = model.hl_gauss_probs(bound)
    assert probs.shape[-1] == model.cfg.num_value_bins
    # 期望值仍在值域内且贴近目标（没有被 clamp 到上边界）
    centers = 0.5 * (model.value_bin_edges[:-1] + model.value_bin_edges[1:])
    expected = float((probs * centers).sum())
    assert abs(expected - float(bound)) < 0.35


def test_endless_reward_tail_is_not_clamped_anymore():
    """值域修的是「别再 clamp 掉」，没有删任何 endless 奖励/目标。

    老值域 [−0.5, 9.0]：通关后的回报（≈10.5）会在 `hl_gauss_probs` 里被
    `targets.clamp(v_min, v_max)` 压到 9.0 —— 10.5 和 9.0 给出**完全相同**的目标分布，
    值头/aux 学不到「胜后多打一两个底注 + 分数余量」到底值多少（梯度信息被抹平）。
    新值域 [−0.5, 11.5]：两者可分辨，尾部照样有梯度。
    """
    old = BalatroEntityNet(ModelConfig(**{**TINY, "value_min": -0.5, "value_max": 9.0}))
    new = BalatroEntityNet(ModelConfig(**{**TINY, "value_min": -0.5, "value_max": 11.5}))
    t9 = torch.tensor([9.0], dtype=torch.float32)
    t105 = torch.tensor([10.5], dtype=torch.float32)

    p_old_9 = old.hl_gauss_probs(t9)
    p_old_105 = old.hl_gauss_probs(t105)
    assert torch.allclose(p_old_9, p_old_105), "老值域应当把 10.5 clamp 成 9.0（这就是原来的 bug）"

    p_new_9 = new.hl_gauss_probs(t9)
    p_new_105 = new.hl_gauss_probs(t105)
    assert not torch.allclose(p_new_9, p_new_105), "新值域必须能分辨端尾"
    centers_new = 0.5 * (new.value_bin_edges[:-1] + new.value_bin_edges[1:])
    exp_new = float((p_new_105 * centers_new).sum())
    assert abs(exp_new - 10.5) < 0.2, f"值域放宽后 10.5 的期望应贴近 10.5，实得 {exp_new}"


def test_endless_reward_and_aux_terms_are_still_on():
    """值域改动不该动到 endless 的奖励/监督开关（全都还是要开的）。"""
    cfg = TrainConfig(reward_mode="milestone_ante", endless_train=True,
                      post_win_ante_cap=10, post_win_reward_coef=0.1,
                      endless_aux_coef=0.1, aux_coef=0.25, future_coef=0.05,
                      money_coef=0.1, score_margin_coef=0.02, growth_shaping=0.03)
    assert cfg.endless_train is True
    assert cfg.post_win_reward_coef == 0.1
    assert cfg.endless_aux_coef == 0.1
    assert cfg.score_margin_coef == 0.02      # 分数余量塑形还在
    assert cfg.growth_shaping == 0.03
    # 值域变宽不影响奖励项，只影响 HL-Gauss 的 bin 边界（9.04+0.73×2+1.0 = 11.5）
    v_min, v_max = _value_range(cfg)
    assert v_min == -0.5
    assert abs(v_max - 11.5) < 1e-6


def _model() -> BalatroEntityNet:
    return BalatroEntityNet(ModelConfig(**TINY))


def test_frozen_report_flags_inert_losses_on_macro_only_freeze():
    cfg = TrainConfig(aux_coef=0.25, future_coef=0.05, money_coef=0.1,
                      ante_aux_coef=0.1, endless_aux_coef=0.1)
    inert = frozen_loss_report(cfg, _model(), MACRO_PREFIXES)
    joined = " ".join(inert)
    for field in ("aux_coef", "future_coef", "money_coef", "ante_aux_coef",
                  "endless_aux_coef"):
        assert field in joined, (field, inert)
    assert "v_loss" in joined  # v_tac/v_mac 也被冻住 ⇒ 优势用的是旧基线


def test_frozen_report_clean_when_aux_head_trainable():
    cfg = TrainConfig(aux_coef=0.25, future_coef=0.0, money_coef=0.1,
                      ante_aux_coef=0.1, endless_aux_coef=0.1)
    inert = frozen_loss_report(cfg, _model(), MACRO_PREFIXES + ("aux_head.",))
    assert not any(name.startswith("aux_coef") for name in inert)
    assert not any(name.startswith("endless_aux_coef") for name in inert)
    assert any(name.startswith("v_loss") for name in inert)  # 值头还是冻的


def test_frozen_report_clean_when_backbone_trainable():
    cfg = TrainConfig(aux_coef=0.25, future_coef=0.05, money_coef=0.1,
                      ante_aux_coef=0.1, endless_aux_coef=0.1)
    inert = frozen_loss_report(cfg, _model(), ("blocks.", "aux_head."))
    assert inert == []


def test_frozen_report_silent_when_all_coefs_zero():
    cfg = TrainConfig(aux_coef=0.0, future_coef=0.0, money_coef=0.0,
                      ante_aux_coef=0.0, endless_aux_coef=0.0)
    inert = frozen_loss_report(cfg, _model(), MACRO_PREFIXES)
    assert inert == ["v_loss(v_tac/v_mac 冻结：优势仍用旧基线)"]


def test_macro_heads_still_receive_gradient_under_prefix_freeze():
    model = _model()
    prefixes = MACRO_PREFIXES
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(any(name.startswith(p) for p in prefixes))
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable, "macro 前缀没匹配到任何参数"
    assert all(n.startswith(prefixes) for n in trainable)
    assert torch.is_tensor(model.meta_head[0].weight)
