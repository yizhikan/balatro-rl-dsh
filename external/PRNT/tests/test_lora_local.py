from __future__ import annotations

import pytest
import torch

from prnt.model import EntityTransformerBlock
from prnt.ppo import build_muon_adamw_optimizers


def test_lora_block_starts_identical_to_base() -> None:
    torch.manual_seed(7)
    base = EntityTransformerBlock(32, 4, 64)
    lora = EntityTransformerBlock(32, 4, 64, lora_rank=4, lora_alpha=4.0)
    missing, unexpected = lora.load_state_dict(base.state_dict(), strict=False)
    assert unexpected == []
    assert set(missing) == {
        "lora_qkv_A", "lora_qkv_B", "lora_proj_A", "lora_proj_B"
    }
    assert torch.count_nonzero(lora.lora_qkv_B) == 0
    assert torch.count_nonzero(lora.lora_proj_B) == 0
    x = torch.randn(2, 6, 32)
    bias = torch.zeros(1, 4, 6, 6)
    torch.testing.assert_close(base(x, bias), lora(x, bias), rtol=0, atol=0)


def test_lora_factors_are_adam_not_muon() -> None:
    block = EntityTransformerBlock(32, 4, 64, lora_rank=4, lora_alpha=4.0)
    for name, parameter in block.named_parameters():
        parameter.requires_grad_("lora_" in name)
    muon, adam = build_muon_adamw_optimizers(block)
    assert not any(
        parameter.requires_grad
        for group in muon.param_groups
        for parameter in group["params"]
    )
    assert len(adam.param_groups[0]["params"]) == 4


def test_qv_only_adapter_starts_identical_to_base() -> None:
    torch.manual_seed(11)
    base = EntityTransformerBlock(32, 4, 64)
    lora = EntityTransformerBlock(
        32,
        4,
        64,
        lora_rank=4,
        lora_alpha=4.0,
        lora_targets="qv",
    )
    missing, unexpected = lora.load_state_dict(base.state_dict(), strict=False)
    assert unexpected == []
    assert set(missing) == {"lora_qv_A", "lora_qv_B"}
    assert torch.count_nonzero(lora.lora_qv_B) == 0
    x = torch.randn(2, 6, 32)
    bias = torch.zeros(1, 4, 6, 6)
    torch.testing.assert_close(base(x, bias), lora(x, bias), rtol=0, atol=0)


def test_mlp_adapter_starts_identical_to_base() -> None:
    torch.manual_seed(13)
    base = EntityTransformerBlock(32, 4, 64)
    lora = EntityTransformerBlock(
        32,
        4,
        64,
        lora_rank=4,
        lora_alpha=4.0,
        lora_targets="mlp",
    )
    missing, unexpected = lora.load_state_dict(base.state_dict(), strict=False)
    assert unexpected == []
    assert set(missing) == {
        "lora_fc1_A", "lora_fc1_B", "lora_fc2_A", "lora_fc2_B"
    }
    assert torch.count_nonzero(lora.lora_fc1_B) == 0
    assert torch.count_nonzero(lora.lora_fc2_B) == 0
    x = torch.randn(2, 6, 32)
    bias = torch.zeros(1, 4, 6, 6)
    torch.testing.assert_close(base(x, bias), lora(x, bias), rtol=0, atol=0)


def test_sequential_bottleneck_starts_identical_to_base() -> None:
    torch.manual_seed(17)
    base = EntityTransformerBlock(32, 4, 64)
    adapted = EntityTransformerBlock(32, 4, 64, adapter_dim=8)
    missing, unexpected = adapted.load_state_dict(base.state_dict(), strict=False)
    assert unexpected == []
    assert set(missing) == {
        "adapter_attn_down.weight",
        "adapter_attn_down.bias",
        "adapter_attn_up.weight",
        "adapter_attn_up.bias",
        "adapter_mlp_down.weight",
        "adapter_mlp_down.bias",
        "adapter_mlp_up.weight",
        "adapter_mlp_up.bias",
    }
    assert torch.count_nonzero(adapted.adapter_attn_up.weight) == 0
    assert torch.count_nonzero(adapted.adapter_mlp_up.weight) == 0
    x = torch.randn(2, 6, 32)
    bias = torch.zeros(1, 4, 6, 6)
    torch.testing.assert_close(base(x, bias), adapted(x, bias), rtol=0, atol=0)


def test_sequential_bottleneck_uses_adam_not_muon() -> None:
    block = EntityTransformerBlock(32, 4, 64, adapter_dim=8)
    for name, parameter in block.named_parameters():
        parameter.requires_grad_("adapter_" in name)
    muon, adam = build_muon_adamw_optimizers(block)
    assert not any(
        parameter.requires_grad
        for group in muon.param_groups
        for parameter in group["params"]
    )
    assert sum(len(group["params"]) for group in adam.param_groups) == 8


def test_ia3_starts_identical_to_base() -> None:
    torch.manual_seed(19)
    base = EntityTransformerBlock(32, 4, 64)
    adapted = EntityTransformerBlock(32, 4, 64, ia3_enabled=True)
    missing, unexpected = adapted.load_state_dict(base.state_dict(), strict=False)
    assert unexpected == []
    assert set(missing) == {"ia3_k", "ia3_v", "ia3_ff"}
    assert torch.equal(adapted.ia3_k, torch.ones(32))
    assert torch.equal(adapted.ia3_v, torch.ones(32))
    assert torch.equal(adapted.ia3_ff, torch.ones(64))
    x = torch.randn(2, 6, 32)
    bias = torch.zeros(1, 4, 6, 6)
    torch.testing.assert_close(base(x, bias), adapted(x, bias), rtol=0, atol=0)


def test_ia3_uses_adam_not_muon() -> None:
    block = EntityTransformerBlock(32, 4, 64, ia3_enabled=True)
    for name, parameter in block.named_parameters():
        parameter.requires_grad_("ia3_" in name)
    muon, adam = build_muon_adamw_optimizers(block)
    assert not any(
        parameter.requires_grad
        for group in muon.param_groups
        for parameter in group["params"]
    )
    assert sum(len(group["params"]) for group in adam.param_groups) == 3


def test_dora_starts_close_to_base_and_uses_adam_only() -> None:
    torch.manual_seed(23)
    base = EntityTransformerBlock(32, 4, 64)
    adapted = EntityTransformerBlock(32, 4, 64, dora_rank=4, dora_alpha=4.0)
    missing, unexpected = adapted.load_state_dict(base.state_dict(), strict=False)
    assert unexpected == []
    assert set(missing) == {
        "dora_qkv_A",
        "dora_qkv_B",
        "dora_qkv_m",
        "dora_proj_A",
        "dora_proj_B",
        "dora_proj_m",
    }
    assert torch.count_nonzero(adapted.dora_qkv_B) == 0
    assert torch.count_nonzero(adapted.dora_proj_B) == 0
    adapted.reset_dora_magnitudes()
    x = torch.randn(2, 6, 32)
    bias = torch.zeros(1, 4, 6, 6)
    torch.testing.assert_close(base(x, bias), adapted(x, bias), rtol=1e-6, atol=1e-7)
    for name, parameter in adapted.named_parameters():
        parameter.requires_grad_("dora_" in name)
    muon, adam = build_muon_adamw_optimizers(adapted)
    assert not any(
        parameter.requires_grad
        for group in muon.param_groups
        for parameter in group["params"]
    )
    assert sum(len(group["params"]) for group in adam.param_groups) == 6


def test_gated_residual_starts_identical_and_gate_uses_adam() -> None:
    torch.manual_seed(29)
    base = EntityTransformerBlock(32, 4, 64)
    adapted = EntityTransformerBlock(32, 4, 64, gated_residual=True)
    missing, unexpected = adapted.load_state_dict(base.state_dict(), strict=False)
    assert unexpected == []
    assert set(missing) == {
        "attn_residual_gate.weight",
        "attn_residual_gate.bias",
        "mlp_residual_gate.weight",
        "mlp_residual_gate.bias",
    }
    x = torch.randn(2, 6, 32)
    bias = torch.zeros(1, 4, 6, 6)
    torch.testing.assert_close(base(x, bias), adapted(x, bias), rtol=0, atol=0)
    muon, adam = build_muon_adamw_optimizers(adapted)
    gate_params = [
        parameter for name, parameter in adapted.named_parameters()
        if "residual_gate" in name
    ]
    assert len(gate_params) == 4
    gate_ids = {id(parameter) for parameter in gate_params}
    muon_ids = {
        id(parameter)
        for group in muon.param_groups
        for parameter in group["params"]
    }
    adam_ids = {
        id(parameter)
        for group in adam.param_groups
        for parameter in group["params"]
    }
    assert gate_ids.isdisjoint(muon_ids)
    assert gate_ids <= adam_ids


def test_extra_zero_block_is_function_preserving_at_initialization() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig

    model = BalatroEntityNet(
        ModelConfig(
            d_model=32,
            n_layers=1,
            n_heads=4,
            d_ff=64,
            d_subset=16,
            num_value_bins=8,
            extra_zero_block=True,
        )
    )
    assert len(model.blocks) == 2
    added = model.blocks[-1]
    assert torch.count_nonzero(added.proj.weight) == 0
    assert torch.count_nonzero(added.fc2.weight) == 0
    assert torch.count_nonzero(added.fc2.bias) == 0


def test_subset_width_expansion_preserves_output_path() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat

    common = dict(d_model=32, n_layers=1, n_heads=4, d_ff=64, num_value_bins=8)
    narrow = BalatroEntityNet(ModelConfig(d_subset=16, **common))
    wide = BalatroEntityNet(ModelConfig(d_subset=32, **common))
    patched = load_state_dict_compat(wide, narrow.state_dict())
    assert "play_out.weight" in patched
    assert "future_play.0.weight" in patched
    assert torch.count_nonzero(wide.play_out.weight[:, 16:]) == 0
    assert torch.count_nonzero(wide.disc_out.weight[:, 16:]) == 0
    assert torch.count_nonzero(wide.future_play[0].weight[:, 16:]) == 0
    assert torch.count_nonzero(wide.future_play[0].weight[16:]) == 0


def test_phase_residual_gating_starts_identical() -> None:
    torch.manual_seed(31)
    base = EntityTransformerBlock(32, 4, 64)
    phase_gated = EntityTransformerBlock(32, 4, 64, phase_residual_gating=True)
    missing, unexpected = phase_gated.load_state_dict(base.state_dict(), strict=False)
    assert unexpected == []
    assert set(missing) == {"phase_attn_logit", "phase_mlp_logit"}
    x = torch.randn(2, 6, 32)
    bias = torch.zeros(1, 4, 6, 6)
    phase = torch.tensor([0, 3], dtype=torch.long)
    torch.testing.assert_close(base(x, bias), phase_gated(x, bias, phase), rtol=0, atol=0)


def test_history_adapter_is_zero_initialized() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig

    model = BalatroEntityNet(
        ModelConfig(
            d_model=32,
            n_layers=1,
            n_heads=4,
            d_ff=64,
            d_subset=16,
            num_value_bins=8,
            history_adapter_dim=16,
        )
    )
    assert torch.count_nonzero(model.history_adapter[-1].weight) == 0
    assert torch.count_nonzero(model.history_adapter[-1].bias) == 0


def test_candidate_cross_attention_is_zero_initialized_and_masked() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig

    model = BalatroEntityNet(
        ModelConfig(
            d_model=32,
            n_layers=1,
            n_heads=4,
            d_ff=64,
            d_subset=16,
            num_value_bins=8,
            candidate_attn_queries=4,
        )
    )
    candidates = torch.randn(2, 637, 16)
    valid = torch.zeros(2, 637, dtype=torch.bool)
    valid[:, :5] = True
    context = model._candidate_context(candidates, model.play_candidate_queries, valid)
    assert torch.isfinite(context).all()
    assert torch.count_nonzero(model.play_candidate_out[-1].weight) == 0
    assert torch.count_nonzero(model.disc_candidate_out[-1].weight) == 0


def test_top_candidate_attention_is_zero_initialized_and_masked() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig

    model = BalatroEntityNet(
        ModelConfig(
            d_model=32,
            n_layers=1,
            n_heads=4,
            d_ff=64,
            d_subset=16,
            num_value_bins=8,
            top_candidate_attn_k=4,
        )
    )
    candidates = torch.randn(2, 20, 16)
    scores = torch.randn(2, 20)
    valid = torch.zeros(2, 20, dtype=torch.bool)
    valid[:, :3] = True
    context, indices, selected_valid = model._top_candidate_context(
        candidates, scores, valid, 4
    )
    assert torch.isfinite(context).all()
    assert indices.shape == (2, 4)
    assert selected_valid.shape == (2, 4)
    assert torch.count_nonzero(model.play_top_candidate_out[-1].weight) == 0
    assert torch.count_nonzero(model.disc_top_candidate_out[-1].weight) == 0


def test_pairwise_difference_reranker_is_zero_initialized_and_counted() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig

    model = BalatroEntityNet(
        ModelConfig(
            d_model=32,
            n_layers=1,
            n_heads=4,
            d_ff=64,
            d_subset=64,
            num_value_bins=8,
            pairwise_difference_dim=64,
            pairwise_difference_top_k=16,
        )
    )
    pair_params = sum(
        parameter.numel()
        for name, parameter in model.named_parameters()
        if name.startswith("pairwise_difference_")
    )
    assert pair_params == 12_417
    assert torch.count_nonzero(model.pairwise_difference_play_out.weight) == 0
    assert torch.count_nonzero(model.pairwise_difference_play_out.bias) == 0


def test_pairwise_difference_residual_is_masked_and_matches_pair_formula() -> None:
    import torch.nn as nn

    from prnt.model import BalatroEntityNet

    torch.manual_seed(83)
    dim = 8
    hidden = 12
    top_k = 4
    candidates = torch.randn(1, 20, dim)
    scores = torch.randn(1, 20)
    valid = torch.zeros(1, 20, dtype=torch.bool)
    valid[0, [1, 4, 10]] = True
    # Invalid positions outrank legal positions.  Masking must prevent them from
    # entering top-K, and the valid-pair denominator must be three, not four.
    scores[0, ~valid[0]] = 100.0
    encoder = nn.Sequential(nn.Linear(3 * dim, hidden), nn.Tanh())
    out_head = nn.Linear(hidden, 1)

    residual = BalatroEntityNet._pairwise_difference_residual(
        candidates, scores, valid, top_k, encoder, out_head
    )
    assert residual.shape == scores.shape
    assert torch.isfinite(residual).all()
    assert torch.count_nonzero(residual[~valid]) == 0

    indices = scores.masked_fill(~valid, -1e9).topk(top_k, dim=1).indices
    selected_valid = torch.gather(valid, 1, indices)
    assert int(selected_valid.sum()) == 3
    selected = candidates.gather(
        1, indices.unsqueeze(-1).expand(-1, -1, dim)
    )
    left = selected.unsqueeze(2).expand(-1, -1, top_k, -1)
    right = selected.unsqueeze(1).expand(-1, top_k, -1, -1)
    pair_scores = out_head(encoder(torch.cat((left, right, left - right), -1))).squeeze(-1)
    pair_valid = selected_valid.unsqueeze(1).to(pair_scores.dtype)
    expected_delta = (
        pair_scores * pair_valid
    ).sum(dim=2) / pair_valid.sum(dim=2).clamp_min(1.0)
    expected_delta = expected_delta * selected_valid.to(expected_delta.dtype)
    expected = scores.new_zeros(scores.shape)
    expected.scatter_(1, indices, expected_delta.to(expected.dtype))
    torch.testing.assert_close(residual, expected, rtol=1e-6, atol=1e-6)

    unselected_legal = valid.clone()
    unselected_legal.scatter_(1, indices, False)
    assert torch.count_nonzero(residual[unselected_legal]) == 0


def test_pairwise_difference_preserves_base_outputs_and_old_checkpoints() -> None:
    from prnt.env import ACTION_DIM, D_GLOBAL, D_PREVIEW, D_TOKEN, MAX_TOKENS, NUM_SUBSETS
    from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat

    common = dict(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        d_subset=16,
        num_value_bins=8,
    )
    base = BalatroEntityNet(ModelConfig(**common)).eval()
    adapted = BalatroEntityNet(
        ModelConfig(
            **common,
            pairwise_difference_dim=16,
            pairwise_difference_top_k=4,
        )
    ).eval()
    patched = load_state_dict_compat(adapted, base.state_dict())
    expected_missing = {
        "pairwise_difference_pair.0.weight",
        "pairwise_difference_pair.0.bias",
        "pairwise_difference_play_out.weight",
        "pairwise_difference_play_out.bias",
    }
    assert expected_missing <= set(patched)
    assert torch.count_nonzero(adapted.pairwise_difference_play_out.weight) == 0
    assert torch.count_nonzero(adapted.pairwise_difference_play_out.bias) == 0

    g = torch.zeros(1, D_GLOBAL)
    valid = torch.zeros(1, MAX_TOKENS, dtype=torch.bool)
    valid[:, :10] = True
    kind = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    center = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    slot = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    feats = torch.randn(1, MAX_TOKENS, D_TOKEN)
    previews = torch.randn(1, NUM_SUBSETS, D_PREVIEW)
    mask = torch.ones(1, ACTION_DIM, dtype=torch.bool)
    with torch.inference_mode():
        expected = base(g, valid, kind, center, slot, feats, previews, mask, None)
        actual = adapted(g, valid, kind, center, slot, feats, previews, mask, None)
    torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
    torch.testing.assert_close(actual[6], expected[6], rtol=0, atol=0)


def test_pairwise_difference_pair_encoder_receives_gradient_after_head_opens() -> None:
    from prnt.env import ACTION_DIM, D_GLOBAL, D_PREVIEW, D_TOKEN, MAX_TOKENS, NUM_SUBSETS
    from prnt.model import BalatroEntityNet, ModelConfig

    model = BalatroEntityNet(
        ModelConfig(
            d_model=32,
            n_layers=1,
            n_heads=4,
            d_ff=64,
            d_subset=16,
            num_value_bins=8,
            pairwise_difference_dim=16,
            pairwise_difference_top_k=4,
        )
    )
    with torch.no_grad():
        model.pairwise_difference_play_out.weight.fill_(0.01)
        model.pairwise_difference_play_out.bias.fill_(0.002)
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith("pairwise_difference_"))

    g = torch.zeros(1, D_GLOBAL)
    valid = torch.zeros(1, MAX_TOKENS, dtype=torch.bool)
    valid[:, :10] = True
    kind = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    center = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    slot = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    feats = torch.randn(1, MAX_TOKENS, D_TOKEN)
    previews = torch.randn(1, NUM_SUBSETS, D_PREVIEW)
    mask = torch.ones(1, ACTION_DIM, dtype=torch.bool)
    logits = model(g, valid, kind, center, slot, feats, previews, mask, None)[0]
    logits[:, :637].sum().backward()
    encoder_grad = model.pairwise_difference_pair[0].weight.grad
    head_grad = model.pairwise_difference_play_out.weight.grad
    assert encoder_grad is not None and torch.isfinite(encoder_grad).all()
    assert torch.count_nonzero(encoder_grad) > 0
    assert head_grad is not None and torch.isfinite(head_grad).all()
    assert torch.count_nonzero(head_grad) > 0


def test_phase_mlp_experts_start_identical() -> None:
    torch.manual_seed(37)
    base = EntityTransformerBlock(32, 4, 64)
    adapted = EntityTransformerBlock(32, 4, 64, phase_mlp_expert_dim=8)
    missing, unexpected = adapted.load_state_dict(base.state_dict(), strict=False)
    assert unexpected == []
    assert len(adapted.phase_mlp_experts) == 6
    assert all(torch.count_nonzero(expert[-1].weight) == 0 for expert in adapted.phase_mlp_experts)
    x = torch.randn(4, 6, 32)
    bias = torch.zeros(1, 4, 6, 6)
    phase = torch.tensor([0, 1, 3, 5])
    torch.testing.assert_close(base(x, bias), adapted(x, bias, phase), rtol=0, atol=0)


def test_card_subset_value_heads_are_zero_initialized() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig

    model = BalatroEntityNet(
        ModelConfig(
            d_model=32,
            n_layers=1,
            n_heads=4,
            d_ff=64,
            d_subset=16,
            num_value_bins=8,
            card_subset_value_dim=16,
        )
    )
    assert torch.count_nonzero(model.play_card_value_head[-1].weight) == 0
    assert torch.count_nonzero(model.play_card_value_head[-1].bias) == 0
    assert torch.count_nonzero(model.disc_card_value_head[-1].weight) == 0
    assert torch.count_nonzero(model.disc_card_value_head[-1].bias) == 0


def test_extra_parallel_attention_starts_identical() -> None:
    torch.manual_seed(41)
    base = EntityTransformerBlock(32, 4, 64)
    adapted = EntityTransformerBlock(32, 4, 64, extra_parallel_attn_heads=2)
    missing, unexpected = adapted.load_state_dict(base.state_dict(), strict=False)
    assert unexpected == []
    assert set(missing) == {
        "extra_attn_norm.weight",
        "extra_attn_norm.bias",
        "extra_attn_qkv.weight",
        "extra_attn_proj.weight",
        "extra_attn_proj.bias",
    }
    assert torch.count_nonzero(adapted.extra_attn_proj.weight) == 0
    assert torch.count_nonzero(adapted.extra_attn_proj.bias) == 0
    x = torch.randn(2, 6, 32)
    bias = torch.zeros(1, 4, 6, 6)
    torch.testing.assert_close(base(x, bias), adapted(x, bias), rtol=0, atol=0)


def test_hierarchical_family_gate_is_zero_initialized() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig

    model = BalatroEntityNet(
        ModelConfig(
            d_model=32,
            n_layers=1,
            n_heads=4,
            d_ff=64,
            d_subset=16,
            num_value_bins=8,
            hierarchical_family_gate=True,
        )
    )
    assert torch.count_nonzero(model.family_gate[-1].weight) == 0
    assert torch.count_nonzero(model.family_gate[-1].bias) == 0


def test_two_stage_card_role_scorers_are_zero_initialized() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig

    model = BalatroEntityNet(
        ModelConfig(
            d_model=32,
            n_layers=1,
            n_heads=4,
            d_ff=64,
            d_subset=16,
            num_value_bins=8,
            card_role_head_dim=32,
        )
    )
    assert torch.count_nonzero(model.play_card_role_scorer[-1].weight) == 0
    assert torch.count_nonzero(model.play_card_role_scorer[-1].bias) == 0
    assert torch.count_nonzero(model.disc_card_role_scorer[-1].weight) == 0
    assert torch.count_nonzero(model.disc_card_role_scorer[-1].bias) == 0


def test_learned_subset_attention_output_projection_is_zero() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig

    model = BalatroEntityNet(
        ModelConfig(
            d_model=32,
            n_layers=1,
            n_heads=4,
            d_ff=64,
            d_subset=16,
            num_value_bins=8,
            sub_attn=True,
            sub_attn_learned_qkv=True,
        )
    )
    assert torch.count_nonzero(model.play_sub_attn_o.weight) == 0
    assert torch.count_nonzero(model.play_sub_attn_o.bias) == 0
    assert torch.count_nonzero(model.disc_sub_attn_o.weight) == 0
    assert torch.count_nonzero(model.disc_sub_attn_o.bias) == 0


def test_subset_attention_slot_gates_start_at_one() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig

    model = BalatroEntityNet(
        ModelConfig(
            d_model=32,
            n_layers=1,
            n_heads=4,
            d_ff=64,
            d_subset=16,
            num_value_bins=8,
            sub_attn=True,
            sub_attn_slot_gates=True,
        )
    )
    assert torch.equal(model.play_attn_slot_gate, torch.ones(10))
    assert torch.equal(model.disc_attn_slot_gate, torch.ones(10))


def test_subset_attention_dual_injection_gates_start_at_zero() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig

    model = BalatroEntityNet(
        ModelConfig(
            d_model=32,
            n_layers=1,
            n_heads=4,
            d_ff=64,
            d_subset=16,
            num_value_bins=8,
            sub_attn=True,
            sub_attn_dual_injection=True,
        )
    )
    assert model.play_attn_post_gate.item() == 0.0
    assert model.disc_attn_post_gate.item() == 0.0


def test_subset_attention_log_temperature_starts_at_zero() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig

    model = BalatroEntityNet(
        ModelConfig(
            d_model=32,
            n_layers=1,
            n_heads=4,
            d_ff=64,
            d_subset=16,
            num_value_bins=8,
            sub_attn=True,
            sub_attn_learnable_temp=True,
        )
    )
    assert model.play_sub_attn_log_temp.item() == 0.0
    assert model.disc_sub_attn_log_temp.item() == 0.0


def test_shared_actor_critic_adapter_is_zero_initialized() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig

    model = BalatroEntityNet(
        ModelConfig(
            d_model=32,
            n_layers=1,
            n_heads=4,
            d_ff=64,
            d_subset=16,
            num_value_bins=8,
            shared_ac_adapter_dim=16,
        )
    )
    assert torch.count_nonzero(model.shared_ac_adapter[-1].weight) == 0
    assert torch.count_nonzero(model.shared_ac_adapter[-1].bias) == 0


def test_hand_summary_outputs_are_zero_initialized() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig

    model = BalatroEntityNet(
        ModelConfig(
            d_model=32,
            n_layers=1,
            n_heads=4,
            d_ff=64,
            d_subset=16,
            num_value_bins=8,
            hand_summary_dim=16,
        )
    )
    assert torch.count_nonzero(model.play_hand_summary_out.weight) == 0
    assert torch.count_nonzero(model.play_hand_summary_out.bias) == 0
    assert torch.count_nonzero(model.disc_hand_summary_out.weight) == 0
    assert torch.count_nonzero(model.disc_hand_summary_out.bias) == 0


def test_hand_summary_film_outputs_are_zero_initialized() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig

    model = BalatroEntityNet(
        ModelConfig(
            d_model=32,
            n_layers=1,
            n_heads=4,
            d_ff=64,
            d_subset=16,
            num_value_bins=8,
            hand_summary_dim=16,
            hand_summary_film=True,
        )
    )
    assert torch.count_nonzero(model.play_hand_summary_film[-1].weight) == 0
    assert torch.count_nonzero(model.play_hand_summary_film[-1].bias) == 0
    assert torch.count_nonzero(model.disc_hand_summary_film[-1].weight) == 0
    assert torch.count_nonzero(model.disc_hand_summary_film[-1].bias) == 0


def test_phase_film_identity_initialization_and_inactive_routes() -> None:
    torch.manual_seed(43)
    base = EntityTransformerBlock(32, 4, 64)
    adapted = EntityTransformerBlock(32, 4, 64, phase_film_routes=5)
    missing, unexpected = adapted.load_state_dict(base.state_dict(), strict=False)
    assert unexpected == []
    assert set(missing) == {
        "phase_film_attn_gamma",
        "phase_film_attn_beta",
        "phase_film_mlp_gamma",
        "phase_film_mlp_beta",
    }
    assert torch.equal(adapted.phase_film_attn_gamma, torch.ones(5, 32))
    assert torch.count_nonzero(adapted.phase_film_attn_beta) == 0
    assert torch.equal(adapted.phase_film_mlp_gamma, torch.ones(5, 32))
    assert torch.count_nonzero(adapted.phase_film_mlp_beta) == 0
    x = torch.randn(4, 6, 32)
    bias = torch.zeros(1, 4, 6, 6)
    routes = torch.tensor([0, 1, 2, 4], dtype=torch.long)
    torch.testing.assert_close(
        base(x, bias), adapted(x, bias, phase_film_route=routes), rtol=0, atol=0
    )
    inactive = torch.tensor([-1, -1, -1, -1], dtype=torch.long)
    torch.testing.assert_close(
        base(x, bias), adapted(x, bias, phase_film_route=inactive), rtol=0, atol=0
    )


def test_phase_film_five_route_mapping_handles_target_and_inactive() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig

    model = BalatroEntityNet(
        ModelConfig(
            d_model=32,
            n_layers=1,
            n_heads=4,
            d_ff=64,
            d_subset=16,
            num_value_bins=8,
            phase_film_routes=5,
        )
    )
    one_hot = torch.eye(7)
    assert model._phase_film_route(one_hot).tolist() == [0, 1, -1, 2, 3, -1, 4]


def test_phase_film_parameters_use_adam_not_muon() -> None:
    block = EntityTransformerBlock(32, 4, 64, phase_film_routes=5)
    muon, adam = build_muon_adamw_optimizers(block)
    film_ids = {
        id(parameter)
        for name, parameter in block.named_parameters()
        if "phase_film_" in name
    }
    muon_ids = {
        id(parameter)
        for group in muon.param_groups
        for parameter in group["params"]
    }
    adam_ids = {
        id(parameter)
        for group in adam.param_groups
        for parameter in group["params"]
    }
    assert film_ids.isdisjoint(muon_ids)
    assert film_ids <= adam_ids
    assert sum(block.get_parameter(name).numel() for name in block.state_dict() if "phase_film_" in name) == 5 * 4 * 32


def test_phase_film_receives_gradients_only_on_active_routes() -> None:
    block = EntityTransformerBlock(32, 4, 64, phase_film_routes=5)
    for name, parameter in block.named_parameters():
        parameter.requires_grad_("phase_film_" in name)
    x = torch.randn(5, 6, 32, requires_grad=False)
    bias = torch.zeros(1, 4, 6, 6)
    routes = torch.tensor([0, 1, 2, -1, 4], dtype=torch.long)
    output = block(x, bias, phase_film_route=routes)
    output.square().mean().backward()
    for parameter in (
        block.phase_film_attn_gamma,
        block.phase_film_attn_beta,
        block.phase_film_mlp_gamma,
        block.phase_film_mlp_beta,
    ):
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
    # Route 3 is present only in the inactive (-1) sample and must stay unused.
    assert torch.count_nonzero(block.phase_film_attn_gamma.grad[3]) == 0
    assert torch.count_nonzero(block.phase_film_attn_beta.grad[3]) == 0
    assert torch.count_nonzero(block.phase_film_mlp_gamma.grad[3]) == 0
    assert torch.count_nonzero(block.phase_film_mlp_beta.grad[3]) == 0


def test_shared_candidate_projection_heads_are_zero_initialized() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig

    model = BalatroEntityNet(
        ModelConfig(
            d_model=32,
            n_layers=1,
            n_heads=4,
            d_ff=64,
            d_subset=16,
            num_value_bins=8,
            shared_candidate_projection_dim=16,
        )
    )
    for head in (
        model.shared_candidate_play_head,
        model.shared_candidate_disc_head,
        model.shared_candidate_future_play_head,
        model.shared_candidate_future_disc_head,
    ):
        assert torch.count_nonzero(head.weight) == 0
        assert torch.count_nonzero(head.bias) == 0


def test_shared_candidate_projection_preserves_base_outputs() -> None:
    from prnt.env import ACTION_DIM, D_GLOBAL, D_PREVIEW, D_TOKEN, MAX_TOKENS, NUM_SUBSETS
    from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat

    cfg = ModelConfig(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        d_subset=16,
        num_value_bins=8,
    )
    base = BalatroEntityNet(cfg).eval()
    adapted = BalatroEntityNet(
        ModelConfig(
            d_model=32,
            n_layers=1,
            n_heads=4,
            d_ff=64,
            d_subset=16,
            num_value_bins=8,
            shared_candidate_projection_dim=16,
        )
    ).eval()
    load_state_dict_compat(adapted, base.state_dict())

    g = torch.zeros(1, D_GLOBAL)
    valid = torch.zeros(1, MAX_TOKENS, dtype=torch.bool)
    valid[:, :10] = True
    kind = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    center = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    slot = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    feats = torch.randn(1, MAX_TOKENS, D_TOKEN)
    previews = torch.zeros(1, NUM_SUBSETS, D_PREVIEW)
    mask = torch.ones(1, ACTION_DIM, dtype=torch.bool)
    with torch.inference_mode():
        expected = base(g, valid, kind, center, slot, feats, previews, mask, None)
        actual = adapted(g, valid, kind, center, slot, feats, previews, mask, None)
    torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
    torch.testing.assert_close(actual[6], expected[6], rtol=0, atol=0)


def test_attention_head_output_gate_is_identity_initialized() -> None:
    torch.manual_seed(71)
    base = EntityTransformerBlock(32, 4, 64)
    gated = EntityTransformerBlock(32, 4, 64, attention_head_gate=True)
    missing, unexpected = gated.load_state_dict(base.state_dict(), strict=False)
    assert unexpected == []
    assert set(missing) == {"attn_head_gate"}
    assert torch.equal(gated.attn_head_gate, torch.ones(4))
    x = torch.randn(2, 6, 32)
    bias = torch.zeros(1, 4, 6, 6)
    torch.testing.assert_close(base(x, bias), gated(x, bias), rtol=0, atol=0)


def test_attention_head_output_gate_coexists_with_extra_parallel_heads() -> None:
    torch.manual_seed(73)
    base = EntityTransformerBlock(32, 4, 64, extra_parallel_attn_heads=2)
    with torch.no_grad():
        base.extra_attn_proj.weight.normal_(0.0, 0.02)
        base.extra_attn_proj.bias.normal_(0.0, 0.02)
    gated = EntityTransformerBlock(
        32, 4, 64, extra_parallel_attn_heads=2, attention_head_gate=True
    )
    missing, unexpected = gated.load_state_dict(base.state_dict(), strict=False)
    assert unexpected == []
    assert set(missing) == {"attn_head_gate"}
    x = torch.randn(2, 6, 32)
    bias = torch.zeros(1, 4, 6, 6)
    torch.testing.assert_close(base(x, bias), gated(x, bias), rtol=0, atol=0)


def test_counterfactual_comparator_outputs_are_zero_initialized() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig

    model = BalatroEntityNet(
        ModelConfig(
            d_model=32,
            n_layers=1,
            n_heads=4,
            d_ff=64,
            d_subset=16,
            num_value_bins=8,
            counterfactual_compare_dim=16,
        )
    )
    for head in (
        model.counterfactual_play_out,
        model.counterfactual_disc_out,
    ):
        assert torch.count_nonzero(head.weight) == 0
        assert torch.count_nonzero(head.bias) == 0


def test_counterfactual_comparator_preserves_base_outputs() -> None:
    from prnt.env import ACTION_DIM, D_GLOBAL, D_PREVIEW, D_TOKEN, MAX_TOKENS, NUM_SUBSETS
    from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat

    cfg = ModelConfig(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        d_subset=16,
        num_value_bins=8,
    )
    base = BalatroEntityNet(cfg).eval()
    adapted = BalatroEntityNet(
        ModelConfig(
            d_model=32,
            n_layers=1,
            n_heads=4,
            d_ff=64,
            d_subset=16,
            num_value_bins=8,
            counterfactual_compare_dim=16,
        )
    ).eval()
    load_state_dict_compat(adapted, base.state_dict())

    g = torch.zeros(1, D_GLOBAL)
    valid = torch.zeros(1, MAX_TOKENS, dtype=torch.bool)
    valid[:, :10] = True
    kind = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    center = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    slot = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    feats = torch.randn(1, MAX_TOKENS, D_TOKEN)
    previews = torch.zeros(1, NUM_SUBSETS, D_PREVIEW)
    mask = torch.ones(1, ACTION_DIM, dtype=torch.bool)
    with torch.inference_mode():
        expected = base(g, valid, kind, center, slot, feats, previews, mask, None)
        actual = adapted(g, valid, kind, center, slot, feats, previews, mask, None)
    torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
    torch.testing.assert_close(actual[6], expected[6], rtol=0, atol=0)


def test_counterfactual_future_comparator_is_zero_initialized() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig

    model = BalatroEntityNet(
        ModelConfig(
            d_model=32,
            n_layers=1,
            n_heads=4,
            d_ff=64,
            d_subset=16,
            num_value_bins=8,
            counterfactual_compare_dim=16,
            counterfactual_future=True,
        )
    )
    for head in (
        model.counterfactual_future_play_out,
        model.counterfactual_future_disc_out,
    ):
        assert torch.count_nonzero(head.weight) == 0
        assert torch.count_nonzero(head.bias) == 0


def test_cross_layer_highway_is_zero_initialized_and_sized() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig

    model = BalatroEntityNet(
        ModelConfig(
            d_model=32,
            n_layers=4,
            n_heads=4,
            d_ff=64,
            d_subset=16,
            num_value_bins=8,
            cross_layer_highway_dim=8,
        )
    )
    assert torch.count_nonzero(model.cross_layer_highway_up.weight) == 0
    assert torch.count_nonzero(model.cross_layer_highway_up.bias) == 0
    highway_params = sum(
        p.numel()
        for name, p in model.named_parameters()
        if name.startswith("cross_layer_highway_")
    )
    # LayerNorm(32)=64, Linear(32->8)=264, Linear(8->32)=288
    assert highway_params == 616


def test_cross_layer_highway_preserves_base_outputs() -> None:
    from prnt.env import ACTION_DIM, D_GLOBAL, D_PREVIEW, D_TOKEN, MAX_TOKENS, NUM_SUBSETS
    from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat

    common = dict(
        d_model=32,
        n_layers=4,
        n_heads=4,
        d_ff=64,
        d_subset=16,
        num_value_bins=8,
    )
    base = BalatroEntityNet(ModelConfig(**common)).eval()
    adapted = BalatroEntityNet(
        ModelConfig(**common, cross_layer_highway_dim=16)
    ).eval()
    load_state_dict_compat(adapted, base.state_dict())

    g = torch.zeros(1, D_GLOBAL)
    valid = torch.zeros(1, MAX_TOKENS, dtype=torch.bool)
    valid[:, :10] = True
    kind = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    center = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    slot = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    feats = torch.randn(1, MAX_TOKENS, D_TOKEN)
    previews = torch.zeros(1, NUM_SUBSETS, D_PREVIEW)
    mask = torch.ones(1, ACTION_DIM, dtype=torch.bool)
    with torch.inference_mode():
        expected = base(g, valid, kind, center, slot, feats, previews, mask, None)
        actual = adapted(g, valid, kind, center, slot, feats, previews, mask, None)
    torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
    torch.testing.assert_close(actual[6], expected[6], rtol=0, atol=0)


def test_counterfactual_future_comparator_preserves_all_outputs() -> None:
    from prnt.env import ACTION_DIM, D_GLOBAL, D_PREVIEW, D_TOKEN, MAX_TOKENS, NUM_SUBSETS
    from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat

    common = dict(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        d_subset=16,
        num_value_bins=8,
    )
    base = BalatroEntityNet(ModelConfig(**common)).eval()
    adapted = BalatroEntityNet(
        ModelConfig(
            **common,
            counterfactual_compare_dim=16,
            counterfactual_future=True,
        )
    ).eval()
    load_state_dict_compat(adapted, base.state_dict())
    g = torch.zeros(1, D_GLOBAL)
    valid = torch.zeros(1, MAX_TOKENS, dtype=torch.bool)
    valid[:, :10] = True
    kind = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    center = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    slot = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    feats = torch.randn(1, MAX_TOKENS, D_TOKEN)
    previews = torch.zeros(1, NUM_SUBSETS, D_PREVIEW)
    mask = torch.ones(1, ACTION_DIM, dtype=torch.bool)
    with torch.inference_mode():
        expected = base(g, valid, kind, center, slot, feats, previews, mask, None)
        actual = adapted(g, valid, kind, center, slot, feats, previews, mask, None)
    torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
    torch.testing.assert_close(actual[6], expected[6], rtol=0, atol=0)


def test_counterfactual_future_heads_receive_gradients() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig

    model = BalatroEntityNet(
        ModelConfig(
            d_model=32,
            n_layers=1,
            n_heads=4,
            d_ff=64,
            d_subset=16,
            num_value_bins=8,
            counterfactual_compare_dim=16,
            counterfactual_future=True,
        )
    ).train()
    pair = torch.randn(2, 637, 8, requires_grad=True)
    out = model.counterfactual_future_play_out(pair).sum()
    out.backward()
    assert model.counterfactual_future_play_out.weight.grad is not None
    assert torch.isfinite(model.counterfactual_future_play_out.weight.grad).all()
    assert torch.count_nonzero(model.counterfactual_future_play_out.weight.grad) > 0


def test_shared_card_role_future_heads_are_zero_initialized() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig

    model = BalatroEntityNet(
        ModelConfig(
            d_model=32,
            n_layers=1,
            n_heads=4,
            d_ff=64,
            d_subset=16,
            num_value_bins=8,
            card_role_future_dim=16,
        )
    )
    for head in (
        model.shared_card_role_future_play_head,
        model.shared_card_role_future_disc_head,
        model.shared_card_role_future_future_play_head,
        model.shared_card_role_future_future_disc_head,
    ):
        assert torch.count_nonzero(head.weight) == 0
        assert torch.count_nonzero(head.bias) == 0


def test_shared_card_role_future_preserves_base_outputs() -> None:
    from prnt.env import ACTION_DIM, D_GLOBAL, D_PREVIEW, D_TOKEN, MAX_TOKENS, NUM_SUBSETS
    from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat

    common = dict(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        d_subset=16,
        num_value_bins=8,
    )
    torch.manual_seed(53)
    base = BalatroEntityNet(ModelConfig(**common)).eval()
    adapted = BalatroEntityNet(
        ModelConfig(card_role_future_dim=16, **common)
    ).eval()
    load_state_dict_compat(adapted, base.state_dict())

    g = torch.zeros(1, D_GLOBAL)
    valid = torch.zeros(1, MAX_TOKENS, dtype=torch.bool)
    valid[:, :10] = True
    kind = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    center = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    slot = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    feats = torch.randn(1, MAX_TOKENS, D_TOKEN)
    previews = torch.zeros(1, NUM_SUBSETS, D_PREVIEW)
    mask = torch.ones(1, ACTION_DIM, dtype=torch.bool)
    with torch.inference_mode():
        expected = base(g, valid, kind, center, slot, feats, previews, mask, None)
        actual = adapted(g, valid, kind, center, slot, feats, previews, mask, None)
    torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
    torch.testing.assert_close(actual[6], expected[6], rtol=0, atol=0)


def test_shared_card_role_future_loss_reaches_encoder() -> None:
    from prnt.env import ACTION_DIM, D_GLOBAL, D_PREVIEW, D_TOKEN, MAX_TOKENS, NUM_SUBSETS
    from prnt.model import BalatroEntityNet, ModelConfig

    model = BalatroEntityNet(
        ModelConfig(
            d_model=32,
            n_layers=1,
            n_heads=4,
            d_ff=64,
            d_subset=16,
            num_value_bins=8,
            card_role_future_dim=8,
        )
    )
    with torch.no_grad():
        for head in (
            model.shared_card_role_future_future_play_head,
            model.shared_card_role_future_future_disc_head,
        ):
            head.weight.fill_(0.01)
    g = torch.zeros(1, D_GLOBAL)
    valid = torch.zeros(1, MAX_TOKENS, dtype=torch.bool)
    valid[:, :10] = True
    kind = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    center = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    slot = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    feats = torch.randn(1, MAX_TOKENS, D_TOKEN)
    previews = torch.zeros(1, NUM_SUBSETS, D_PREVIEW)
    mask = torch.ones(1, ACTION_DIM, dtype=torch.bool)
    future = model(g, valid, kind, center, slot, feats, previews, mask, None)[6]
    loss = future[:, :1274].square().mean()
    loss.backward()
    grad = model.shared_card_role_future_encoder[-1].weight.grad
    assert grad is not None and torch.isfinite(grad).all()
    assert torch.count_nonzero(grad) > 0


def test_phase_logit_residual_is_zero_initialized_and_routes_correctly() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig

    model = BalatroEntityNet(
        ModelConfig(
            d_model=32,
            n_layers=1,
            n_heads=4,
            d_ff=64,
            d_subset=16,
            num_value_bins=8,
            phase_logit_residual_dim=16,
        )
    )
    for head in model.phase_logit_residual_heads.values():
        assert torch.count_nonzero(head.weight) == 0
        assert torch.count_nonzero(head.bias) == 0
    one_hot = torch.eye(7)
    assert model._phase_action_route(one_hot).tolist() == [0, 1, -1, 2, 3, -1, 4]
    phase_residual_params = [
        parameter
        for name, parameter in model.named_parameters()
        if name.startswith("phase_logit_residual_")
    ]
    assert sum(parameter.numel() for parameter in phase_residual_params) == 24_583


def test_phase_logit_residual_preserves_base_outputs_for_all_phases() -> None:
    from prnt.env import ACTION_DIM, D_GLOBAL, D_PREVIEW, D_TOKEN, MAX_TOKENS, NUM_SUBSETS
    from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat

    common = dict(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        d_subset=16,
        num_value_bins=8,
    )
    base = BalatroEntityNet(ModelConfig(**common)).eval()
    adapted = BalatroEntityNet(
        ModelConfig(**common, phase_logit_residual_dim=16)
    ).eval()
    load_state_dict_compat(adapted, base.state_dict())

    g = torch.zeros(7, D_GLOBAL)
    g[torch.arange(7), torch.arange(7)] = 1.0
    valid = torch.zeros(7, MAX_TOKENS, dtype=torch.bool)
    valid[:, :10] = True
    kind = torch.zeros(7, MAX_TOKENS, dtype=torch.long)
    center = torch.zeros(7, MAX_TOKENS, dtype=torch.long)
    slot = torch.zeros(7, MAX_TOKENS, dtype=torch.long)
    feats = torch.randn(7, MAX_TOKENS, D_TOKEN)
    previews = torch.zeros(7, NUM_SUBSETS, D_PREVIEW)
    mask = torch.ones(7, ACTION_DIM, dtype=torch.bool)
    with torch.inference_mode():
        expected = base(g, valid, kind, center, slot, feats, previews, mask, None)
        actual = adapted(g, valid, kind, center, slot, feats, previews, mask, None)
    torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
    torch.testing.assert_close(actual[6], expected[6], rtol=0, atol=0)


def test_phase_logit_residual_heads_receive_gradients_only_for_routed_phase() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig

    model = BalatroEntityNet(
        ModelConfig(
            d_model=32,
            n_layers=1,
            n_heads=4,
            d_ff=64,
            d_subset=16,
            num_value_bins=8,
            phase_logit_residual_dim=16,
        )
    )
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith("phase_logit_residual_"))
    cls = torch.randn(1, 32, requires_grad=True)
    raw = torch.zeros(1, 1377)
    phase = torch.tensor([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]])  # Shop
    output = model._apply_phase_logit_residual(raw, cls, phase)
    # The zero-initialized residual equals zero; use a linear objective so the
    # routed readout receives a nonzero gradient on the first update.
    output.sum().backward()
    assert model.phase_logit_residual_heads["r2_buy"].weight.grad is not None
    assert torch.count_nonzero(model.phase_logit_residual_heads["r2_buy"].weight.grad) > 0
    assert torch.count_nonzero(model.phase_logit_residual_heads["r0_meta"].weight.grad) == 0
    assert torch.count_nonzero(model.phase_logit_residual_heads["r1_play"].weight.grad) == 0


def test_phase_head_lora_is_zero_initialized_and_parameter_bounded() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig

    model = BalatroEntityNet(
        ModelConfig(
            d_model=32,
            n_layers=1,
            n_heads=4,
            d_ff=64,
            d_subset=16,
            num_value_bins=8,
            phase_head_lora_rank=4,
            phase_head_lora_alpha=4.0,
        )
    )
    total = 0
    for name, parameter in model.named_parameters():
        if name.startswith("phase_head_lora_"):
            total += parameter.numel()
            if name.startswith("phase_head_lora_B."):
                assert torch.count_nonzero(parameter) == 0
    # Exact r=4 budget for the small test geometry across all legal head routes.
    assert total == 1400


def test_phase_head_lora_preserves_base_outputs_for_all_seven_phases() -> None:
    from prnt.env import ACTION_DIM, D_GLOBAL, D_PREVIEW, D_TOKEN, MAX_TOKENS, NUM_SUBSETS
    from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat

    common = dict(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        d_subset=16,
        num_value_bins=8,
    )
    base = BalatroEntityNet(ModelConfig(**common)).eval()
    adapted = BalatroEntityNet(
        ModelConfig(**common, phase_head_lora_rank=4, phase_head_lora_alpha=4.0)
    ).eval()
    load_state_dict_compat(adapted, base.state_dict())

    g = torch.zeros(7, D_GLOBAL)
    g[:, :7] = torch.eye(7)
    valid = torch.zeros(7, MAX_TOKENS, dtype=torch.bool)
    valid[:, :10] = True
    kind = torch.zeros(7, MAX_TOKENS, dtype=torch.long)
    center = torch.zeros(7, MAX_TOKENS, dtype=torch.long)
    slot = torch.zeros(7, MAX_TOKENS, dtype=torch.long)
    feats = torch.randn(7, MAX_TOKENS, D_TOKEN)
    previews = torch.zeros(7, NUM_SUBSETS, D_PREVIEW)
    mask = torch.ones(7, ACTION_DIM, dtype=torch.bool)
    with torch.inference_mode():
        expected = base(g, valid, kind, center, slot, feats, previews, mask, None)
        actual = adapted(g, valid, kind, center, slot, feats, previews, mask, None)
    torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
    torch.testing.assert_close(actual[6], expected[6], rtol=0, atol=0)


def test_phase_head_lora_routes_gradients_only_to_legal_phase_heads() -> None:
    from prnt.env import ACTION_DIM, D_GLOBAL, D_PREVIEW, D_TOKEN, MAX_TOKENS, NUM_SUBSETS
    from prnt.model import BalatroEntityNet, ModelConfig

    model = BalatroEntityNet(
        ModelConfig(
            d_model=32,
            n_layers=1,
            n_heads=4,
            d_ff=64,
            d_subset=16,
            num_value_bins=8,
            phase_head_lora_rank=4,
            phase_head_lora_alpha=4.0,
        )
    )
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith("phase_head_lora_"))
    g = torch.zeros(1, D_GLOBAL)
    g[0, 3] = 1.0  # Shop
    valid = torch.zeros(1, MAX_TOKENS, dtype=torch.bool)
    valid[:, :10] = True
    kind = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    center = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    slot = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    feats = torch.randn(1, MAX_TOKENS, D_TOKEN)
    previews = torch.zeros(1, NUM_SUBSETS, D_PREVIEW)
    mask = torch.ones(1, ACTION_DIM, dtype=torch.bool)
    logits = model(g, valid, kind, center, slot, feats, previews, mask, None)[0]
    logits[:, 1283:1289].sum().backward()  # BuyCard
    buy_grad = model.phase_head_lora_B["r2_buy_shop"].grad
    assert buy_grad is not None
    assert torch.isfinite(buy_grad).all()
    assert torch.count_nonzero(buy_grad) > 0
    for key in ("r0_meta", "r1_play", "r3_pack", "r4_target_card"):
        grad = model.phase_head_lora_B[key].grad
        assert grad is None or torch.count_nonzero(grad) == 0


def test_phase_critic_residual_is_zero_initialized_and_parameter_bounded() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig

    model = BalatroEntityNet(
        ModelConfig(
            d_model=32,
            n_layers=1,
            n_heads=4,
            d_ff=64,
            d_subset=16,
            num_value_bins=8,
            phase_critic_residual_dim=16,
        )
    )
    for head in (*model.phase_critic_residual_tac, *model.phase_critic_residual_mac):
        assert torch.count_nonzero(head.weight) == 0
        assert torch.count_nonzero(head.bias) == 0
    one_hot = torch.eye(7)
    assert model._phase_action_route(one_hot).tolist() == [0, 1, -1, 2, 3, -1, 4]
    phase_residual_params = [
        parameter
        for name, parameter in model.named_parameters()
        if name.startswith("phase_critic_residual_")
    ]
    assert sum(parameter.numel() for parameter in phase_residual_params) == 1_888


def test_phase_critic_residual_preserves_base_outputs_for_all_seven_phases() -> None:
    from prnt.env import ACTION_DIM, D_GLOBAL, D_PREVIEW, D_TOKEN, MAX_TOKENS, NUM_SUBSETS
    from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat

    common = dict(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        d_subset=16,
        num_value_bins=8,
    )
    torch.manual_seed(71)
    base = BalatroEntityNet(ModelConfig(**common)).eval()
    torch.manual_seed(72)
    adapted = BalatroEntityNet(
        ModelConfig(**common, phase_critic_residual_dim=16)
    ).eval()
    load_state_dict_compat(adapted, base.state_dict())

    g = torch.zeros(7, D_GLOBAL)
    g[:, :7] = torch.eye(7)
    valid = torch.zeros(7, MAX_TOKENS, dtype=torch.bool)
    valid[:, :10] = True
    kind = torch.zeros(7, MAX_TOKENS, dtype=torch.long)
    center = torch.zeros(7, MAX_TOKENS, dtype=torch.long)
    slot = torch.zeros(7, MAX_TOKENS, dtype=torch.long)
    feats = torch.randn(7, MAX_TOKENS, D_TOKEN)
    previews = torch.zeros(7, NUM_SUBSETS, D_PREVIEW)
    mask = torch.ones(7, ACTION_DIM, dtype=torch.bool)
    with torch.inference_mode():
        expected = base(g, valid, kind, center, slot, feats, previews, mask, None)
        actual = adapted(g, valid, kind, center, slot, feats, previews, mask, None)
    for output_idx in range(len(expected)):
        torch.testing.assert_close(
            actual[output_idx], expected[output_idx], rtol=0, atol=0
        )

    with torch.no_grad():
        for head in (*adapted.phase_critic_residual_tac, *adapted.phase_critic_residual_mac):
            head.weight.fill_(0.01)
            head.bias.fill_(0.02)
        shifted = adapted(
            g, valid, kind, center, slot, feats, previews, mask, None
        )
        base_output = base(g, valid, kind, center, slot, feats, previews, mask, None)
    torch.testing.assert_close(shifted[0], base_output[0], rtol=0, atol=0)
    torch.testing.assert_close(shifted[6], base_output[6], rtol=0, atol=0)
    assert torch.count_nonzero(shifted[3] - base_output[3]) > 0
    assert torch.count_nonzero(shifted[4] - base_output[4]) > 0


def test_phase_critic_residual_heads_receive_gradients_only_for_routed_phase() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig

    model = BalatroEntityNet(
        ModelConfig(
            d_model=32,
            n_layers=1,
            n_heads=4,
            d_ff=64,
            d_subset=16,
            num_value_bins=8,
            phase_critic_residual_dim=16,
        )
    )
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith("phase_critic_residual_"))
    critic_hidden = torch.randn(1, 32, requires_grad=True)
    v_tac = torch.zeros(1, 8)
    v_mac = torch.zeros(1, 8)
    phase = torch.tensor([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]])  # Shop
    tac_out, mac_out = model._apply_phase_critic_residual(
        v_tac, v_mac, critic_hidden, phase
    )
    (tac_out.sum() + mac_out.sum()).backward()
    assert model.phase_critic_residual_tac[2].weight.grad is not None
    assert model.phase_critic_residual_mac[2].weight.grad is not None
    assert torch.count_nonzero(model.phase_critic_residual_tac[2].weight.grad) > 0
    assert torch.count_nonzero(model.phase_critic_residual_mac[2].weight.grad) > 0
    for route_id in (0, 1, 3, 4):
        tac_grad = model.phase_critic_residual_tac[route_id].weight.grad
        mac_grad = model.phase_critic_residual_mac[route_id].weight.grad
        assert tac_grad is None or torch.count_nonzero(tac_grad) == 0
        assert mac_grad is None or torch.count_nonzero(mac_grad) == 0


def test_candidate_isab_outputs_are_zero_initialized_and_mask_safe() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig

    model = BalatroEntityNet(
        ModelConfig(
            d_model=32, n_layers=1, n_heads=4, d_ff=64, d_subset=16,
            num_value_bins=8, candidate_isab_dim=16, candidate_isab_inducing=4,
        )
    ).eval()
    for head in (model.candidate_isab_play_out, model.candidate_isab_disc_out):
        assert torch.count_nonzero(head[-1].weight) == 0
        assert torch.count_nonzero(head[-1].bias) == 0
    candidates = torch.randn(2, 20, 16)
    valid = torch.zeros(2, 20, dtype=torch.bool)
    valid[:, :3] = True
    with torch.inference_mode():
        inducing = model.candidate_isab_inducing_points.unsqueeze(0).expand(2, -1, -1)
        updated = model._candidate_isab_update(inducing, candidates, valid)
        empty_updated = model._candidate_isab_update(
            inducing, candidates, torch.zeros_like(valid)
        )
        residual = model._candidate_isab_residual(
            candidates, valid, model.candidate_isab_play_out
        )
        empty = model._candidate_isab_residual(
            candidates, torch.zeros_like(valid), model.candidate_isab_play_out
        )
    assert torch.isfinite(residual).all()
    assert torch.isfinite(updated).all()
    assert torch.isfinite(empty_updated).all()
    assert torch.count_nonzero(residual) == 0
    assert torch.count_nonzero(empty) == 0


def test_candidate_isab_preserves_base_outputs() -> None:
    from prnt.env import ACTION_DIM, D_GLOBAL, D_PREVIEW, D_TOKEN, MAX_TOKENS, NUM_SUBSETS
    from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat

    common = dict(d_model=32, n_layers=1, n_heads=4, d_ff=64, d_subset=16, num_value_bins=8)
    base = BalatroEntityNet(ModelConfig(**common)).eval()
    adapted = BalatroEntityNet(
        ModelConfig(**common, candidate_isab_dim=16, candidate_isab_inducing=4)
    ).eval()
    load_state_dict_compat(adapted, base.state_dict())
    g = torch.zeros(1, D_GLOBAL)
    valid = torch.zeros(1, MAX_TOKENS, dtype=torch.bool)
    valid[:, :10] = True
    kind = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    center = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    slot = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    feats = torch.randn(1, MAX_TOKENS, D_TOKEN)
    previews = torch.zeros(1, NUM_SUBSETS, D_PREVIEW)
    mask = torch.ones(1, ACTION_DIM, dtype=torch.bool)
    with torch.inference_mode():
        expected = base(g, valid, kind, center, slot, feats, previews, mask, None)
        actual = adapted(g, valid, kind, center, slot, feats, previews, mask, None)
    torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
    torch.testing.assert_close(actual[6], expected[6], rtol=0, atol=0)


def test_play_preview_film_is_zero_initialized() -> None:
    from prnt.env import D_PREVIEW
    from prnt.model import BalatroEntityNet, ModelConfig

    model = BalatroEntityNet(
        ModelConfig(
            d_model=32,
            n_layers=1,
            n_heads=4,
            d_ff=64,
            d_subset=16,
            num_value_bins=8,
            play_preview_film_dim=16,
        )
    )
    assert torch.count_nonzero(model.play_preview_film_mod.weight) == 0
    assert torch.count_nonzero(model.play_preview_film_mod.bias) == 0
    expected = D_PREVIEW * 16 + 16 + 16 * (2 * 16) + (2 * 16)
    actual = sum(
        parameter.numel()
        for name, parameter in model.named_parameters()
        if name.startswith("play_preview_film_")
    )
    assert actual == expected


def test_play_preview_film_preserves_base_outputs() -> None:
    from prnt.env import ACTION_DIM, D_GLOBAL, D_PREVIEW, D_TOKEN, MAX_TOKENS, NUM_SUBSETS
    from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat

    common = dict(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        d_subset=16,
        num_value_bins=8,
    )
    torch.manual_seed(67)
    base = BalatroEntityNet(ModelConfig(**common)).eval()
    adapted = BalatroEntityNet(
        ModelConfig(play_preview_film_dim=16, **common)
    ).eval()
    load_state_dict_compat(adapted, base.state_dict())

    g = torch.zeros(1, D_GLOBAL)
    valid = torch.zeros(1, MAX_TOKENS, dtype=torch.bool)
    valid[:, :10] = True
    kind = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    center = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    slot = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    feats = torch.randn(1, MAX_TOKENS, D_TOKEN)
    previews = torch.randn(1, NUM_SUBSETS, D_PREVIEW)
    mask = torch.ones(1, ACTION_DIM, dtype=torch.bool)
    with torch.inference_mode():
        expected = base(g, valid, kind, center, slot, feats, previews, mask, None)
        actual = adapted(g, valid, kind, center, slot, feats, previews, mask, None)
    torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
    torch.testing.assert_close(actual[6], expected[6], rtol=0, atol=0)


def test_public_win_family_slope_is_zero_initialized() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig

    model = BalatroEntityNet(
        ModelConfig(
            d_model=32,
            n_layers=1,
            n_heads=4,
            d_ff=64,
            d_subset=16,
            num_value_bins=8,
            public_win_family_slope=True,
        )
    )
    assert model.public_win_slope.shape == (15,)
    assert model.public_win_slope.numel() == 15
    assert torch.count_nonzero(model.public_win_slope) == 0


def test_public_win_family_slope_preserves_base_outputs() -> None:
    from prnt.env import ACTION_DIM, D_GLOBAL, D_PREVIEW, D_TOKEN, MAX_TOKENS, NUM_SUBSETS
    from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat

    common = dict(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        d_subset=16,
        num_value_bins=8,
    )
    torch.manual_seed(71)
    base = BalatroEntityNet(ModelConfig(**common)).eval()
    adapted = BalatroEntityNet(
        ModelConfig(**common, public_win_family_slope=True)
    ).eval()
    load_state_dict_compat(adapted, base.state_dict())
    g = torch.zeros(1, D_GLOBAL)
    valid = torch.zeros(1, MAX_TOKENS, dtype=torch.bool)
    valid[:, :10] = True
    kind = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    center = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    slot = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    feats = torch.randn(1, MAX_TOKENS, D_TOKEN)
    previews = torch.zeros(1, NUM_SUBSETS, D_PREVIEW)
    mask = torch.ones(1, ACTION_DIM, dtype=torch.bool)
    with torch.inference_mode():
        expected = base(g, valid, kind, center, slot, feats, previews, mask, None)
        actual = adapted(g, valid, kind, center, slot, feats, previews, mask, None)
    torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
    torch.testing.assert_close(actual[6], expected[6], rtol=0, atol=0)


def test_public_win_family_slope_gradient_and_private_independence() -> None:
    from prnt.env import ACTION_DIM, D_GLOBAL, D_PREVIEW, D_PRIV, D_TOKEN, MAX_TOKENS, NUM_SUBSETS
    from prnt.model import BalatroEntityNet, ModelConfig

    model = BalatroEntityNet(
        ModelConfig(
            d_model=32,
            n_layers=1,
            n_heads=4,
            d_ff=64,
            d_subset=16,
            num_value_bins=8,
            public_win_family_slope=True,
        )
    )
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name == "public_win_slope")
    g = torch.zeros(1, D_GLOBAL)
    valid = torch.zeros(1, MAX_TOKENS, dtype=torch.bool)
    valid[:, :10] = True
    kind = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    center = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    slot = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    feats = torch.randn(1, MAX_TOKENS, D_TOKEN)
    previews = torch.zeros(1, NUM_SUBSETS, D_PREVIEW)
    mask = torch.ones(1, ACTION_DIM, dtype=torch.bool)
    logits = model(g, valid, kind, center, slot, feats, previews, mask, None)[0]
    logits.sum().backward()
    assert model.public_win_slope.grad is not None
    assert torch.isfinite(model.public_win_slope.grad).all()
    assert torch.count_nonzero(model.public_win_slope.grad) > 0

    with torch.no_grad():
        model.public_win_slope.fill_(0.25)
        public_only = model(g, valid, kind, center, slot, feats, previews, mask, None)[0]
        with_private = model(
            g,
            valid,
            kind,
            center,
            slot,
            feats,
            previews,
            mask,
            torch.randn(1, D_PRIV) * 10.0,
        )[0]
    torch.testing.assert_close(public_only, with_private, rtol=0, atol=0)


def test_subset_cardinality_calibration_is_zero_initialized() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig

    common = dict(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        d_subset=16,
        num_value_bins=8,
    )
    plain = BalatroEntityNet(ModelConfig(**common))
    assert not hasattr(plain, "play_cardinality_bias")

    model = BalatroEntityNet(
        ModelConfig(subset_cardinality_calibration=True, **common)
    )
    assert torch.equal(model.play_cardinality_bias, torch.zeros(5))
    assert torch.equal(model.disc_cardinality_bias, torch.zeros(5))
    assert model.play_cardinality_bias.numel() + model.disc_cardinality_bias.numel() == 10
    counts = torch.bincount(model.subset_cardinality_index, minlength=5).tolist()
    assert counts == [10, 45, 120, 210, 252]
    trainable = [
        name for name, parameter in model.named_parameters() if parameter.requires_grad
    ]
    assert "play_cardinality_bias" in trainable
    assert "disc_cardinality_bias" in trainable


def test_subset_cardinality_calibration_preserves_and_maps_outputs() -> None:
    from prnt.env import ACTION_DIM, D_GLOBAL, D_PREVIEW, D_TOKEN, MAX_TOKENS, NUM_SUBSETS
    from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat

    common = dict(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        d_subset=16,
        num_value_bins=8,
    )
    torch.manual_seed(83)
    base = BalatroEntityNet(ModelConfig(**common)).eval()
    adapted = BalatroEntityNet(
        ModelConfig(subset_cardinality_calibration=True, **common)
    ).eval()
    load_state_dict_compat(adapted, base.state_dict())

    g = torch.zeros(1, D_GLOBAL)
    valid = torch.zeros(1, MAX_TOKENS, dtype=torch.bool)
    valid[:, :10] = True
    kind = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    center = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    slot = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    feats = torch.randn(1, MAX_TOKENS, D_TOKEN)
    previews = torch.randn(1, NUM_SUBSETS, D_PREVIEW)
    mask = torch.ones(1, ACTION_DIM, dtype=torch.bool)
    with torch.inference_mode():
        expected = base(g, valid, kind, center, slot, feats, previews, mask, None)
        initial = adapted(g, valid, kind, center, slot, feats, previews, mask, None)
    torch.testing.assert_close(initial[0], expected[0], rtol=0, atol=0)
    torch.testing.assert_close(initial[6], expected[6], rtol=0, atol=0)

    with torch.no_grad():
        adapted.play_cardinality_bias.copy_(torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5]))
        adapted.disc_cardinality_bias.copy_(torch.tensor([-0.1, -0.2, -0.3, -0.4, -0.5]))
    with torch.inference_mode():
        shifted = adapted(g, valid, kind, center, slot, feats, previews, mask, None)
    expected_delta = torch.cat(
        [
            adapted.play_cardinality_bias[adapted.subset_cardinality_index],
            adapted.disc_cardinality_bias[adapted.subset_cardinality_index],
            torch.zeros(ACTION_DIM - 2 * NUM_SUBSETS),
        ]
    )
    torch.testing.assert_close(
        shifted[0][0] - expected[0][0], expected_delta, rtol=0, atol=1e-7
    )
    torch.testing.assert_close(shifted[6], expected[6], rtol=0, atol=0)

def test_entity_kind_pair_bias_starts_identical() -> None:
    from prnt.model import EntityTransformerBlock

    torch.manual_seed(53)
    base = EntityTransformerBlock(32, 4, 64)
    adapted = EntityTransformerBlock(32, 4, 64, entity_pair_bias=True)
    missing, unexpected = adapted.load_state_dict(base.state_dict(), strict=False)
    assert unexpected == []
    assert set(missing) == {"kind_pair_bias"}
    assert tuple(adapted.kind_pair_bias.shape) == (4, 9, 9)
    assert torch.count_nonzero(adapted.kind_pair_bias) == 0
    x = torch.randn(2, 6, 32)
    bias = torch.zeros(2, 4, 6, 6)
    bias[:, :, :, 5] = float("-inf")
    kinds = torch.tensor(
        [[8, 1, 2, 3, 4, 0], [8, 1, 1, 5, 6, 7]], dtype=torch.long
    )
    torch.testing.assert_close(
        base(x, bias), adapted(x, bias, token_kinds=kinds), rtol=0, atol=5e-7
    )


def test_entity_kind_pair_bias_preserves_full_model_outputs() -> None:
    from prnt.env import ACTION_DIM, D_GLOBAL, D_PREVIEW, D_TOKEN, MAX_TOKENS, NUM_SUBSETS
    from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat

    common = dict(d_model=32, n_layers=1, n_heads=4, d_ff=64, d_subset=16, num_value_bins=8)
    base = BalatroEntityNet(ModelConfig(**common)).eval()
    adapted = BalatroEntityNet(ModelConfig(**common, entity_pair_bias=True)).eval()
    load_state_dict_compat(adapted, base.state_dict())
    g = torch.zeros(1, D_GLOBAL)
    valid = torch.zeros(1, MAX_TOKENS, dtype=torch.bool)
    valid[:, :10] = True
    kind = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    kind[:, :10] = torch.arange(10) % 8
    center = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    slot = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    feats = torch.randn(1, MAX_TOKENS, D_TOKEN)
    previews = torch.zeros(1, NUM_SUBSETS, D_PREVIEW)
    mask = torch.ones(1, ACTION_DIM, dtype=torch.bool)
    with torch.inference_mode():
        expected = base(g, valid, kind, center, slot, feats, previews, mask, None)
        actual = adapted(g, valid, kind, center, slot, feats, previews, mask, None)
    torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
    torch.testing.assert_close(actual[6], expected[6], rtol=0, atol=0)


def test_availability_family_router_is_zero_initialized_and_count_driven() -> None:
    from prnt.env import ACTION_DIM, D_GLOBAL, D_PREVIEW, D_TOKEN, MAX_TOKENS, NUM_SUBSETS
    from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat

    common = dict(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        d_subset=16,
        num_value_bins=8,
    )
    base = BalatroEntityNet(ModelConfig(**common)).eval()
    adapted = BalatroEntityNet(
        ModelConfig(**common, availability_family_router=True)
    ).eval()
    load_state_dict_compat(adapted, base.state_dict())
    assert sum(
        p.numel()
        for name, p in adapted.named_parameters()
        if name.startswith("availability_family_gate")
    ) == 1487
    assert torch.count_nonzero(adapted.availability_family_gate[-1].weight) == 0
    assert torch.count_nonzero(adapted.availability_family_gate[-1].bias) == 0

    g = torch.zeros(1, D_GLOBAL)
    valid = torch.zeros(1, MAX_TOKENS, dtype=torch.bool)
    valid[:, :10] = True
    kind = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    center = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    slot = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    feats = torch.randn(1, MAX_TOKENS, D_TOKEN)
    previews = torch.zeros(1, NUM_SUBSETS, D_PREVIEW)
    mask = torch.zeros(1, ACTION_DIM, dtype=torch.bool)
    mask[0, :3] = True
    mask[0, 1274:1276] = True
    with torch.inference_mode():
        expected = base(g, valid, kind, center, slot, feats, previews, mask, None)
        initial = adapted(g, valid, kind, center, slot, feats, previews, mask, None)
    torch.testing.assert_close(initial[0], expected[0], rtol=0, atol=0)
    torch.testing.assert_close(initial[6], expected[6], rtol=0, atol=0)

    feature = adapted._availability_family_features(mask)[0]
    counts = torch.zeros(15)
    counts[0] = 3
    counts[2] = 2
    torch.testing.assert_close(feature[:15], torch.log1p(counts))
    torch.testing.assert_close(feature[15:], counts / 637.0)

    with torch.no_grad():
        adapted.availability_family_gate[-1].bias.copy_(torch.arange(15) * 0.01)
    with torch.inference_mode():
        shifted = adapted(g, valid, kind, center, slot, feats, previews, mask, None)
    sizes = torch.tensor([637, 637, 9, 6, 6, 4, 4, 6, 12, 6, 6, 11, 15, 16, 2])
    delta = torch.repeat_interleave(
        adapted.availability_family_gate[-1].bias, sizes
    )
    delta = delta.masked_fill(~mask[0], 0.0)
    torch.testing.assert_close(
        shifted[0][0] - expected[0][0], delta, rtol=0, atol=1e-7
    )
    torch.testing.assert_close(shifted[6], expected[6], rtol=0, atol=0)


def test_family_evidence_router_preserves_parent_and_is_adamw_only() -> None:
    from prnt.env import ACTION_DIM, D_GLOBAL, D_PREVIEW, D_TOKEN, MAX_TOKENS, NUM_SUBSETS
    from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat

    common = dict(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        d_subset=16,
        num_value_bins=8,
    )
    base = BalatroEntityNet(ModelConfig(**common)).eval()
    adapted = BalatroEntityNet(
        ModelConfig(**common, family_evidence_router=True)
    ).eval()
    assert not any(
        key.startswith("family_evidence_router_gate")
        for key in base.state_dict()
    )
    load_state_dict_compat(adapted, base.state_dict())
    assert sum(
        p.numel()
        for name, p in adapted.named_parameters()
        if name.startswith("family_evidence_router_gate")
    ) == 3407
    assert torch.count_nonzero(adapted.family_evidence_router_gate[-1].weight) == 0
    assert torch.count_nonzero(adapted.family_evidence_router_gate[-1].bias) == 0

    g = torch.zeros(1, D_GLOBAL)
    valid = torch.zeros(1, MAX_TOKENS, dtype=torch.bool)
    valid[:, :10] = True
    kind = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    center = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    slot = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    feats = torch.randn(1, MAX_TOKENS, D_TOKEN)
    previews = torch.zeros(1, NUM_SUBSETS, D_PREVIEW)
    mask = torch.zeros(1, ACTION_DIM, dtype=torch.bool)
    mask[0, :3] = True
    mask[0, 1274:1276] = True
    mask[0, 1375:1377] = True
    with torch.inference_mode():
        expected = base(g, valid, kind, center, slot, feats, previews, mask, None)
        initial = adapted(g, valid, kind, center, slot, feats, previews, mask, None)
    torch.testing.assert_close(initial[0], expected[0], rtol=0, atol=0)
    torch.testing.assert_close(initial[6], expected[6], rtol=0, atol=0)

    with torch.no_grad():
        adapted.family_evidence_router_gate[-1].bias.copy_(
            torch.arange(15) * 0.01
        )
    with torch.inference_mode():
        shifted = adapted(g, valid, kind, center, slot, feats, previews, mask, None)
    sizes = torch.tensor([637, 637, 9, 6, 6, 4, 4, 6, 12, 6, 6, 11, 15, 16, 2])
    delta = torch.repeat_interleave(
        adapted.family_evidence_router_gate[-1].bias, sizes
    ).masked_fill(~mask[0], 0.0)
    torch.testing.assert_close(
        shifted[0][0] - expected[0][0], delta, rtol=0, atol=1e-7
    )
    torch.testing.assert_close(shifted[6], expected[6], rtol=0, atol=0)

    muon, adamw = build_muon_adamw_optimizers(adapted)
    router_ids = {
        id(p)
        for name, p in adapted.named_parameters()
        if name.startswith("family_evidence_router_gate")
    }
    muon_ids = {id(p) for group in muon.param_groups for p in group["params"]}
    adamw_ids = {id(p) for group in adamw.param_groups for p in group["params"]}
    assert router_ids <= adamw_ids
    assert router_ids.isdisjoint(muon_ids)


def test_family_evidence_features_are_masked_finite_and_exact() -> None:
    from prnt.env import ACTION_DIM
    from prnt.model import BalatroEntityNet

    raw_logits = torch.zeros(2, ACTION_DIM, requires_grad=True)
    with torch.no_grad():
        raw_logits[0, 0:3] = torch.tensor([1.0, 2.0, 3.0])
        raw_logits[0, 637] = -4.0
        raw_logits[0, 1274:1276] = 5.0
        raw_logits[0, 1375:1377] = torch.tensor([-2.0, 4.0])
    mask = torch.zeros(2, ACTION_DIM, dtype=torch.bool)
    mask[0, 0:3] = True
    mask[0, 637] = True
    mask[0, 1274:1276] = True
    mask[0, 1375:1377] = True

    features = BalatroEntityNet._family_evidence_features(raw_logits, mask)
    assert features.shape == (2, 90)
    assert torch.isfinite(features).all()
    blocks = features.reshape(2, 15, 6)

    first = torch.tensor([1.0, 2.0, 3.0])
    expected_first = torch.stack(
        [
            first.max(),
            first.mean(),
            torch.sqrt(((first - first.mean()) ** 2).mean()),
            torch.logsumexp(first, dim=0),
            torch.log1p(first.new_tensor(3.0)),
            first.new_tensor(3.0 / 637.0),
        ]
    )
    torch.testing.assert_close(blocks[0, 0], expected_first, rtol=1e-6, atol=1e-7)

    single = raw_logits.new_tensor(-4.0)
    torch.testing.assert_close(
        blocks[0, 1],
        torch.stack(
            [
                single,
                single,
                single.new_zeros(()),
                single,
                torch.log1p(single.new_tensor(1.0)),
                single.new_tensor(1.0 / 637.0),
            ]
        ),
        rtol=1e-6,
        atol=1e-7,
    )

    tied = raw_logits.new_tensor(5.0)
    torch.testing.assert_close(
        blocks[0, 2],
        torch.stack(
            [
                tied,
                tied,
                tied.new_zeros(()),
                tied + tied.new_tensor(2.0).log(),
                torch.log1p(tied.new_tensor(2.0)),
                tied.new_tensor(2.0 / 637.0),
            ]
        ),
        rtol=1e-6,
        atol=1e-7,
    )

    last = torch.tensor([-2.0, 4.0])
    expected_last = torch.stack(
        [
            last.max(),
            last.mean(),
            torch.sqrt(((last - last.mean()) ** 2).mean()),
            torch.logsumexp(last, dim=0),
            torch.log1p(last.new_tensor(2.0)),
            last.new_tensor(2.0 / 637.0),
        ]
    )
    torch.testing.assert_close(blocks[0, 14], expected_last, rtol=1e-6, atol=1e-7)
    assert torch.count_nonzero(blocks[0, 3:14]) == 0
    assert torch.count_nonzero(blocks[1]) == 0

    features.sum().backward()
    assert torch.isfinite(raw_logits.grad).all()


def test_family_evidence_offsets_zero_illegal_families() -> None:
    from prnt.env import ACTION_DIM
    from prnt.model import BalatroEntityNet, ModelConfig

    model = BalatroEntityNet(
        ModelConfig(
            d_model=32,
            n_layers=1,
            n_heads=4,
            d_ff=64,
            d_subset=16,
            num_value_bins=8,
            family_evidence_router=True,
        )
    ).eval()
    with torch.no_grad():
        model.family_evidence_router_gate[-1].bias.copy_(torch.arange(15) * 0.01)
    raw_logits = torch.zeros(2, ACTION_DIM)
    raw_logits[0, 0:3] = torch.tensor([1.0, 2.0, 3.0])
    raw_logits[0, 1375:1377] = torch.tensor([-2.0, 4.0])
    mask = torch.zeros(2, ACTION_DIM, dtype=torch.bool)
    mask[0, 0:3] = True
    mask[0, 1375:1377] = True
    with torch.inference_mode():
        offsets = model._family_evidence_offsets(raw_logits, mask)
    assert torch.isfinite(offsets).all()
    torch.testing.assert_close(
        offsets[0], torch.tensor([0.0] + [0.0] * 13 + [0.14])
    )
    assert torch.count_nonzero(offsets[1]) == 0


def test_pointer_subset_factorization_is_zero_initialized_and_preserves_policy() -> None:
    from prnt.env import ACTION_DIM, D_GLOBAL, D_PREVIEW, D_TOKEN, MAX_TOKENS, NUM_SUBSETS
    from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat

    common = dict(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        d_subset=16,
        num_value_bins=8,
    )
    base = BalatroEntityNet(ModelConfig(**common)).eval()
    adapted = BalatroEntityNet(
        ModelConfig(**common, pointer_subset_dim=16)
    ).eval()
    load_state_dict_compat(adapted, base.state_dict())
    assert sum(
        p.numel()
        for name, p in adapted.named_parameters()
        if name.startswith("pointer_subset_")
    ) == 2755
    assert torch.count_nonzero(adapted.pointer_subset_play_scorer[-1].weight) == 0
    assert torch.count_nonzero(adapted.pointer_subset_disc_scorer[-1].bias) == 0

    g = torch.zeros(1, D_GLOBAL)
    valid = torch.zeros(1, MAX_TOKENS, dtype=torch.bool)
    valid[:, :10] = True
    kind = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    kind[:, :10] = torch.arange(10) % 8
    center = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    slot = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    feats = torch.randn(1, MAX_TOKENS, D_TOKEN)
    previews = torch.randn(1, NUM_SUBSETS, D_PREVIEW)
    mask = torch.ones(1, ACTION_DIM, dtype=torch.bool)
    with torch.inference_mode():
        expected = base(g, valid, kind, center, slot, feats, previews, mask, None)
        actual = adapted(g, valid, kind, center, slot, feats, previews, mask, None)
    torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
    torch.testing.assert_close(actual[6], expected[6], rtol=0, atol=0)


def test_pointer_subset_encoder_receives_policy_gradient_after_readout_opens() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig

    model = BalatroEntityNet(
        ModelConfig(
            d_model=32,
            n_layers=1,
            n_heads=4,
            d_ff=64,
            d_subset=16,
            num_value_bins=8,
            pointer_subset_dim=16,
        )
    )
    with torch.no_grad():
        model.pointer_subset_play_scorer[-1].weight.fill_(0.01)
    dummy = torch.randn(2, 637, 34, requires_grad=True)
    loss = model.pointer_subset_play_scorer(dummy).sum()
    loss.backward()
    assert dummy.grad is not None and torch.isfinite(dummy.grad).all()
    assert torch.count_nonzero(dummy.grad) > 0


def test_family_entity_cross_attention_is_zero_initialized_and_preserves_policy() -> None:
    from prnt.env import ACTION_DIM, D_GLOBAL, D_PREVIEW, D_TOKEN, MAX_TOKENS, NUM_SUBSETS
    from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat

    common = dict(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        d_subset=16,
        num_value_bins=8,
    )
    base = BalatroEntityNet(ModelConfig(**common)).eval()
    adapted = BalatroEntityNet(
        ModelConfig(**common, family_entity_attn=True)
    ).eval()
    load_state_dict_compat(adapted, base.state_dict())
    assert adapted.family_entity_attn_queries.shape == (15, 32)
    assert sum(
        p.numel()
        for name, p in adapted.named_parameters()
        if name.startswith("family_entity_attn_")
    ) == 15 * 32 + 32 + 1
    assert torch.count_nonzero(adapted.family_entity_attn_out.weight) == 0
    assert torch.count_nonzero(adapted.family_entity_attn_out.bias) == 0

    g = torch.zeros(1, D_GLOBAL)
    valid = torch.zeros(1, MAX_TOKENS, dtype=torch.bool)
    valid[:, :10] = True
    kind = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    kind[:, :10] = torch.arange(10) % 8
    center = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    slot = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    feats = torch.randn(1, MAX_TOKENS, D_TOKEN)
    previews = torch.randn(1, NUM_SUBSETS, D_PREVIEW)
    mask = torch.ones(1, ACTION_DIM, dtype=torch.bool)
    with torch.inference_mode():
        expected = base(g, valid, kind, center, slot, feats, previews, mask, None)
        actual = adapted(g, valid, kind, center, slot, feats, previews, mask, None)
    torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
    torch.testing.assert_close(actual[6], expected[6], rtol=0, atol=0)


def test_family_entity_cross_attention_receives_gradient_and_handles_no_entities() -> None:
    from prnt.env import ACTION_DIM, D_GLOBAL, D_PREVIEW, D_TOKEN, MAX_TOKENS, NUM_SUBSETS
    from prnt.model import BalatroEntityNet, ModelConfig

    model = BalatroEntityNet(
        ModelConfig(
            d_model=32,
            n_layers=1,
            n_heads=4,
            d_ff=64,
            d_subset=16,
            num_value_bins=8,
            family_entity_attn=True,
        )
    )
    with torch.no_grad():
        model.family_entity_attn_out.weight.fill_(0.01)
    g = torch.zeros(1, D_GLOBAL)
    valid = torch.zeros(1, MAX_TOKENS, dtype=torch.bool)
    valid[:, :4] = True
    kind = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    center = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    slot = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    feats = torch.randn(1, MAX_TOKENS, D_TOKEN)
    previews = torch.zeros(1, NUM_SUBSETS, D_PREVIEW)
    mask = torch.ones(1, ACTION_DIM, dtype=torch.bool)
    out = model(g, valid, kind, center, slot, feats, previews, mask, None)
    out[0].sum().backward()
    assert model.family_entity_attn_out.weight.grad is not None
    assert torch.isfinite(model.family_entity_attn_out.weight.grad).all()
    assert model.family_entity_attn_queries.grad is not None
    assert torch.isfinite(model.family_entity_attn_queries.grad).all()
    assert torch.count_nonzero(model.family_entity_attn_queries.grad) > 0

    model.eval()
    with torch.inference_mode():
        no_valid = torch.zeros(1, MAX_TOKENS, dtype=torch.bool)
        baseline = model(g, no_valid, kind, center, slot, feats, previews, mask, None)[0]
    # The no-entity context must not acquire a standalone family offset from bias.
    with torch.no_grad():
        model.family_entity_attn_out.bias.fill_(0.25)
        no_valid_after_bias = model(g, no_valid, kind, center, slot, feats, previews, mask, None)[0]
    torch.testing.assert_close(no_valid_after_bias, baseline, rtol=0, atol=0)

def test_bilinear_subset_pool_masks_invalid_slots_and_matches_formula() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig

    model = BalatroEntityNet(
        ModelConfig(
            d_model=32,
            n_layers=1,
            n_heads=4,
            d_ff=64,
            d_subset=16,
            num_value_bins=8,
            subset_pair_interaction_dim=2,
        )
    )
    with torch.no_grad():
        model.subset_pair_interaction_a_proj.weight.zero_()
        model.subset_pair_interaction_a_proj.bias.zero_()
        model.subset_pair_interaction_b_proj.weight.zero_()
        model.subset_pair_interaction_b_proj.bias.zero_()
        model.subset_pair_interaction_a_proj.weight[0, 0] = 1.0
        model.subset_pair_interaction_a_proj.weight[1, 1] = 1.0
        model.subset_pair_interaction_b_proj.weight[0, 1] = 1.0
        model.subset_pair_interaction_b_proj.weight[1, 2] = 1.0

    hand_win = torch.zeros(1, 10, 32)
    hand_win[0, 0, :3] = torch.tensor([2.0, 3.0, 4.0])
    hand_win[0, 1, :3] = torch.tensor([5.0, 7.0, 6.0])
    hand_win[0, 2, :3] = torch.tensor([11.0, 13.0, 17.0])
    valid = torch.zeros(1, 10, dtype=torch.bool)
    valid[0, :2] = True
    sub_mem = torch.zeros(3, 10)
    sub_mem[0, :2] = 1.0
    sub_mem[1, :3] = 1.0

    got = model._subset_pair_interaction(
        hand_win,
        model.subset_pair_interaction_a_proj,
        model.subset_pair_interaction_b_proj,
        sub_mem,
        valid,
    )
    expected = torch.tensor([[170.0 / 4.0, 170.0 / 9.0, 0.0]])
    torch.testing.assert_close(got, expected, rtol=0, atol=1e-6)

    perturbed = hand_win.clone()
    perturbed[0, 2:, :3] = torch.tensor([-97.0, 131.0, 53.0])
    got_perturbed = model._subset_pair_interaction(
        perturbed,
        model.subset_pair_interaction_a_proj,
        model.subset_pair_interaction_b_proj,
        sub_mem,
        valid,
    )
    torch.testing.assert_close(got_perturbed, got, rtol=0, atol=0)


def test_bilinear_subset_pool_is_zero_initialized_and_preserves_outputs() -> None:
    from prnt.env import ACTION_DIM, D_GLOBAL, D_PREVIEW, D_TOKEN, MAX_TOKENS, NUM_SUBSETS
    from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat

    common = dict(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        d_subset=16,
        num_value_bins=8,
    )
    base = BalatroEntityNet(ModelConfig(**common)).eval()
    adapted = BalatroEntityNet(
        ModelConfig(**common, subset_pair_interaction_dim=8)
    ).eval()
    load_state_dict_compat(adapted, base.state_dict())

    added = [
        (name, parameter)
        for name, parameter in adapted.named_parameters()
        if name.startswith("subset_pair_interaction_")
    ]
    assert len(added) == 6
    assert sum(parameter.numel() for _, parameter in added) == 530
    assert torch.count_nonzero(adapted.subset_pair_interaction_play_gate) == 0
    assert torch.count_nonzero(adapted.subset_pair_interaction_disc_gate) == 0

    g = torch.zeros(1, D_GLOBAL)
    valid = torch.zeros(1, MAX_TOKENS, dtype=torch.bool)
    valid[:, :10] = True
    kind = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    kind[:, :10] = torch.arange(10) % 8
    center = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    slot = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    feats = torch.randn(1, MAX_TOKENS, D_TOKEN)
    previews = torch.randn(1, NUM_SUBSETS, D_PREVIEW)
    mask = torch.ones(1, ACTION_DIM, dtype=torch.bool)
    with torch.inference_mode():
        expected = base(g, valid, kind, center, slot, feats, previews, mask, None)
        actual = adapted(g, valid, kind, center, slot, feats, previews, mask, None)
    torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
    torch.testing.assert_close(actual[6], expected[6], rtol=0, atol=0)

    with torch.inference_mode():
        adapted.subset_pair_interaction_play_gate.fill_(0.25)
        adapted.subset_pair_interaction_disc_gate.fill_(-0.2)
        shifted = adapted(g, valid, kind, center, slot, feats, previews, mask, None)
    assert torch.count_nonzero(shifted[0][0, :637] - expected[0][0, :637]) > 0
    assert torch.count_nonzero(shifted[0][0, 637:1274] - expected[0][0, 637:1274]) > 0
    torch.testing.assert_close(shifted[6], expected[6], rtol=0, atol=0)


def test_bilinear_subset_pool_receives_gradient_and_uses_adam() -> None:
    from prnt.env import ACTION_DIM, D_GLOBAL, D_PREVIEW, D_TOKEN, MAX_TOKENS, NUM_SUBSETS
    from prnt.model import BalatroEntityNet, ModelConfig

    torch.manual_seed(20261226)
    model = BalatroEntityNet(
        ModelConfig(
            d_model=32,
            n_layers=1,
            n_heads=4,
            d_ff=64,
            d_subset=16,
            num_value_bins=8,
            subset_pair_interaction_dim=8,
        )
    )
    with torch.no_grad():
        model.subset_pair_interaction_play_gate.fill_(0.1)
        model.subset_pair_interaction_disc_gate.fill_(-0.1)

    g = torch.zeros(1, D_GLOBAL)
    valid = torch.zeros(1, MAX_TOKENS, dtype=torch.bool)
    valid[:, :10] = True
    kind = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    kind[:, :10] = torch.arange(10) % 8
    center = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    slot = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    feats = torch.randn(1, MAX_TOKENS, D_TOKEN)
    previews = torch.randn(1, NUM_SUBSETS, D_PREVIEW)
    mask = torch.ones(1, ACTION_DIM, dtype=torch.bool)
    output = model(g, valid, kind, center, slot, feats, previews, mask, None)
    weights = torch.randn(1274)
    loss = (output[0][0, :1274] * weights).sum()
    loss.backward()

    for name, parameter in model.named_parameters():
        if name.startswith("subset_pair_interaction_"):
            assert parameter.grad is not None
            assert torch.isfinite(parameter.grad).all()
            assert torch.count_nonzero(parameter.grad) > 0

    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith("subset_pair_interaction_"))
    muon, adam = build_muon_adamw_optimizers(model)
    assert not any(
        parameter.requires_grad
        for group in muon.param_groups
        for parameter in group["params"]
    )
    assert len(adam.param_groups[0]["params"]) == 6


def test_raw_entity_pma_is_disabled_by_default_and_has_exact_production_count() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig

    default = BalatroEntityNet(
        ModelConfig(
            d_model=32,
            n_layers=1,
            n_heads=4,
            d_ff=64,
            d_subset=16,
            num_value_bins=8,
        )
    )
    assert not any(
        name.startswith("raw_entity_pma_") for name in default.state_dict()
    )

    model = BalatroEntityNet(
        ModelConfig(
            d_model=256,
            n_layers=1,
            n_heads=8,
            d_ff=1024,
            d_subset=64,
            num_value_bins=81,
            raw_entity_pma_skip_dim=64,
        )
    )
    pma = [
        parameter
        for name, parameter in model.named_parameters()
        if name.startswith("raw_entity_pma_")
    ]
    assert len(pma) == 5
    assert sum(parameter.numel() for parameter in pma) == 33_344
    assert model.raw_entity_pma_query.shape == (256,)
    assert model.raw_entity_pma_down.weight.shape == (64, 256)
    assert model.raw_entity_pma_up.weight.shape == (256, 64)
    assert torch.count_nonzero(model.raw_entity_pma_up.weight) == 0
    assert torch.count_nonzero(model.raw_entity_pma_up.bias) == 0


def test_raw_entity_pma_is_identity_initialized_and_reads_raw_entities() -> None:
    from prnt.env import ACTION_DIM, D_GLOBAL, D_PREVIEW, D_TOKEN, MAX_TOKENS, NUM_SUBSETS
    from prnt.model import (
        CONTENT_ROWS,
        NUM_KINDS,
        NUM_SLOTS,
        BalatroEntityNet,
        ModelConfig,
        load_state_dict_compat,
    )

    torch.manual_seed(20261227)
    common = dict(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        d_subset=16,
        num_value_bins=8,
    )
    base = BalatroEntityNet(ModelConfig(**common)).eval()
    adapted = BalatroEntityNet(
        ModelConfig(**common, raw_entity_pma_skip_dim=8)
    ).eval()
    load_state_dict_compat(adapted, base.state_dict())
    assert torch.count_nonzero(adapted.raw_entity_pma_up.weight) == 0
    assert torch.count_nonzero(adapted.raw_entity_pma_up.bias) == 0

    g = torch.zeros(1, D_GLOBAL)
    valid = torch.zeros(1, MAX_TOKENS, dtype=torch.bool)
    valid[:, :12] = True
    kind = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    kind[:, :12] = torch.arange(12) % NUM_KINDS
    center = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    center[:, :12] = torch.arange(12) % CONTENT_ROWS
    slot = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    slot[:, :12] = torch.arange(12)
    feats = torch.randn(1, MAX_TOKENS, D_TOKEN)
    previews = torch.randn(1, NUM_SUBSETS, D_PREVIEW)
    mask = torch.ones(1, ACTION_DIM, dtype=torch.bool)
    with torch.inference_mode():
        expected = base(g, valid, kind, center, slot, feats, previews, mask, None)
        actual = adapted(g, valid, kind, center, slot, feats, previews, mask, None)
    torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
    torch.testing.assert_close(actual[6], expected[6], rtol=0, atol=0)

    with torch.no_grad():
        adapted.raw_entity_pma_up.weight.fill_(0.01)
        adapted.raw_entity_pma_up.bias.fill_(-0.02)
    with torch.inference_mode():
        base_cls, base_ent = base.encode(g, valid, kind, center, slot, feats)
        adapted_cls, adapted_ent = adapted.encode(
            g, valid, kind, center, slot, feats
        )
        center_idx = center.long().clamp(0, CONTENT_ROWS - 1)
        kind_idx = kind.long().clamp(0, NUM_KINDS - 1)
        slot_idx = (slot.long() + 1).clamp(0, NUM_SLOTS - 1)
        raw_ent = (
            adapted.kind_emb(kind_idx)
            + adapted.center_emb(center_idx)
            + adapted.content_proj(adapted.content_table[center_idx])
            + adapted.slot_emb(slot_idx)
            + adapted.feat_proj(feats)
        )
        expected_skip = adapted._raw_entity_pma_skip(raw_ent, valid)
    assert torch.count_nonzero(adapted_cls - base_cls) > 0
    torch.testing.assert_close(adapted_cls - base_cls, expected_skip, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(adapted_ent, base_ent, rtol=0, atol=0)


def test_raw_entity_pma_masks_invalid_tokens_and_is_safe_with_no_entities() -> None:
    from prnt.env import MAX_TOKENS
    from prnt.model import BalatroEntityNet, ModelConfig

    torch.manual_seed(20261227)
    model = BalatroEntityNet(
        ModelConfig(
            d_model=32,
            n_layers=1,
            n_heads=4,
            d_ff=64,
            d_subset=16,
            num_value_bins=8,
            raw_entity_pma_skip_dim=8,
        )
    ).eval()
    with torch.no_grad():
        model.raw_entity_pma_down.bias.fill_(0.25)
        model.raw_entity_pma_up.weight.fill_(0.03)
        model.raw_entity_pma_up.bias.fill_(-0.1)
    raw = torch.randn(2, MAX_TOKENS, 32)
    valid = torch.zeros(2, MAX_TOKENS, dtype=torch.bool)
    valid[0, :7] = True
    valid[1, :3] = True
    changed_invalid = raw.clone()
    changed_invalid[~valid] = torch.randn_like(changed_invalid[~valid])
    empty_valid = torch.zeros_like(valid)
    with torch.inference_mode():
        context, weights = model._raw_entity_pma_context(raw, valid)
        changed_context, changed_weights = model._raw_entity_pma_context(
            changed_invalid, valid
        )
        skip = model._raw_entity_pma_skip(raw, valid)
        changed_skip = model._raw_entity_pma_skip(changed_invalid, valid)
        empty_context, empty_weights = model._raw_entity_pma_context(
            changed_invalid, empty_valid
        )
        empty_skip = model._raw_entity_pma_skip(changed_invalid, empty_valid)
    assert torch.isfinite(weights).all()
    assert torch.count_nonzero(weights[~valid]) == 0
    assert torch.isfinite(context).all()
    torch.testing.assert_close(changed_weights, weights, rtol=0, atol=0)
    torch.testing.assert_close(changed_context, context, rtol=0, atol=0)
    torch.testing.assert_close(changed_skip, skip, rtol=0, atol=0)
    assert torch.isfinite(empty_weights).all()
    assert torch.isfinite(empty_context).all()
    assert torch.isfinite(empty_skip).all()
    assert torch.count_nonzero(empty_weights) == 0
    assert torch.count_nonzero(empty_context) == 0
    assert torch.count_nonzero(empty_skip) == 0


def test_raw_entity_pma_receives_gradients_and_uses_adam() -> None:
    from prnt.env import ACTION_DIM, D_GLOBAL, D_PREVIEW, D_TOKEN, MAX_TOKENS, NUM_SUBSETS
    from prnt.model import BalatroEntityNet, ModelConfig
    from prnt.ppo import build_muon_adamw_optimizers

    torch.manual_seed(20261227)
    model = BalatroEntityNet(
        ModelConfig(
            d_model=32,
            n_layers=1,
            n_heads=4,
            d_ff=64,
            d_subset=16,
            num_value_bins=8,
            raw_entity_pma_skip_dim=8,
        )
    )
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith("raw_entity_pma_"))
    pma_parameters = [
        parameter
        for name, parameter in model.named_parameters()
        if name.startswith("raw_entity_pma_")
    ]
    muon, adam = build_muon_adamw_optimizers(model)
    muon_ids = {
        id(parameter)
        for group in muon.param_groups
        for parameter in group["params"]
    }
    adam_ids = {
        id(parameter)
        for group in adam.param_groups
        for parameter in group["params"]
    }
    assert all(id(parameter) not in muon_ids for parameter in pma_parameters)
    assert all(id(parameter) in adam_ids for parameter in pma_parameters)

    with torch.no_grad():
        model.raw_entity_pma_up.weight.fill_(0.02)
        model.raw_entity_pma_up.bias.fill_(0.01)
    g = torch.zeros(1, D_GLOBAL)
    valid = torch.zeros(1, MAX_TOKENS, dtype=torch.bool)
    valid[:, :10] = True
    kind = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    kind[:, :10] = torch.arange(10) % 8
    center = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    slot = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    feats = torch.randn(1, MAX_TOKENS, D_TOKEN)
    previews = torch.zeros(1, NUM_SUBSETS, D_PREVIEW)
    mask = torch.ones(1, ACTION_DIM, dtype=torch.bool)
    output = model(g, valid, kind, center, slot, feats, previews, mask, None)
    loss = (output[0][0, :1274] * torch.linspace(0.5, 1.5, 1274)).sum()
    loss.backward()
    for parameter in pma_parameters:
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert torch.count_nonzero(parameter.grad) > 0


def test_preview_threshold_utility_preserves_parent_and_is_adamw_only() -> None:
    from prnt.env import ACTION_DIM, D_GLOBAL, D_PREVIEW, D_TOKEN, MAX_TOKENS, NUM_SUBSETS
    from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat

    common = dict(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        d_subset=16,
        num_value_bins=8,
    )
    base = BalatroEntityNet(ModelConfig(**common)).eval()
    adapted = BalatroEntityNet(
        ModelConfig(**common, preview_threshold_utility_dim=32)
    ).eval()
    assert not any(
        key.startswith("preview_threshold_utility_")
        for key in base.state_dict()
    )
    load_state_dict_compat(adapted, base.state_dict())
    parameters = [
        (name, parameter)
        for name, parameter in adapted.named_parameters()
        if name.startswith("preview_threshold_utility_")
    ]
    assert sum(parameter.numel() for _, parameter in parameters) == 2113
    assert torch.count_nonzero(
        adapted.preview_threshold_utility_mlp[-1].weight
    ) == 0
    assert torch.count_nonzero(
        adapted.preview_threshold_utility_mlp[-1].bias
    ) == 0

    torch.manual_seed(4242)
    g = torch.zeros(1, D_GLOBAL)
    valid = torch.zeros(1, MAX_TOKENS, dtype=torch.bool)
    valid[:, :10] = True
    kind = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    center = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    slot = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    feats = torch.randn(1, MAX_TOKENS, D_TOKEN)
    previews = torch.randn(1, NUM_SUBSETS, D_PREVIEW)
    mask = torch.zeros(1, ACTION_DIM, dtype=torch.bool)
    mask[0, :3] = True
    with torch.inference_mode():
        expected = base(g, valid, kind, center, slot, feats, previews, mask, None)
        initial = adapted(
            g, valid, kind, center, slot, feats, previews, mask, None
        )
    torch.testing.assert_close(initial[0], expected[0], rtol=0, atol=0)
    torch.testing.assert_close(initial[6], expected[6], rtol=0, atol=0)

    for _, parameter in adapted.named_parameters():
        parameter.requires_grad_(False)
    for _, parameter in parameters:
        parameter.requires_grad_(True)
    muon, adam = build_muon_adamw_optimizers(adapted)
    expected_ids = {id(parameter) for _, parameter in parameters}
    muon_ids = {
        id(parameter)
        for group in muon.param_groups
        for parameter in group["params"]
    }
    adam_ids = {
        id(parameter)
        for group in adam.param_groups
        for parameter in group["params"]
    }
    assert expected_ids.isdisjoint(muon_ids)
    assert expected_ids <= adam_ids


def test_preview_threshold_utility_features_are_masked_finite_and_exact() -> None:
    from prnt.env import D_PREVIEW, NUM_SUBSETS
    from prnt.model import BalatroEntityNet

    torch.manual_seed(90210)
    previews = torch.randn(2, NUM_SUBSETS, D_PREVIEW, requires_grad=True)
    valid = torch.zeros(2, NUM_SUBSETS, dtype=torch.bool)
    valid[0, [0, 2, 6]] = True
    features = BalatroEntityNet._preview_threshold_utility_features(
        previews, valid
    )
    assert features.shape == (2, NUM_SUBSETS, 64)
    assert torch.isfinite(features).all()
    assert torch.count_nonzero(features[~valid]) == 0
    assert torch.count_nonzero(features[1]) == 0

    legal_previews = previews[0, valid[0]].detach()
    candidate = previews[0, 2].detach()
    torch.testing.assert_close(
        features[0, 2, :18], candidate, rtol=0, atol=0
    )
    torch.testing.assert_close(
        features[0, 2, 18:36],
        candidate - legal_previews.mean(dim=0),
        rtol=1e-6,
        atol=1e-7,
    )
    torch.testing.assert_close(
        features[0, 2, 36:54],
        candidate - legal_previews.amax(dim=0),
        rtol=1e-6,
        atol=1e-7,
    )

    ratio = candidate[2].clamp(min=0.0, max=4.0)
    shortfall = torch.relu(1.0 - ratio)
    overkill = torch.relu(ratio - 1.0).clamp_max(3.0)
    guaranteed = candidate[3].clamp(min=0.0, max=1.0)
    possible = candidate[4].clamp(min=0.0, max=1.0)
    growth = candidate[16].clamp(min=0.0, max=1.0)
    grown = candidate[17].clamp(min=0.0, max=1.0)
    dollars = candidate[7].clamp(min=-2.0, max=5.0)
    expected_interactions = torch.stack(
        (
            shortfall,
            overkill,
            guaranteed * growth,
            possible * growth,
            guaranteed * overkill,
            guaranteed * dollars,
            guaranteed * grown,
            shortfall * growth,
            overkill * growth,
            (possible - guaranteed).clamp_min(0.0),
        )
    )
    torch.testing.assert_close(
        features[0, 2, 54:], expected_interactions, rtol=1e-6, atol=1e-7
    )

    changed = previews.detach().clone()
    changed[0, 1] = float("nan")
    changed_again = changed.clone()
    changed_again[0, 1] = -1.0e6
    first = BalatroEntityNet._preview_threshold_utility_features(
        changed, valid
    )
    second = BalatroEntityNet._preview_threshold_utility_features(
        changed_again, valid
    )
    assert torch.isfinite(first).all()
    assert torch.isfinite(second).all()
    torch.testing.assert_close(first[valid], features[valid], rtol=0, atol=0)
    torch.testing.assert_close(second[valid], features[valid], rtol=0, atol=0)

    features.sum().backward()
    assert previews.grad is not None
    assert torch.isfinite(previews.grad).all()
    assert torch.count_nonzero(previews.grad[~valid]) == 0


def test_preview_threshold_utility_zeroes_illegal_and_handles_empty_sets() -> None:
    from prnt.env import D_PREVIEW, NUM_SUBSETS
    from prnt.model import BalatroEntityNet, ModelConfig

    model = BalatroEntityNet(
        ModelConfig(
            d_model=32,
            n_layers=1,
            n_heads=4,
            d_ff=64,
            d_subset=16,
            num_value_bins=8,
            preview_threshold_utility_dim=32,
        )
    ).eval()
    with torch.no_grad():
        model.preview_threshold_utility_mlp[-1].weight.fill_(0.03)
        model.preview_threshold_utility_mlp[-1].bias.fill_(0.125)
    previews = torch.randn(
        2, NUM_SUBSETS, D_PREVIEW, requires_grad=True
    )
    valid = torch.zeros(2, NUM_SUBSETS, dtype=torch.bool)
    valid[0, [0, 4]] = True
    residual = model._preview_threshold_utility_residual(previews, valid)
    assert torch.isfinite(residual).all()
    assert torch.count_nonzero(residual[~valid]) == 0
    assert torch.count_nonzero(residual[1]) == 0
    assert torch.count_nonzero(residual[0, valid[0]]) > 0

    residual.sum().backward()
    assert previews.grad is not None
    assert torch.isfinite(previews.grad).all()
    assert torch.count_nonzero(previews.grad[~valid]) == 0

    with torch.inference_mode():
        empty = model._preview_threshold_utility_residual(
            previews.detach(), torch.zeros_like(valid)
        )
    assert torch.isfinite(empty).all()
    assert torch.count_nonzero(empty) == 0


def test_preview_threshold_utility_receives_gradients_after_head_opens() -> None:
    from prnt.env import ACTION_DIM, D_GLOBAL, D_PREVIEW, D_TOKEN, MAX_TOKENS, NUM_SUBSETS
    from prnt.model import BalatroEntityNet, ModelConfig

    torch.manual_seed(20261227)
    model = BalatroEntityNet(
        ModelConfig(
            d_model=32,
            n_layers=1,
            n_heads=4,
            d_ff=64,
            d_subset=16,
            num_value_bins=8,
            preview_threshold_utility_dim=32,
        )
    )
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith("preview_threshold_utility_"))

    g = torch.zeros(1, D_GLOBAL)
    valid = torch.zeros(1, MAX_TOKENS, dtype=torch.bool)
    valid[:, :10] = True
    kind = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    center = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    slot = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    feats = torch.randn(1, MAX_TOKENS, D_TOKEN)
    previews = torch.randn(1, NUM_SUBSETS, D_PREVIEW)
    mask = torch.zeros(1, ACTION_DIM, dtype=torch.bool)
    mask[0, :4] = True

    output = model(g, valid, kind, center, slot, feats, previews, mask, None)
    output[0][0, :4].sum().backward()
    first = model.preview_threshold_utility_mlp[0]
    last = model.preview_threshold_utility_mlp[-1]
    assert last.weight.grad is not None
    assert torch.isfinite(last.weight.grad).all()
    assert torch.count_nonzero(last.weight.grad) > 0
    assert last.bias.grad is not None
    assert torch.isfinite(last.bias.grad).all()
    assert torch.count_nonzero(last.bias.grad) > 0

    model.zero_grad(set_to_none=True)
    with torch.no_grad():
        last.weight.fill_(0.01)
        last.bias.fill_(0.002)
    output = model(g, valid, kind, center, slot, feats, previews, mask, None)
    output[0][0, :4].sum().backward()
    assert first.weight.grad is not None
    assert first.bias.grad is not None
    assert torch.isfinite(first.weight.grad).all()
    assert torch.isfinite(first.bias.grad).all()
    assert torch.count_nonzero(first.weight.grad) > 0
    assert torch.count_nonzero(first.bias.grad) > 0


def test_phase_film_trunk_zero_initialized_parameter_bounded_and_adam_only() -> None:
    base = EntityTransformerBlock(32, 4, 64)
    assert not any("phase_film_trunk_" in name for name, _ in base.named_parameters())

    block = EntityTransformerBlock(32, 4, 64, phase_film_trunk_dim=16)
    film_params = {
        name: parameter
        for name, parameter in block.named_parameters()
        if "phase_film_trunk_" in name
    }
    assert set(film_params) == {
        "phase_film_trunk_phase",
        "phase_film_trunk_context.weight",
        "phase_film_trunk_context.bias",
        "phase_film_trunk_out.weight",
        "phase_film_trunk_out.bias",
    }
    # 5*16 phase code + (32*16+16) context + (32*32+64) output.
    assert sum(parameter.numel() for parameter in film_params.values()) == 2_720
    assert torch.count_nonzero(block.phase_film_trunk_out.weight) == 0
    assert torch.count_nonzero(block.phase_film_trunk_out.bias) == 0

    for parameter in block.parameters():
        parameter.requires_grad_(False)
    for parameter in film_params.values():
        parameter.requires_grad_(True)
    muon, adam = build_muon_adamw_optimizers(block)
    muon_ids = {
        id(p)
        for group in muon.param_groups
        for p in group["params"]
        if p.requires_grad
    }
    assert not muon_ids
    adam_ids = {
        id(p)
        for group in adam.param_groups
        for p in group["params"]
        if p.requires_grad
    }
    assert adam_ids == {id(parameter) for parameter in film_params.values()}


def test_phase_film_trunk_block_is_exact_identity_and_masks_inactive_routes() -> None:
    torch.manual_seed(20261227)
    base = EntityTransformerBlock(32, 4, 64).eval()
    adapted = EntityTransformerBlock(32, 4, 64, phase_film_trunk_dim=16).eval()
    missing, unexpected = adapted.load_state_dict(base.state_dict(), strict=False)
    assert unexpected == []
    assert set(missing) == {
        "phase_film_trunk_phase",
        "phase_film_trunk_context.weight",
        "phase_film_trunk_context.bias",
        "phase_film_trunk_out.weight",
        "phase_film_trunk_out.bias",
    }

    x = torch.randn(3, 6, 32)
    bias = torch.zeros(1, 4, 6, 6)
    valid = torch.ones(3, 6, dtype=torch.bool)
    routes = torch.tensor([0, 1, -1], dtype=torch.long)
    with torch.inference_mode():
        expected = base(x, bias)
        actual = adapted(
            x,
            bias,
            sequence_valid=valid,
            phase_trunk_route=routes,
        )
    assert torch.equal(actual, expected)

    with torch.no_grad():
        adapted.phase_film_trunk_out.weight.fill_(0.01)
        adapted.phase_film_trunk_out.bias.fill_(0.02)
        shifted = adapted(
            x,
            bias,
            sequence_valid=valid,
            phase_trunk_route=routes,
        )
    assert torch.count_nonzero(shifted[0] - expected[0]) > 0
    assert torch.count_nonzero(shifted[1] - expected[1]) > 0
    # -1 is an automatic/terminal phase and must stay bitwise untouched.
    assert torch.equal(shifted[2], expected[2])

    with torch.no_grad():
        no_valid = torch.zeros(3, 6, dtype=torch.bool)
        empty_mask_out = adapted(
            x,
            bias,
            sequence_valid=no_valid,
            phase_trunk_route=routes,
        )
    assert torch.equal(empty_mask_out, expected)


def test_phase_film_trunk_gradients_open_encoder_and_respect_phase_routes() -> None:
    torch.manual_seed(20261228)
    block = EntityTransformerBlock(32, 4, 64, phase_film_trunk_dim=16)
    for name, parameter in block.named_parameters():
        parameter.requires_grad_(name.startswith("phase_film_trunk_"))

    # The zero output projection receives the first update.  Opening it with a
    # small finite weight lets the phase/context encoders receive gradients as
    # they will after the first optimizer step in training.
    with torch.no_grad():
        block.phase_film_trunk_out.weight.fill_(0.01)
        block.phase_film_trunk_out.bias.fill_(0.002)
    x = torch.randn(3, 6, 32)
    bias = torch.zeros(1, 4, 6, 6)
    valid = torch.ones(3, 6, dtype=torch.bool)
    routes = torch.tensor([0, 1, -1], dtype=torch.long)
    output = block(
        x,
        bias,
        sequence_valid=valid,
        phase_trunk_route=routes,
    )
    output.square().mean().backward()

    phase_grad = block.phase_film_trunk_phase.grad
    assert phase_grad is not None
    assert torch.isfinite(phase_grad).all()
    assert torch.count_nonzero(phase_grad[0]) > 0
    assert torch.count_nonzero(phase_grad[1]) > 0
    assert torch.count_nonzero(phase_grad[2:]) == 0
    for name in (
        "phase_film_trunk_context.weight",
        "phase_film_trunk_context.bias",
        "phase_film_trunk_out.weight",
        "phase_film_trunk_out.bias",
    ):
        grad = block.get_parameter(name).grad
        assert grad is not None
        assert torch.isfinite(grad).all()
        assert torch.count_nonzero(grad) > 0


def test_phase_film_trunk_preserves_model_outputs_and_only_changes_active_phases() -> None:
    from prnt.env import ACTION_DIM, D_GLOBAL, D_PREVIEW, D_TOKEN, MAX_TOKENS, NUM_SUBSETS
    from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat

    common = dict(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        d_subset=16,
        num_value_bins=8,
    )
    torch.manual_seed(310)
    base = BalatroEntityNet(ModelConfig(**common)).eval()
    torch.manual_seed(311)
    adapted = BalatroEntityNet(
        ModelConfig(**common, phase_film_trunk_dim=16)
    ).eval()
    load_state_dict_compat(adapted, base.state_dict())

    g = torch.zeros(7, D_GLOBAL)
    g[:, :7] = torch.eye(7)
    valid = torch.zeros(7, MAX_TOKENS, dtype=torch.bool)
    valid[:, :10] = True
    kind = torch.zeros(7, MAX_TOKENS, dtype=torch.long)
    center = torch.zeros(7, MAX_TOKENS, dtype=torch.long)
    slot = torch.zeros(7, MAX_TOKENS, dtype=torch.long)
    feats = torch.randn(7, MAX_TOKENS, D_TOKEN)
    previews = torch.zeros(7, NUM_SUBSETS, D_PREVIEW)
    mask = torch.ones(7, ACTION_DIM, dtype=torch.bool)
    with torch.inference_mode():
        expected = base(g, valid, kind, center, slot, feats, previews, mask, None)
        actual = adapted(g, valid, kind, center, slot, feats, previews, mask, None)
    for output_idx in range(len(expected)):
        assert torch.equal(actual[output_idx], expected[output_idx])

    # After opening the zero-output generator, active phases change the policy
    # while RoundEval (2) and GameOver (5) remain exact base outputs.
    with torch.no_grad():
        for block in adapted.blocks:
            block.phase_film_trunk_out.weight.fill_(0.01)
            block.phase_film_trunk_out.bias.fill_(0.002)
        shifted = adapted(g, valid, kind, center, slot, feats, previews, mask, None)
    for phase_id in (0, 1, 3, 4, 6):
        assert torch.count_nonzero(shifted[0][phase_id] - expected[0][phase_id]) > 0
    for phase_id in (2, 5):
        assert torch.equal(shifted[0][phase_id], expected[0][phase_id])


def test_phase_film_trunk_context_strictly_masks_invalid_tokens() -> None:
    torch.manual_seed(312)
    block = EntityTransformerBlock(32, 4, 64, phase_film_trunk_dim=16)
    with torch.no_grad():
        block.phase_film_trunk_out.weight.fill_(0.01)
        block.phase_film_trunk_out.bias.fill_(0.002)

    x = torch.randn(2, 6, 32)
    valid = torch.zeros(2, 6, dtype=torch.bool)
    valid[:, :3] = True
    routes = torch.tensor([0, 1], dtype=torch.long)
    x_sentinel = x.clone()
    x_sentinel[:, 3:] = 1_000.0
    x_nan = x.clone()
    x_nan[:, 3:] = float("nan")
    clean_scale, clean_bias, clean_active = block._phase_film_trunk_modulation(
        x, valid, routes
    )
    for poisoned_x in (x_sentinel, x_nan):
        scale, bias, active = block._phase_film_trunk_modulation(
            poisoned_x, valid, routes
        )
        assert torch.equal(scale, clean_scale)
        assert torch.equal(bias, clean_bias)
        assert torch.equal(active, clean_active)

    empty = torch.zeros_like(valid)
    _, _, empty_active = block._phase_film_trunk_modulation(x, empty, routes)
    assert torch.count_nonzero(empty_active) == 0


def test_preview_moe_is_zero_initialized_parameter_bounded_and_adam_only() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat
    from prnt.ppo import build_muon_adamw_optimizers

    common = dict(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        d_subset=16,
        num_value_bins=8,
    )
    torch.manual_seed(401)
    base = BalatroEntityNet(ModelConfig(**common))
    adapted = BalatroEntityNet(ModelConfig(**common, preview_moe_dim=32))

    assert not any(key.startswith("preview_moe_") for key in base.state_dict())
    load_state_dict_compat(adapted, base.state_dict())
    assert len(adapted.preview_moe_experts) == 4
    assert adapted.preview_moe_router[2].out_features == 4
    for expert in adapted.preview_moe_experts:
        assert expert[0].in_features == 16
        assert expert[-1].out_features == 1
        assert torch.count_nonzero(expert[-1].weight) == 0
        assert torch.count_nonzero(expert[-1].bias) == 0

    # ds=16, width=32: router 372 + four experts x 577 = 2,680.
    assert sum(
        p.numel()
        for name, p in adapted.named_parameters()
        if name.startswith("preview_moe_")
    ) == 2680

    muon, adamw = build_muon_adamw_optimizers(adapted)
    prefix_ids = {
        id(p)
        for name, p in adapted.named_parameters()
        if name.startswith("preview_moe_")
    }
    muon_ids = {id(p) for group in muon.param_groups for p in group["params"]}
    adamw_ids = {id(p) for group in adamw.param_groups for p in group["params"]}
    assert prefix_ids <= adamw_ids
    assert prefix_ids.isdisjoint(muon_ids)


def test_preview_moe_preserves_parent_outputs() -> None:
    from prnt.env import ACTION_DIM, D_GLOBAL, D_PREVIEW, D_TOKEN, MAX_TOKENS, NUM_SUBSETS
    from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat

    common = dict(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        d_subset=16,
        num_value_bins=8,
    )
    torch.manual_seed(402)
    base = BalatroEntityNet(ModelConfig(**common)).eval()
    adapted = BalatroEntityNet(
        ModelConfig(**common, preview_moe_dim=32)
    ).eval()
    load_state_dict_compat(adapted, base.state_dict())

    g = torch.zeros(1, D_GLOBAL)
    g[0, 1] = 1.0
    valid = torch.zeros(1, MAX_TOKENS, dtype=torch.bool)
    valid[:, :10] = True
    kind = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    center = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    slot = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    feats = torch.randn(1, MAX_TOKENS, D_TOKEN) * 0.1
    previews = torch.randn(1, NUM_SUBSETS, D_PREVIEW)
    mask = torch.ones(1, ACTION_DIM, dtype=torch.bool)
    with torch.inference_mode():
        expected = base(g, valid, kind, center, slot, feats, previews, mask, None)
        initial = adapted(g, valid, kind, center, slot, feats, previews, mask, None)
    assert torch.equal(initial[0], expected[0])
    assert torch.equal(initial[6], expected[6])
    assert all(torch.equal(a, e) for a, e in zip(initial, expected))


def test_preview_moe_routes_only_legal_candidates_and_zeroes_invalid() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig

    torch.manual_seed(403)
    model = BalatroEntityNet(
        ModelConfig(
            d_model=32,
            n_layers=1,
            n_heads=4,
            d_ff=64,
            d_subset=16,
            num_value_bins=8,
            preview_moe_dim=32,
        )
    )
    play_h = torch.randn(2, 637, 16, requires_grad=True)
    previews = torch.randn(2, 637, 18)
    valid = torch.zeros(2, 637, dtype=torch.bool)
    valid[0, :17] = True
    poisoned = previews.clone()
    poisoned[~valid] = float("nan")

    routes = model._preview_moe_routing(poisoned, valid)
    assert routes.shape == (2, 637, 4)
    assert torch.isfinite(routes).all()
    torch.testing.assert_close(routes.sum(dim=-1), torch.ones(2, 637))
    assert torch.equal(routes[1], routes[1, :1].expand_as(routes[1]))

    initial = model._preview_moe_residual(play_h, poisoned, valid)
    assert torch.equal(initial, torch.zeros_like(initial))

    with torch.no_grad():
        for expert_idx, expert in enumerate(model.preview_moe_experts):
            expert[-1].weight.fill_(0.01 * (expert_idx + 1))
            expert[-1].bias.fill_(0.2 * (expert_idx + 1))
        buried_hidden = play_h.detach().clone()
        buried_hidden[~valid] = float("nan")

    residual = model._preview_moe_residual(buried_hidden, poisoned, valid)
    assert torch.isfinite(residual).all()
    assert torch.count_nonzero(residual[~valid]) == 0
    changed_previews = poisoned.detach().clone()
    changed_previews[valid] = changed_previews[valid].roll(1, dims=-1) * 3.0
    changed = model._preview_moe_residual(
        buried_hidden, changed_previews, valid
    )
    assert not torch.equal(changed[valid], residual[valid])


def test_preview_moe_backpropagates_to_router_and_every_expert() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig

    torch.manual_seed(404)
    model = BalatroEntityNet(
        ModelConfig(
            d_model=32,
            n_layers=1,
            n_heads=4,
            d_ff=64,
            d_subset=16,
            num_value_bins=8,
            preview_moe_dim=32,
        )
    )
    play_h = torch.randn(2, 637, 16, requires_grad=True)
    previews = torch.randn(2, 637, 18)
    valid = torch.zeros(2, 637, dtype=torch.bool)
    valid[0, :23] = True
    valid[1, :11] = True

    with torch.no_grad():
        for expert_idx, expert in enumerate(model.preview_moe_experts):
            expert[-1].weight.fill_(0.02 * (expert_idx + 1))
            expert[-1].bias.fill_(0.1 * (expert_idx + 1))

    residual = model._preview_moe_residual(play_h, previews, valid)
    residual[valid].sum().backward()
    assert torch.isfinite(play_h.grad).all()
    assert torch.count_nonzero(play_h.grad[valid]) > 0
    assert torch.count_nonzero(play_h.grad[~valid]) == 0

    for parameter in model.preview_moe_router.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert torch.count_nonzero(parameter.grad) > 0
    for expert in model.preview_moe_experts:
        assert expert[0].weight.grad is not None
        assert torch.isfinite(expert[0].weight.grad).all()
        assert torch.count_nonzero(expert[0].weight.grad) > 0
        assert expert[-1].weight.grad is not None
        assert torch.isfinite(expert[-1].weight.grad).all()
        assert torch.count_nonzero(expert[-1].weight.grad) > 0


def test_open_preview_moe_only_changes_play_policy_logits() -> None:
    from prnt.env import ACTION_DIM, D_GLOBAL, D_PREVIEW, D_TOKEN, MAX_TOKENS, NUM_SUBSETS
    from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat

    common = dict(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        d_subset=16,
        num_value_bins=8,
    )
    torch.manual_seed(405)
    base = BalatroEntityNet(ModelConfig(**common)).eval()
    adapted = BalatroEntityNet(
        ModelConfig(**common, preview_moe_dim=32)
    ).eval()
    load_state_dict_compat(adapted, base.state_dict())
    with torch.no_grad():
        for expert_idx, expert in enumerate(adapted.preview_moe_experts):
            expert[-1].weight.fill_(0.02 * (expert_idx + 1))
            expert[-1].bias.fill_(0.1 * (expert_idx + 1))

    g = torch.zeros(1, D_GLOBAL)
    g[0, 1] = 1.0
    valid = torch.zeros(1, MAX_TOKENS, dtype=torch.bool)
    valid[:, :10] = True
    kind = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    center = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    slot = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    feats = torch.randn(1, MAX_TOKENS, D_TOKEN) * 0.1
    previews = torch.randn(1, NUM_SUBSETS, D_PREVIEW)
    mask = torch.ones(1, ACTION_DIM, dtype=torch.bool)
    with torch.inference_mode():
        expected = base(g, valid, kind, center, slot, feats, previews, mask, None)
        shifted = adapted(g, valid, kind, center, slot, feats, previews, mask, None)

    assert torch.count_nonzero(shifted[0][:, :NUM_SUBSETS] - expected[0][:, :NUM_SUBSETS]) > 0
    assert torch.equal(
        shifted[0][:, NUM_SUBSETS:], expected[0][:, NUM_SUBSETS:]
    )
    for output_idx in range(1, len(expected)):
        assert torch.equal(shifted[output_idx], expected[output_idx])

def test_subset_hypergraph_is_disabled_by_default_and_zero_initialized() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig

    common = dict(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        d_subset=16,
        num_value_bins=8,
    )
    default = BalatroEntityNet(ModelConfig(**common))
    assert not any(name.startswith("subset_hypergraph_") for name in default.state_dict())

    production = BalatroEntityNet(
        ModelConfig(
            d_model=256,
            n_layers=1,
            n_heads=8,
            d_ff=1024,
            d_subset=64,
            num_value_bins=81,
            subset_hypergraph_dim=16,
        )
    )
    added = [
        (name, parameter)
        for name, parameter in production.named_parameters()
        if name.startswith("subset_hypergraph_")
    ]
    assert len(added) == 12
    assert sum(parameter.numel() for _, parameter in added) == 5_475
    hypergraph_state_keys = {
        name for name in production.state_dict() if name.startswith("subset_hypergraph_")
    }
    assert hypergraph_state_keys == {name for name, _ in added}
    assert production.subset_hypergraph_pair_slots.shape == (45, 2)
    assert production.subset_hypergraph_triple_slots.shape == (120, 3)
    assert production.subset_hypergraph_pair_inc.shape == (637, 45)
    assert production.subset_hypergraph_triple_inc.shape == (637, 120)
    assert int(production.subset_hypergraph_pair_inc.sum()) == 4_185
    assert int(production.subset_hypergraph_triple_inc.sum()) == 3_480
    for head in (
        production.subset_hypergraph_unary_out,
        production.subset_hypergraph_pair_out,
        production.subset_hypergraph_triple_out,
    ):
        assert torch.count_nonzero(head.weight) == 0
        assert torch.count_nonzero(head.bias) == 0


def test_subset_hypergraph_is_identity_initialized_and_preserves_outputs() -> None:
    from prnt.env import ACTION_DIM, D_GLOBAL, D_PREVIEW, D_TOKEN, MAX_TOKENS, NUM_SUBSETS
    from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat

    torch.manual_seed(20261227)
    common = dict(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        d_subset=16,
        num_value_bins=8,
    )
    base = BalatroEntityNet(ModelConfig(**common)).eval()
    adapted = BalatroEntityNet(
        ModelConfig(**common, subset_hypergraph_dim=8)
    ).eval()
    patched = load_state_dict_compat(adapted, base.state_dict())
    assert len(patched) == 12
    assert all(name.startswith("subset_hypergraph_") for name in patched)

    g = torch.zeros(1, D_GLOBAL)
    valid = torch.zeros(1, MAX_TOKENS, dtype=torch.bool)
    valid[:, :10] = True
    kind = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    kind[:, :10] = torch.arange(10) % 8
    center = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    slot = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    feats = torch.randn(1, MAX_TOKENS, D_TOKEN)
    previews = torch.randn(1, NUM_SUBSETS, D_PREVIEW)
    mask = torch.ones(1, ACTION_DIM, dtype=torch.bool)
    with torch.inference_mode():
        expected = base(g, valid, kind, center, slot, feats, previews, mask, None)
        actual = adapted(g, valid, kind, center, slot, feats, previews, mask, None)
    torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
    torch.testing.assert_close(actual[6], expected[6], rtol=0, atol=0)


def test_subset_hypergraph_aggregates_orders_and_strictly_masks_invalid_cards() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig

    torch.manual_seed(91)
    model = BalatroEntityNet(
        ModelConfig(
            d_model=32,
            n_layers=1,
            n_heads=4,
            d_ff=64,
            d_subset=16,
            num_value_bins=8,
            subset_hypergraph_dim=2,
        )
    ).eval()
    with torch.no_grad():
        model.subset_hypergraph_unary_out.weight.zero_()
        model.subset_hypergraph_unary_out.bias.fill_(1.0)
        model.subset_hypergraph_pair_out.weight.zero_()
        model.subset_hypergraph_pair_out.bias.fill_(2.0)
        model.subset_hypergraph_triple_out.weight.zero_()
        model.subset_hypergraph_triple_out.bias.fill_(3.0)

    sub_mem = torch.zeros(3, 10)
    sub_mem[0, 0] = 1.0
    sub_mem[1, :2] = 1.0
    sub_mem[2, :3] = 1.0
    pair_slots = torch.tensor([[0, 1], [0, 2]], dtype=torch.long)
    triple_slots = torch.tensor([[0, 1, 2]], dtype=torch.long)
    pair_inc = torch.tensor([[0, 0], [1, 0], [1, 1]], dtype=torch.bool)
    triple_inc = torch.tensor([[0], [0], [1]], dtype=torch.bool)
    action_valid = torch.tensor([[True, True, False]])
    hand = torch.zeros(1, 10, 32)
    hand[:, :3, :] = 0.5
    valid = torch.zeros(1, 10, dtype=torch.bool)
    valid[:, :3] = True

    def evaluate(hand_value: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        return model._subset_hypergraph_residual(
            hand_value,
            valid_mask,
            action_valid,
            sub_mem,
            pair_slots,
            triple_slots,
            pair_inc,
            triple_inc,
            model.subset_hypergraph_vertex_proj,
            model.subset_hypergraph_pair_proj,
            model.subset_hypergraph_triple_proj,
            model.subset_hypergraph_unary_out,
            model.subset_hypergraph_pair_out,
            model.subset_hypergraph_triple_out,
        )

    with torch.inference_mode():
        clean = evaluate(hand, valid)
    torch.testing.assert_close(clean, torch.tensor([[1.0, 4.0, 0.0]]), rtol=0, atol=0)

    # Slot 2 is invalid.  Its unary/pair/triple factors must contribute zero even
    # when the invalid input contains NaN.  The remaining valid edges of row 2
    # are its two valid unary factors plus pair (0,1), i.e. 2*1 + 1*2 = 4.
    valid_without_two = valid.clone()
    valid_without_two[:, 2] = False
    action_valid[:, 2] = True
    poisoned = hand.clone()
    poisoned[:, 2, :] = float("nan")
    with torch.inference_mode():
        masked = evaluate(poisoned, valid_without_two)
    assert torch.isfinite(masked).all()
    torch.testing.assert_close(masked, torch.tensor([[1.0, 4.0, 4.0]]), rtol=0, atol=0)

    # No valid cards means every edge is masked, even with nonzero output biases.
    with torch.inference_mode():
        empty = evaluate(poisoned, torch.zeros_like(valid_without_two))
    assert torch.count_nonzero(empty) == 0


def test_subset_hypergraph_receives_gradients_uses_adam_and_keeps_future_fixed() -> None:
    from prnt.env import ACTION_DIM, D_GLOBAL, D_PREVIEW, D_TOKEN, MAX_TOKENS, NUM_SUBSETS
    from prnt.model import BalatroEntityNet, ModelConfig

    torch.manual_seed(7331)
    common = dict(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        d_subset=16,
        num_value_bins=8,
    )
    base = BalatroEntityNet(ModelConfig(**common)).eval()
    model = BalatroEntityNet(
        ModelConfig(**common, subset_hypergraph_dim=8)
    ).eval()
    model.load_state_dict(base.state_dict(), strict=False)
    with torch.no_grad():
        for head in (
            model.subset_hypergraph_unary_out,
            model.subset_hypergraph_pair_out,
            model.subset_hypergraph_triple_out,
        ):
            head.weight.fill_(0.01)
            head.bias.fill_(0.002)

    g = torch.zeros(1, D_GLOBAL)
    valid = torch.zeros(1, MAX_TOKENS, dtype=torch.bool)
    valid[:, :10] = True
    kind = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    kind[:, :10] = torch.arange(10) % 8
    center = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    slot = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    feats = torch.randn(1, MAX_TOKENS, D_TOKEN)
    previews = torch.randn(1, NUM_SUBSETS, D_PREVIEW)
    mask = torch.ones(1, ACTION_DIM, dtype=torch.bool)
    with torch.inference_mode():
        expected = base(g, valid, kind, center, slot, feats, previews, mask, None)
    actual = model(g, valid, kind, center, slot, feats, previews, mask, None)
    assert torch.count_nonzero(actual[0][0, :637] - expected[0][0, :637]) > 0
    torch.testing.assert_close(
        actual[0][0, 637:1274], expected[0][0, 637:1274], rtol=1e-6, atol=1e-7
    )
    torch.testing.assert_close(actual[6], expected[6], rtol=1e-6, atol=1e-7)

    weights = torch.sin(torch.arange(637, dtype=actual[0].dtype) * 0.07)
    (actual[0][0, :637] * weights).sum().backward()
    for name, parameter in model.named_parameters():
        if name.startswith("subset_hypergraph_"):
            assert parameter.grad is not None
            assert torch.isfinite(parameter.grad).all()
            assert torch.count_nonzero(parameter.grad) > 0

    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith("subset_hypergraph_"))
    muon, adam = build_muon_adamw_optimizers(model)
    assert not any(
        parameter.requires_grad
        for group in muon.param_groups
        for parameter in group["params"]
    )
    assert len(adam.param_groups[0]["params"]) == 12


def _slot_attention_parameter_count(dim: int, slots: int) -> int:
    init = slots * dim
    norms = 4 * (2 * dim)
    linear = (
        6 * (dim * dim + dim)
        + (dim * max(1, dim // 2) + max(1, dim // 2))
        + (max(1, dim // 2) + 1)
    )
    gru = 2 * 3 * dim * dim + 2 * 3 * dim
    return init + norms + linear + gru


def test_slot_attention_is_default_off_zero_initialized_and_adam_only() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig

    common = dict(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        d_subset=16,
        num_value_bins=8,
    )
    base = BalatroEntityNet(ModelConfig(**common))
    assert not any(
        name.startswith("play_slot_attention_")
        for name, _ in base.named_parameters()
    )

    model = BalatroEntityNet(
        ModelConfig(**common, slot_attention_slots=4, slot_attention_iterations=2)
    )
    named = [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if name.startswith("play_slot_attention_")
    ]
    assert len(named) == 29
    assert sum(parameter.numel() for _, parameter in named) == (
        _slot_attention_parameter_count(16, 4)
    )
    assert torch.count_nonzero(model.play_slot_attention_out[-1].weight) == 0
    assert torch.count_nonzero(model.play_slot_attention_out[-1].bias) == 0

    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith("play_slot_attention_"))
    muon, adam = build_muon_adamw_optimizers(model)
    assert not any(
        parameter.requires_grad
        for group in muon.param_groups
        for parameter in group["params"]
    )
    adam_ids = {
        id(parameter)
        for group in adam.param_groups
        for parameter in group["params"]
    }
    assert {id(parameter) for _, parameter in named} <= adam_ids


def test_slot_attention_validation_and_parameter_budget_production() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig

    try:
        BalatroEntityNet(
            ModelConfig(
                d_model=32,
                n_layers=1,
                n_heads=4,
                d_ff=64,
                d_subset=16,
                num_value_bins=8,
                slot_attention_slots=4,
                slot_attention_iterations=0,
            )
        )
    except ValueError as exc:
        assert "iterations" in str(exc)
    else:
        raise AssertionError("iterations=0 must fail when slots are enabled")

    model = BalatroEntityNet(
        ModelConfig(
            d_model=256,
            n_layers=1,
            n_heads=8,
            d_ff=1024,
            d_subset=64,
            num_value_bins=8,
            slot_attention_slots=4,
            slot_attention_iterations=2,
        )
    )
    actual = sum(
        parameter.numel()
        for name, parameter in model.named_parameters()
        if name.startswith("play_slot_attention_")
    )
    assert actual == _slot_attention_parameter_count(64, 4) == 52_801


def test_slot_attention_residual_is_zero_initialized_mask_safe_and_nan_isolated() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig

    torch.manual_seed(301)
    model = BalatroEntityNet(
        ModelConfig(
            d_model=32,
            n_layers=1,
            n_heads=4,
            d_ff=64,
            d_subset=16,
            num_value_bins=8,
            slot_attention_slots=4,
            slot_attention_iterations=2,
        )
    ).eval()
    valid = torch.zeros(2, 20, dtype=torch.bool)
    valid[:, :3] = True
    candidates = torch.randn(2, 20, 16)
    candidates[~valid] = float("nan")
    with torch.inference_mode():
        zero_initialized = model._play_slot_attention_residual(candidates, valid)
        all_invalid = model._play_slot_attention_residual(
            torch.full_like(candidates, float("nan")),
            torch.zeros_like(valid),
        )
    assert torch.isfinite(zero_initialized).all()
    assert torch.isfinite(all_invalid).all()
    assert torch.count_nonzero(zero_initialized) == 0
    assert torch.count_nonzero(all_invalid) == 0

    with torch.no_grad():
        model.play_slot_attention_out[-1].weight.fill_(0.01)
        model.play_slot_attention_out[-1].bias.fill_(0.002)
    finite_candidates = candidates.clone()
    finite_candidates[~valid] = 123.0
    with torch.inference_mode():
        nan_invalid = model._play_slot_attention_residual(candidates, valid)
        finite_invalid = model._play_slot_attention_residual(finite_candidates, valid)
        all_masked = model._play_slot_attention_residual(
            candidates, torch.zeros_like(valid)
        )
    assert torch.isfinite(nan_invalid).all()
    torch.testing.assert_close(nan_invalid, finite_invalid, rtol=0, atol=0)
    assert torch.count_nonzero(nan_invalid[~valid]) == 0
    assert torch.count_nonzero(all_masked) == 0
    assert torch.isfinite(all_masked).all()


def test_slot_attention_gradients_open_after_zero_output_head() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig

    torch.manual_seed(307)
    model = BalatroEntityNet(
        ModelConfig(
            d_model=32,
            n_layers=1,
            n_heads=4,
            d_ff=64,
            d_subset=16,
            num_value_bins=8,
            slot_attention_slots=4,
            slot_attention_iterations=2,
        )
    )
    candidates = torch.randn(2, 20, 16)
    valid = torch.ones(2, 20, dtype=torch.bool)

    residual = model._play_slot_attention_residual(candidates, valid)
    residual.sum().backward()
    assert model.play_slot_attention_out[-1].weight.grad is not None
    assert torch.count_nonzero(model.play_slot_attention_out[-1].weight.grad) > 0
    assert torch.isfinite(model.play_slot_attention_out[-1].weight.grad).all()

    model.zero_grad(set_to_none=True)
    with torch.no_grad():
        model.play_slot_attention_out[-1].weight.fill_(0.01)
        model.play_slot_attention_out[-1].bias.fill_(0.002)
    residual = model._play_slot_attention_residual(candidates, valid)
    weights = torch.linspace(-1.0, 1.0, residual.shape[1])
    (residual * weights).sum().backward()
    for name, parameter in model.named_parameters():
        if name.startswith("play_slot_attention_"):
            assert parameter.grad is not None, name
            assert torch.isfinite(parameter.grad).all(), name
            assert torch.count_nonzero(parameter.grad) > 0, name


def test_slot_attention_preserves_base_outputs_and_old_checkpoint_layout() -> None:
    from prnt.env import (
        ACTION_DIM,
        D_GLOBAL,
        D_PREVIEW,
        D_TOKEN,
        MAX_TOKENS,
        NUM_SUBSETS,
    )
    from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat

    common = dict(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        d_subset=16,
        num_value_bins=8,
    )
    torch.manual_seed(311)
    base = BalatroEntityNet(ModelConfig(**common)).eval()
    adapted = BalatroEntityNet(
        ModelConfig(**common, slot_attention_slots=4, slot_attention_iterations=2)
    ).eval()
    patched = load_state_dict_compat(adapted, base.state_dict())
    assert len(patched) == 29
    assert set(patched) == {
        name for name, _ in adapted.named_parameters()
        if name.startswith("play_slot_attention_")
    }

    g = torch.zeros(1, D_GLOBAL)
    valid = torch.zeros(1, MAX_TOKENS, dtype=torch.bool)
    valid[:, :10] = True
    kind = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    center = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    slot = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    feats = torch.randn(1, MAX_TOKENS, D_TOKEN)
    previews = torch.randn(1, NUM_SUBSETS, D_PREVIEW)
    mask = torch.ones(1, ACTION_DIM, dtype=torch.bool)
    with torch.inference_mode():
        expected = base(g, valid, kind, center, slot, feats, previews, mask, None)
        actual = adapted(g, valid, kind, center, slot, feats, previews, mask, None)
    torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
    torch.testing.assert_close(actual[6], expected[6], rtol=0, atol=0)


def _tiny_cross_layer_memory_model(*, memory_dim: int = 16):
    from prnt.model import BalatroEntityNet, ModelConfig

    return BalatroEntityNet(
        ModelConfig(
            d_model=32,
            n_layers=2,
            n_heads=4,
            d_ff=64,
            d_subset=16,
            num_value_bins=8,
            cross_layer_memory_dim=memory_dim,
        )
    )


def test_cross_layer_memory_default_off_layout_and_production_parameter_count() -> None:
    from prnt.env import D_GLOBAL, D_TOKEN, MAX_TOKENS
    from prnt.model import BalatroEntityNet, ModelConfig

    base = BalatroEntityNet(
        ModelConfig(
            d_model=32,
            n_layers=2,
            n_heads=4,
            d_ff=64,
            d_subset=16,
            num_value_bins=8,
        )
    )
    assert not any(
        name.startswith("cross_layer_memory_") for name, _ in base.named_parameters()
    )
    small = _tiny_cross_layer_memory_model(memory_dim=16)
    memory_params = [
        parameter
        for name, parameter in small.named_parameters()
        if name.startswith("cross_layer_memory_")
    ]
    assert len(memory_params) == 11
    assert sum(parameter.numel() for parameter in memory_params) == 2_928

    # Production width d_model=256, memory_dim=64, four slots.  Check the
    # exact additive capacity without depending on a GPU or a checkpoint file.
    d, m, slots = 256, 64, 4
    production_count = (
        slots * m
        + d * m
        + 3 * m * m
        + (2 * m * m + m)
        + 2 * m * m
        + (m * d + d)
    )
    assert production_count == 62_016

    with pytest.raises(ValueError, match="at least two Transformer blocks"):
        BalatroEntityNet(
            ModelConfig(
                d_model=32,
                n_layers=1,
                n_heads=4,
                d_ff=64,
                d_subset=16,
                num_value_bins=8,
                cross_layer_memory_dim=16,
            )
        )


def test_cross_layer_memory_is_exact_parent_identity_at_initialization() -> None:
    from prnt.env import ACTION_DIM, D_GLOBAL, D_PREVIEW, D_TOKEN, MAX_TOKENS, NUM_SUBSETS
    from prnt.model import BalatroEntityNet, ModelConfig

    torch.manual_seed(20261227)
    common = dict(
        d_model=32,
        n_layers=2,
        n_heads=4,
        d_ff=64,
        d_subset=16,
        num_value_bins=8,
    )
    base = BalatroEntityNet(ModelConfig(**common)).eval()
    adapted = BalatroEntityNet(
        ModelConfig(**common, cross_layer_memory_dim=16)
    ).eval()
    missing, unexpected = adapted.load_state_dict(base.state_dict(), strict=False)
    assert unexpected == []
    assert len(missing) == 11
    assert all(name.startswith("cross_layer_memory_") for name in missing)
    assert torch.count_nonzero(adapted.cross_layer_memory_read_out.weight) == 0
    assert torch.count_nonzero(adapted.cross_layer_memory_read_out.bias) == 0

    g = torch.zeros(1, D_GLOBAL)
    valid = torch.zeros(1, MAX_TOKENS, dtype=torch.bool)
    valid[:, :10] = True
    kind = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    kind[:, :10] = torch.arange(10) % 8
    center = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    slot = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    feats = torch.randn(1, MAX_TOKENS, D_TOKEN)
    previews = torch.randn(1, NUM_SUBSETS, D_PREVIEW)
    mask = torch.ones(1, ACTION_DIM, dtype=torch.bool)
    with torch.inference_mode():
        expected = base(g, valid, kind, center, slot, feats, previews, mask, None)
        actual = adapted(g, valid, kind, center, slot, feats, previews, mask, None)
    assert len(actual) == len(expected) == 7
    for got, reference in zip(actual, expected):
        assert torch.equal(got, reference)


def test_cross_layer_memory_masks_nan_and_retains_on_empty_batch() -> None:
    torch.manual_seed(81)
    model = _tiny_cross_layer_memory_model(memory_dim=16).eval()
    with torch.no_grad():
        model.cross_layer_memory_read_out.weight.fill_(0.01)
        model.cross_layer_memory_read_out.bias.fill_(0.002)
    x = torch.randn(2, 5, 32)
    valid = torch.tensor(
        [[True, True, True, False, False], [False, False, False, False, False]]
    )
    memory = model.cross_layer_memory_init.float().unsqueeze(0).repeat(2, 1, 1)
    clean_memory, clean_delta = model._cross_layer_memory_step(x, valid, memory)

    poisoned = x.clone()
    poisoned[~valid] = float("nan")
    with torch.inference_mode():
        poisoned_memory, poisoned_delta = model._cross_layer_memory_step(
            poisoned, valid, memory
        )
    assert torch.isfinite(poisoned_memory).all()
    assert torch.isfinite(poisoned_delta).all()
    assert torch.count_nonzero(poisoned_delta[~valid]) == 0
    assert torch.equal(poisoned_delta, clean_delta)
    assert torch.equal(poisoned_memory, clean_memory)
    assert torch.count_nonzero(poisoned_delta[1]) == 0
    assert torch.equal(poisoned_memory[1], memory[1])
    assert torch.count_nonzero(poisoned_delta[0, :3]) > 0


def test_cross_layer_memory_gradients_and_optimizer_placement() -> None:
    torch.manual_seed(7331)
    model = _tiny_cross_layer_memory_model(memory_dim=16).train()
    with torch.no_grad():
        model.cross_layer_memory_read_out.weight.fill_(0.01)
        model.cross_layer_memory_read_out.bias.fill_(0.002)
    memory_parameters = []
    for name, parameter in model.named_parameters():
        enabled = name.startswith("cross_layer_memory_")
        parameter.requires_grad_(enabled)
        if enabled:
            memory_parameters.append(parameter)
    assert len(memory_parameters) == 11

    muon, adam = build_muon_adamw_optimizers(model)
    assert not any(
        parameter.requires_grad
        for group in muon.param_groups
        for parameter in group["params"]
    )
    assert len(adam.param_groups[0]["params"]) == 11

    x = torch.randn(2, 5, 32)
    valid = torch.tensor(
        [[True, True, True, False, False], [True, True, False, False, False]]
    )
    memory = model.cross_layer_memory_init.float().unsqueeze(0).repeat(2, 1, 1)
    new_memory, delta = model._cross_layer_memory_step(x, valid, memory)
    (delta.square().sum() + new_memory.square().sum()).backward()
    for parameter in memory_parameters:
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert torch.count_nonzero(parameter.grad) > 0


def test_mixture_of_depths_disabled_by_default_zero_init_and_adam_only() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig

    common = dict(
        d_model=32,
        n_layers=2,
        n_heads=4,
        d_ff=64,
        d_subset=16,
        num_value_bins=8,
    )
    default = BalatroEntityNet(ModelConfig(**common))
    assert not any(name.startswith("mod_routers.") for name in default.state_dict())

    adapted = BalatroEntityNet(
        ModelConfig(**common, mixture_of_depths=True, mod_capacity=0.25)
    )
    routers = [
        (name, parameter)
        for name, parameter in adapted.named_parameters()
        if name.startswith("mod_routers.")
    ]
    assert len(routers) == 2
    assert sum(parameter.numel() for _, parameter in routers) == 64
    assert all(torch.count_nonzero(parameter) == 0 for _, parameter in routers)

    for _, parameter in adapted.named_parameters():
        parameter.requires_grad_(False)
    for _, parameter in routers:
        parameter.requires_grad_(True)
    muon, adam = build_muon_adamw_optimizers(adapted)
    assert not any(
        parameter.requires_grad
        for group in muon.param_groups
        for parameter in group["params"]
    )
    assert len(adam.param_groups[0]["params"]) == 2


def test_mixture_of_depths_preserves_all_model_outputs_at_initialization() -> None:
    from prnt.env import ACTION_DIM, D_GLOBAL, D_PREVIEW, D_TOKEN, MAX_TOKENS, NUM_SUBSETS
    from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat

    torch.manual_seed(20261227)
    common = dict(
        d_model=32,
        n_layers=2,
        n_heads=4,
        d_ff=64,
        d_subset=16,
        num_value_bins=8,
    )
    base = BalatroEntityNet(ModelConfig(**common)).eval()
    adapted = BalatroEntityNet(
        ModelConfig(**common, mixture_of_depths=True, mod_capacity=0.25)
    ).eval()
    patched = load_state_dict_compat(adapted, base.state_dict())
    assert len(patched) == 2
    assert all(name.startswith("mod_routers.") for name in patched)

    g = torch.zeros(2, D_GLOBAL)
    g[:, 1] = 1.0
    valid = torch.zeros(2, MAX_TOKENS, dtype=torch.bool)
    valid[:, :10] = True
    kind = torch.zeros(2, MAX_TOKENS, dtype=torch.long)
    center = torch.zeros(2, MAX_TOKENS, dtype=torch.long)
    slot = torch.zeros(2, MAX_TOKENS, dtype=torch.long)
    feats = torch.randn(2, MAX_TOKENS, D_TOKEN)
    previews = torch.randn(2, NUM_SUBSETS, D_PREVIEW)
    mask = torch.ones(2, ACTION_DIM, dtype=torch.bool)
    with torch.inference_mode():
        expected = base(g, valid, kind, center, slot, feats, previews, mask, None)
        actual = adapted(g, valid, kind, center, slot, feats, previews, mask, None)
    for expected_output, actual_output in zip(expected, actual, strict=True):
        assert torch.equal(actual_output, expected_output)


def test_mixture_of_depths_capacity_max_skips_and_invalid_nan_mask() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig

    model = BalatroEntityNet(
        ModelConfig(
            d_model=32,
            n_layers=2,
            n_heads=4,
            d_ff=64,
            d_subset=16,
            num_value_bins=8,
            mixture_of_depths=True,
            mod_capacity=0.25,
            mod_max_skips=1,
        )
    ).eval()
    with torch.no_grad():
        model.mod_routers[0].weight.zero_()
        model.mod_routers[0].weight[0, 0] = 1.0
        model.mod_routers[1].weight.zero_()
        model.mod_routers[1].weight[0, 0] = 1.0

    x = torch.zeros(2, 8, 32)
    x[0, 0, 0] = 0.5
    x[0, 1, 0] = 0.4
    x[0, 2, 0] = 0.3
    x[0, 3, 0] = 0.2
    x[0, 4, 0] = -0.1
    x[0, 5, 0] = 0.0
    x[0, 6:, :] = float("nan")
    x[1, 0, 0] = 0.5
    x[1, 1, 0] = 0.0
    valid = torch.zeros(2, 8, dtype=torch.bool)
    valid[0, :6] = True
    valid[1, :4] = True
    counts0 = torch.zeros_like(valid, dtype=torch.long)
    phase_route = torch.tensor([1, -1], dtype=torch.long)

    gate0, hard0 = model._mixture_of_depths_gate(
        0, x, valid, counts0, phase_route
    )
    assert torch.isfinite(gate0).all()
    assert torch.equal(hard0[0], torch.tensor([True, True, False, False, False, False, False, False]))
    assert torch.count_nonzero(hard0[1]) == 0
    torch.testing.assert_close(gate0[0, :2], torch.ones(2), rtol=0, atol=0)
    assert torch.count_nonzero(gate0[0, 2:]) == 0
    assert torch.count_nonzero(gate0[1]) == 0

    counts1 = counts0 + hard0.long()
    _, hard1 = model._mixture_of_depths_gate(
        1, x, valid, counts1, phase_route
    )
    assert torch.equal(hard1[0], torch.tensor([False, False, True, True, False, False, False, False]))
    assert torch.count_nonzero(hard1[1]) == 0

    empty_valid = torch.zeros_like(valid)
    with torch.no_grad():
        model.mod_routers[0].weight.zero_()
    gate_zero, hard_zero = model._mixture_of_depths_gate(
        0, torch.full_like(x, float("nan")), empty_valid, counts0
    )
    assert torch.isfinite(gate_zero).all()
    assert torch.count_nonzero(gate_zero) == 0
    assert torch.count_nonzero(hard_zero) == 0


def test_mixture_of_depths_straight_through_router_gradients_are_nonzero() -> None:
    from prnt.env import ACTION_DIM, D_GLOBAL, D_PREVIEW, D_TOKEN, MAX_TOKENS, NUM_SUBSETS
    from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat

    torch.manual_seed(404)
    common = dict(
        d_model=32,
        n_layers=3,
        n_heads=4,
        d_ff=64,
        d_subset=16,
        num_value_bins=8,
    )
    base = BalatroEntityNet(ModelConfig(**common))
    model = BalatroEntityNet(
        ModelConfig(
            **common,
            mixture_of_depths=True,
            mod_capacity=0.25,
            mod_max_skips=1,
        )
    )
    load_state_dict_compat(model, base.state_dict())
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith("mod_routers."))

    g = torch.zeros(1, D_GLOBAL)
    g[:, 1] = 1.0
    valid = torch.zeros(1, MAX_TOKENS, dtype=torch.bool)
    valid[:, :10] = True
    kind = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    center = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    slot = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    feats = torch.randn(1, MAX_TOKENS, D_TOKEN)
    previews = torch.randn(1, NUM_SUBSETS, D_PREVIEW)
    mask = torch.ones(1, ACTION_DIM, dtype=torch.bool)
    output = model(g, valid, kind, center, slot, feats, previews, mask, None)
    weights = torch.sin(torch.arange(ACTION_DIM, dtype=output[0].dtype) * 0.031)
    (output[0] * weights).sum().backward()
    for router in model.mod_routers:
        assert router.weight.grad is not None
        assert torch.isfinite(router.weight.grad).all()
        assert torch.count_nonzero(router.weight.grad) > 0


def test_mixture_of_depths_active_router_changes_output_finitely() -> None:
    from prnt.env import ACTION_DIM, D_GLOBAL, D_PREVIEW, D_TOKEN, MAX_TOKENS, NUM_SUBSETS
    from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat

    torch.manual_seed(20261227)
    common = dict(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        d_subset=16,
        num_value_bins=8,
    )
    base = BalatroEntityNet(ModelConfig(**common)).eval()
    adapted = BalatroEntityNet(
        ModelConfig(
            **common,
            mixture_of_depths=True,
            mod_capacity=0.25,
            mod_max_skips=1,
        )
    ).eval()
    load_state_dict_compat(adapted, base.state_dict())
    with torch.no_grad():
        adapted.mod_routers[0].weight.fill_(0.02)

    g = torch.zeros(1, D_GLOBAL)
    g[:, 1] = 1.0
    valid = torch.zeros(1, MAX_TOKENS, dtype=torch.bool)
    valid[:, :10] = True
    kind = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    center = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    slot = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    feats = torch.randn(1, MAX_TOKENS, D_TOKEN)
    previews = torch.randn(1, NUM_SUBSETS, D_PREVIEW)
    mask = torch.ones(1, ACTION_DIM, dtype=torch.bool)
    with torch.inference_mode():
        expected = base(g, valid, kind, center, slot, feats, previews, mask, None)
        actual = adapted(g, valid, kind, center, slot, feats, previews, mask, None)
    assert torch.isfinite(actual[0]).all()
    assert torch.count_nonzero(actual[0] - expected[0]) > 0


def test_causal_subset_energy_disabled_layout_budget_and_adam_only() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig

    common = dict(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        d_subset=64,
        num_value_bins=8,
    )
    base = BalatroEntityNet(ModelConfig(**common))
    adapted = BalatroEntityNet(
        ModelConfig(**common, causal_subset_energy_dim=32)
    )
    base_names = {name for name, _ in base.named_parameters()}
    new_names = [
        name
        for name, _ in adapted.named_parameters()
        if name not in base_names
    ]
    assert len(new_names) == 8
    assert all(name.startswith("play_causal_subset_energy_") for name in new_names)
    delta = sum(
        parameter.numel()
        for name, parameter in adapted.named_parameters()
        if name.startswith("play_causal_subset_energy_")
    )
    assert delta == 14_593

    for _, parameter in adapted.named_parameters():
        parameter.requires_grad_(False)
    for name in new_names:
        adapted.get_parameter(name).requires_grad_(True)
    muon, adam = build_muon_adamw_optimizers(adapted)
    assert not any(
        parameter.requires_grad
        for group in muon.param_groups
        for parameter in group["params"]
    )
    assert sum(len(group["params"]) for group in adam.param_groups) == 8


def test_causal_subset_energy_zero_init_preserves_all_parent_outputs() -> None:
    from prnt.env import ACTION_DIM, D_GLOBAL, D_PREVIEW, D_TOKEN, MAX_TOKENS, NUM_SUBSETS
    from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat

    torch.manual_seed(20261227)
    common = dict(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        d_subset=16,
        num_value_bins=8,
    )
    base = BalatroEntityNet(ModelConfig(**common)).eval()
    adapted = BalatroEntityNet(
        ModelConfig(**common, causal_subset_energy_dim=8)
    ).eval()
    patched = load_state_dict_compat(adapted, base.state_dict())
    assert len(patched) == 8
    assert all(
        name.startswith("play_causal_subset_energy_") for name in patched
    )
    assert torch.count_nonzero(
        adapted.play_causal_subset_energy_mlp[-1].weight
    ) == 0
    assert torch.count_nonzero(
        adapted.play_causal_subset_energy_mlp[-1].bias
    ) == 0

    g = torch.zeros(2, D_GLOBAL)
    g[:, 1] = 1.0
    valid = torch.zeros(2, MAX_TOKENS, dtype=torch.bool)
    valid[:, :10] = True
    kind = torch.zeros(2, MAX_TOKENS, dtype=torch.long)
    center = torch.zeros(2, MAX_TOKENS, dtype=torch.long)
    slot = torch.zeros(2, MAX_TOKENS, dtype=torch.long)
    feats = torch.randn(2, MAX_TOKENS, D_TOKEN)
    previews = torch.randn(2, NUM_SUBSETS, D_PREVIEW)
    mask = torch.ones(2, ACTION_DIM, dtype=torch.bool)
    with torch.inference_mode():
        expected = base(g, valid, kind, center, slot, feats, previews, mask, None)
        actual = adapted(
            g, valid, kind, center, slot, feats, previews, mask, None
        )
    for expected_output, actual_output in zip(expected, actual, strict=True):
        assert torch.equal(actual_output, expected_output)


def test_causal_subset_energy_mask_nan_and_empty_are_zero_finite() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig

    model = BalatroEntityNet(
        ModelConfig(
            d_model=32,
            n_layers=1,
            n_heads=4,
            d_ff=64,
            d_subset=16,
            num_value_bins=8,
            causal_subset_energy_dim=8,
        )
    ).eval()
    sub_mem = model.subset_mem.bool()
    target_01 = int(
        torch.where(sub_mem[:, 0] & sub_mem[:, 1])[0][0].item()
    )
    valid = torch.zeros(1, 10, dtype=torch.bool)
    valid[0, 0] = True
    action_valid = torch.zeros(1, 637, dtype=torch.bool)
    action_valid[0, target_01] = True
    context = torch.randn(1, 16)

    hand_a = torch.randn(1, 10, 16)
    hand_a[0, 1] = float("nan")
    hand_b = hand_a.clone()
    hand_b[0, 1] = 123.0
    with torch.no_grad():
        model.play_causal_subset_energy_mlp[-1].weight.fill_(0.01)
        model.play_causal_subset_energy_mlp[-1].bias.fill_(0.25)
        out_a = model._play_causal_subset_energy_residual(
            hand_a, context, sub_mem, valid, action_valid
        )
        out_b = model._play_causal_subset_energy_residual(
            hand_b, context, sub_mem, valid, action_valid
        )
    assert torch.isfinite(out_a).all()
    torch.testing.assert_close(out_a, out_b, rtol=0, atol=0)

    empty_valid = torch.zeros_like(valid)
    with torch.no_grad():
        empty = model._play_causal_subset_energy_residual(
            torch.full_like(hand_a, float("nan")),
            torch.full_like(context, float("nan")),
            sub_mem,
            empty_valid,
            torch.ones_like(action_valid),
        )
    assert torch.isfinite(empty).all()
    assert torch.count_nonzero(empty) == 0


def test_causal_subset_energy_prefix_changes_later_marginal_score() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig

    torch.manual_seed(73)
    model = BalatroEntityNet(
        ModelConfig(
            d_model=32,
            n_layers=1,
            n_heads=4,
            d_ff=64,
            d_subset=16,
            num_value_bins=8,
            causal_subset_energy_dim=8,
        )
    ).eval()
    sub_mem = model.subset_mem.bool()
    target_1 = int(
        torch.where(sub_mem[:, 1] & (sub_mem.sum(dim=1) == 1))[0][0].item()
    )
    target_01 = int(
        torch.where(sub_mem[:, 0] & sub_mem[:, 1])[0][0].item()
    )
    valid = torch.ones(1, 10, dtype=torch.bool)
    action_valid = torch.zeros(1, 637, dtype=torch.bool)
    action_valid[0, target_1] = True
    action_valid[0, target_01] = True
    context = torch.zeros(1, 16)

    # Make energy depend only on the GRU prefix state, not additively on the
    # current card input or context.  A card before slot 1 can then affect
    # slot 1's energy only when it was selected into that candidate's prefix.
    first = model.play_causal_subset_energy_mlp[0]
    with torch.no_grad():
        first.weight.zero_()
        first.bias.zero_()
        first.weight[:, 16:24] = torch.eye(8)
        model.play_causal_subset_energy_mlp[-1].weight.fill_(0.01)
        model.play_causal_subset_energy_mlp[-1].bias.zero_()

    hand_a = torch.randn(1, 10, 16)
    hand_b = hand_a.clone()
    hand_b[0, 0, 0] += 2.0
    with torch.no_grad():
        out_a = model._play_causal_subset_energy_residual(
            hand_a, context, sub_mem, valid, action_valid
        )
        out_b = model._play_causal_subset_energy_residual(
            hand_b, context, sub_mem, valid, action_valid
        )
    torch.testing.assert_close(
        out_a[0, target_1], out_b[0, target_1], rtol=0, atol=0
    )
    assert out_a[0, target_01] != out_b[0, target_01]


def test_causal_subset_energy_all_new_tensors_receive_finite_gradients() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig

    torch.manual_seed(91)
    model = BalatroEntityNet(
        ModelConfig(
            d_model=32,
            n_layers=1,
            n_heads=4,
            d_ff=64,
            d_subset=16,
            num_value_bins=8,
            causal_subset_energy_dim=8,
        )
    )
    for _, parameter in model.named_parameters():
        parameter.requires_grad_(False)
    for name, parameter in model.named_parameters():
        if name.startswith("play_causal_subset_energy_"):
            parameter.requires_grad_(True)
    with torch.no_grad():
        model.play_causal_subset_energy_mlp[-1].weight.fill_(0.01)
        model.play_causal_subset_energy_mlp[-1].bias.fill_(0.002)
    hand = torch.randn(2, 10, 16)
    context = torch.randn(2, 16)
    valid = torch.ones(2, 10, dtype=torch.bool)
    action_valid = torch.ones(2, 637, dtype=torch.bool)
    residual = model._play_causal_subset_energy_residual(
        hand, context, model.subset_mem, valid, action_valid
    )
    (residual * torch.linspace(-1.0, 1.0, 637).view(1, 637)).sum().backward()
    new_parameters = [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if name.startswith("play_causal_subset_energy_")
    ]
    assert len(new_parameters) == 8
    for name, parameter in new_parameters:
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
        assert torch.count_nonzero(parameter.grad) > 0, name


def test_task_hypernetwork_is_disabled_by_default_and_adamw_only() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat
    from prnt.ppo import build_muon_adamw_optimizers
    from prnt.train import _ZERO_INIT_NUMERIC_UPGRADES

    common = dict(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        d_subset=16,
        num_value_bins=8,
    )
    torch.manual_seed(501)
    base = BalatroEntityNet(ModelConfig(**common))
    adapted = BalatroEntityNet(
        ModelConfig(**common, task_hypernetwork_dim=16)
    )

    assert not any(key.startswith("task_hypernetwork_") for key in base.state_dict())
    load_state_dict_compat(adapted, base.state_dict())
    assert torch.count_nonzero(adapted.task_hypernetwork_value_gen.weight) == 0
    assert torch.count_nonzero(adapted.task_hypernetwork_value_gen.bias) == 0

    # d=32, ds=16, H=16, task=32:
    # encoder 40*32+32 + hidden_gen 32*272+272 + value_gen 32*16+16.
    assert sum(
        p.numel()
        for name, p in adapted.named_parameters()
        if name.startswith("task_hypernetwork_")
    ) == 10816

    muon, adamw = build_muon_adamw_optimizers(adapted)
    prefix_ids = {
        id(p)
        for name, p in adapted.named_parameters()
        if name.startswith("task_hypernetwork_")
    }
    muon_ids = {id(p) for group in muon.param_groups for p in group["params"]}
    adamw_ids = {id(p) for group in adamw.param_groups for p in group["params"]}
    assert prefix_ids <= adamw_ids
    assert prefix_ids.isdisjoint(muon_ids)
    assert "task_hypernetwork_dim" in _ZERO_INIT_NUMERIC_UPGRADES


def test_task_hypernetwork_preserves_all_parent_outputs() -> None:
    from prnt.env import ACTION_DIM, D_GLOBAL, D_PREVIEW, D_TOKEN, MAX_TOKENS, NUM_SUBSETS
    from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat

    common = dict(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        d_subset=16,
        num_value_bins=8,
    )
    torch.manual_seed(502)
    base = BalatroEntityNet(ModelConfig(**common)).eval()
    adapted = BalatroEntityNet(
        ModelConfig(**common, task_hypernetwork_dim=16)
    ).eval()
    load_state_dict_compat(adapted, base.state_dict())

    g = torch.zeros(1, D_GLOBAL)
    g[:, 1] = 1.0
    g[:, 8] = 0.75
    g[:, 13] = 1.0
    g[:, 14] = 0.6
    g[:, 16] = 0.4
    g[:, 17] = 0.3
    g[:, 18] = 0.5
    g[:, 19] = 0.25
    g[:, 28] = 0.8
    g[:, 46] = 7.0 / 30.0
    valid = torch.zeros(1, MAX_TOKENS, dtype=torch.bool)
    valid[:, :10] = True
    kind = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    center = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    slot = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    feats = torch.randn(1, MAX_TOKENS, D_TOKEN) * 0.1
    previews = torch.randn(1, NUM_SUBSETS, D_PREVIEW)
    mask = torch.ones(1, ACTION_DIM, dtype=torch.bool)
    with torch.inference_mode():
        expected = base(g, valid, kind, center, slot, feats, previews, mask, None)
        actual = adapted(g, valid, kind, center, slot, feats, previews, mask, None)
    assert all(torch.equal(a, e) for a, e in zip(actual, expected, strict=True))


def test_task_hypernetwork_uses_only_public_task_fields_and_sanitizes_nan() -> None:
    from prnt.env import D_GLOBAL
    from prnt.model import BalatroEntityNet, ModelConfig

    model = BalatroEntityNet(
        ModelConfig(
            d_model=32,
            n_layers=1,
            n_heads=4,
            d_ff=64,
            d_subset=16,
            num_value_bins=8,
            task_hypernetwork_dim=16,
        )
    ).eval()
    with torch.no_grad():
        model.boss_emb.weight.zero_()
        model.boss_emb.weight[7].fill_(0.125)

    g = torch.zeros(2, D_GLOBAL)
    g[0, 8] = 0.75
    g[0, 12] = 1.0  # big blind -> scalar 0.5
    g[0, 14] = 0.6
    g[0, 16] = 0.4
    g[0, 17] = 0.3
    g[0, 18] = 0.5
    g[0, 19] = 0.25
    g[0, 28] = 0.8
    g[0, 46] = 7.0 / 30.0
    g[1] = float("nan")
    features = model._task_hypernetwork_features(g)
    assert features.shape == (2, 40)
    assert torch.isfinite(features).all()
    assert torch.equal(features[0, :32], torch.full((32,), 0.125))
    torch.testing.assert_close(
        features[0, 32:],
        torch.tensor([0.75, 0.5, 0.6, 0.4, 0.3, 0.5, 0.25, 0.8]),
        rtol=0,
        atol=0,
    )
    assert torch.equal(features[1], torch.zeros(40))


def test_task_hypernetwork_shapes_task_conditioning_and_strict_mask() -> None:
    from prnt.env import D_GLOBAL
    from prnt.model import BalatroEntityNet, ModelConfig

    torch.manual_seed(503)
    model = BalatroEntityNet(
        ModelConfig(
            d_model=32,
            n_layers=1,
            n_heads=4,
            d_ff=64,
            d_subset=16,
            num_value_bins=8,
            task_hypernetwork_dim=16,
        )
    ).eval()
    g = torch.zeros(2, D_GLOBAL)
    g[0, 8] = 0.25
    g[0, 11] = 1.0
    g[0, 18] = 0.8
    g[0, 28] = 0.1
    g[1, 8] = 1.0
    g[1, 13] = 1.0
    g[1, 16] = 0.9
    g[1, 18] = 0.2
    g[1, 28] = 1.5
    weights, bias, value = model._task_hypernetwork_outputs(g)
    assert weights.shape == (2, 16, 16)
    assert bias.shape == (2, 16)
    assert value.shape == (2, 16)
    assert torch.isfinite(weights).all()
    assert torch.isfinite(bias).all()
    assert torch.count_nonzero(value) == 0

    play_h = torch.randn(2, 637, 16)
    valid = torch.zeros(2, 637, dtype=torch.bool)
    valid[0, :17] = True
    valid[1, :5] = True
    zero_initial = model._task_hypernetwork_residual(play_h, valid, g)
    assert torch.equal(zero_initial, torch.zeros_like(zero_initial))

    with torch.no_grad():
        model.task_hypernetwork_value_gen.weight.fill_(0.03)
        model.task_hypernetwork_value_gen.bias.fill_(0.2)
        poisoned = play_h.clone()
        poisoned[~valid] = float("nan")
    residual = model._task_hypernetwork_residual(poisoned, valid, g)
    assert torch.isfinite(residual).all()
    assert torch.count_nonzero(residual[~valid]) == 0
    assert not torch.equal(residual[0, :17], residual[1, :5])

    empty_valid = torch.zeros_like(valid)
    empty = model._task_hypernetwork_residual(poisoned, empty_valid, g)
    assert torch.equal(empty, torch.zeros_like(empty))


def test_task_hypernetwork_gradients_open_after_zero_output_and_preserve_future() -> None:
    from prnt.env import D_GLOBAL
    from prnt.model import BalatroEntityNet, ModelConfig

    torch.manual_seed(504)
    model = BalatroEntityNet(
        ModelConfig(
            d_model=32,
            n_layers=1,
            n_heads=4,
            d_ff=64,
            d_subset=16,
            num_value_bins=8,
            task_hypernetwork_dim=16,
        )
    )
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith("task_hypernetwork_"))

    g = torch.zeros(2, D_GLOBAL)
    g[0, 8] = 0.25
    g[0, 11] = 1.0
    g[0, 18] = 0.8
    g[1, 8] = 1.0
    g[1, 13] = 1.0
    g[1, 16] = 0.9
    play_h = torch.randn(2, 637, 16, requires_grad=True)
    valid = torch.zeros(2, 637, dtype=torch.bool)
    valid[:, :13] = True

    first = model._task_hypernetwork_residual(play_h, valid, g)
    first[valid].sum().backward()
    assert model.task_hypernetwork_value_gen.weight.grad is not None
    assert torch.count_nonzero(model.task_hypernetwork_value_gen.weight.grad) > 0
    assert torch.count_nonzero(model.task_hypernetwork_value_gen.bias.grad) > 0

    model.zero_grad(set_to_none=True)
    play_h.grad = None
    with torch.no_grad():
        model.task_hypernetwork_value_gen.weight.fill_(0.03)
        model.task_hypernetwork_value_gen.bias.fill_(0.2)
    second = model._task_hypernetwork_residual(play_h, valid, g)
    second[valid].sum().backward()
    for parameter in model.task_hypernetwork_task_encoder.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert torch.count_nonzero(parameter.grad) > 0
    for parameter in model.task_hypernetwork_hidden_gen.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert torch.count_nonzero(parameter.grad) > 0
    for parameter in model.task_hypernetwork_value_gen.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert torch.count_nonzero(parameter.grad) > 0

def test_hyper_connection_disabled_zero_init_and_adam_only() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig

    common = dict(
        d_model=32,
        n_layers=2,
        n_heads=4,
        d_ff=64,
        d_subset=16,
        num_value_bins=8,
    )
    default = BalatroEntityNet(ModelConfig(**common))
    assert not any(
        name.startswith("hyper_connection_") for name in default.state_dict()
    )

    adapted = BalatroEntityNet(
        ModelConfig(**common, hyper_connection_streams=4)
    )
    hc_parameters = [
        (name, parameter)
        for name, parameter in adapted.named_parameters()
        if name.startswith("hyper_connection_")
    ]
    assert {name for name, _ in hc_parameters} == {
        "hyper_connection_side_mix_raw",
        "hyper_connection_input_mix_raw",
        "hyper_connection_inject_raw",
        "hyper_connection_output_mix_raw",
    }
    assert sum(parameter.numel() for _, parameter in hc_parameters) == 14
    assert all(
        torch.count_nonzero(parameter) == 0
        for _, parameter in hc_parameters
    )

    for _, parameter in adapted.named_parameters():
        parameter.requires_grad_(False)
    for _, parameter in hc_parameters:
        parameter.requires_grad_(True)
    muon, adam = build_muon_adamw_optimizers(adapted)
    assert not any(
        parameter.requires_grad
        for group in muon.param_groups
        for parameter in group["params"]
    )
    assert len(adam.param_groups[0]["params"]) == 4

    with pytest.raises(ValueError, match="at least two"):
        BalatroEntityNet(
            ModelConfig(
                d_model=32,
                n_layers=1,
                n_heads=4,
                d_ff=64,
                d_subset=16,
                num_value_bins=8,
                hyper_connection_streams=4,
            )
        )


def test_hyper_connection_stream_mix_is_identity_and_mass_preserving() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig

    model = BalatroEntityNet(
        ModelConfig(
            d_model=32,
            n_layers=2,
            n_heads=4,
            d_ff=64,
            d_subset=16,
            num_value_bins=8,
            hyper_connection_streams=4,
        )
    ).eval()
    main = torch.randn(2, 5, 32)
    empty_sides = torch.zeros(2, 5, 3, 32)
    assert torch.equal(
        model._hyper_connection_block_input(0, main, empty_sides), main
    )
    assert torch.equal(model._hyper_connection_output(main, empty_sides), main)
    updated = model._hyper_connection_stream_update(
        0, main, main + 0.25, empty_sides
    )
    assert torch.equal(updated, empty_sides)

    with torch.no_grad():
        model.hyper_connection_side_mix_raw.fill_(0.7)
        model.hyper_connection_input_mix_raw.fill_(0.2)
        model.hyper_connection_output_mix_raw.fill_(0.2)
    sides = torch.randn(2, 5, 3, 32)
    mixed = model._hyper_connection_stream_update(0, main, main, sides)
    torch.testing.assert_close(
        mixed.sum(dim=2), sides.sum(dim=2), rtol=1e-6, atol=1e-6
    )
    assert not torch.allclose(mixed[:, :, 0], mixed[:, :, 1])
    assert not torch.equal(
        model._hyper_connection_block_input(1, main, sides), main
    )
    assert not torch.equal(model._hyper_connection_output(main, sides), main)


def test_hyper_connection_preserves_all_model_outputs_at_initialization() -> None:
    from prnt.env import ACTION_DIM, D_GLOBAL, D_PREVIEW, D_TOKEN, MAX_TOKENS, NUM_SUBSETS
    from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat

    torch.manual_seed(20261227)
    common = dict(
        d_model=32,
        n_layers=2,
        n_heads=4,
        d_ff=64,
        d_subset=16,
        num_value_bins=8,
    )
    base = BalatroEntityNet(ModelConfig(**common)).eval()
    adapted = BalatroEntityNet(
        ModelConfig(**common, hyper_connection_streams=4)
    ).eval()
    patched = load_state_dict_compat(adapted, base.state_dict())
    assert len(patched) == 4
    assert all(name.startswith("hyper_connection_") for name in patched)

    g = torch.zeros(2, D_GLOBAL)
    g[:, 1] = 1.0
    valid = torch.zeros(2, MAX_TOKENS, dtype=torch.bool)
    valid[:, :10] = True
    kind = torch.zeros(2, MAX_TOKENS, dtype=torch.long)
    center = torch.zeros(2, MAX_TOKENS, dtype=torch.long)
    slot = torch.zeros(2, MAX_TOKENS, dtype=torch.long)
    feats = torch.randn(2, MAX_TOKENS, D_TOKEN)
    previews = torch.randn(2, NUM_SUBSETS, D_PREVIEW)
    mask = torch.ones(2, ACTION_DIM, dtype=torch.bool)
    with torch.inference_mode():
        expected = base(g, valid, kind, center, slot, feats, previews, mask, None)
        actual = adapted(g, valid, kind, center, slot, feats, previews, mask, None)
    for expected_output, actual_output in zip(expected, actual, strict=True):
        assert torch.equal(actual_output, expected_output)


def test_hyper_connection_active_streams_receive_gradients() -> None:
    from prnt.env import ACTION_DIM, D_GLOBAL, D_PREVIEW, D_TOKEN, MAX_TOKENS, NUM_SUBSETS
    from prnt.model import BalatroEntityNet, ModelConfig

    torch.manual_seed(20261228)
    model = BalatroEntityNet(
        ModelConfig(
            d_model=32,
            n_layers=2,
            n_heads=4,
            d_ff=64,
            d_subset=16,
            num_value_bins=8,
            hyper_connection_streams=4,
        )
    ).train()
    with torch.no_grad():
        model.hyper_connection_side_mix_raw.fill_(0.2)
        model.hyper_connection_input_mix_raw.fill_(0.2)
        model.hyper_connection_inject_raw.fill_(0.2)
        model.hyper_connection_output_mix_raw.fill_(0.2)
    hc_parameters = []
    for name, parameter in model.named_parameters():
        enabled = name.startswith("hyper_connection_")
        parameter.requires_grad_(enabled)
        if enabled:
            hc_parameters.append((name, parameter))

    g = torch.zeros(2, D_GLOBAL)
    g[:, 1] = 1.0
    valid = torch.zeros(2, MAX_TOKENS, dtype=torch.bool)
    valid[:, :10] = True
    kind = torch.zeros(2, MAX_TOKENS, dtype=torch.long)
    center = torch.zeros(2, MAX_TOKENS, dtype=torch.long)
    slot = torch.zeros(2, MAX_TOKENS, dtype=torch.long)
    feats = torch.randn(2, MAX_TOKENS, D_TOKEN)
    previews = torch.randn(2, NUM_SUBSETS, D_PREVIEW)
    mask = torch.ones(2, ACTION_DIM, dtype=torch.bool)
    outputs = model(g, valid, kind, center, slot, feats, previews, mask, None)
    loss = sum(output.square().sum() for output in outputs)
    loss.backward()
    for name, parameter in hc_parameters:
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
        assert torch.count_nonzero(parameter.grad) > 0, name

def test_trunk_soft_moe_default_off_budget_and_adam_only() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig
    from prnt.train import _zero_init_resume_upgrades

    common = dict(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        d_subset=16,
        num_value_bins=8,
    )
    disabled = BalatroEntityNet(ModelConfig(**common))
    assert not any("trunk_soft_moe_" in name for name in disabled.state_dict())

    torch.manual_seed(601)
    model = BalatroEntityNet(ModelConfig(**common, trunk_soft_moe_dim=8))
    new_names = [
        name
        for name, _ in model.named_parameters()
        if name.startswith("trunk_soft_moe_")
    ]
    # phi.weight + 4*(down.weight,down.bias) + 4*(up.weight,up.bias).
    assert len(new_names) == 17
    # phi: 32*4; four 32->8 down layers; four 8->32 up layers.
    assert sum(model.get_parameter(name).numel() for name in new_names) == 2_336
    for expert in range(model.trunk_soft_moe_experts):
        assert torch.count_nonzero(
            model.trunk_soft_moe_up[expert].weight
        ) == 0
        assert torch.count_nonzero(model.trunk_soft_moe_up[expert].bias) == 0

    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith("trunk_soft_moe_"))
    muon, adam = build_muon_adamw_optimizers(model)
    assert not any(
        parameter.requires_grad
        for group in muon.param_groups
        for parameter in group["params"]
    )
    assert len(adam.param_groups[0]["params"]) == 17

    saved = {"trunk_soft_moe_dim": 0}
    current = ModelConfig(**common, trunk_soft_moe_dim=8)
    mismatch = {"trunk_soft_moe_dim": (0, 8)}
    upgraded = _zero_init_resume_upgrades(saved, current, mismatch)
    assert upgraded == {"trunk_soft_moe_dim": (0, 8)}
    assert mismatch == {}


def test_trunk_soft_moe_zero_init_preserves_all_parent_outputs() -> None:
    from prnt.env import (
        ACTION_DIM,
        D_GLOBAL,
        D_PREVIEW,
        D_TOKEN,
        MAX_TOKENS,
        NUM_SUBSETS,
    )
    from prnt.model import BalatroEntityNet, ModelConfig

    torch.manual_seed(602)
    common = dict(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        d_subset=16,
        num_value_bins=8,
        value_min=-0.5,
        value_max=9.0,
    )
    base = BalatroEntityNet(ModelConfig(**common)).eval()
    torch.manual_seed(603)
    adapted = BalatroEntityNet(
        ModelConfig(**common, trunk_soft_moe_dim=8)
    ).eval()
    missing, unexpected = adapted.load_state_dict(base.state_dict(), strict=False)
    assert unexpected == []
    assert len(missing) == 17
    assert all(name.startswith("trunk_soft_moe_") for name in missing)

    b = 2
    g = torch.zeros(b, D_GLOBAL)
    g[:, 0] = 1.0
    g[:, 8] = 0.5
    valid = torch.zeros(b, MAX_TOKENS, dtype=torch.bool)
    valid[:, :10] = True
    valid[1, 7:10] = False
    kind = torch.zeros(b, MAX_TOKENS, dtype=torch.long)
    center = torch.zeros(b, MAX_TOKENS, dtype=torch.long)
    slot = torch.zeros(b, MAX_TOKENS, dtype=torch.long)
    feats = torch.randn(b, MAX_TOKENS, D_TOKEN) * 0.1
    previews = torch.randn(b, NUM_SUBSETS, D_PREVIEW) * 0.1
    mask = torch.ones(b, ACTION_DIM, dtype=torch.bool)
    mask[0, 50] = False
    with torch.inference_mode():
        expected = base(g, valid, kind, center, slot, feats, previews, mask, None)
        actual = adapted(g, valid, kind, center, slot, feats, previews, mask, None)
    assert len(actual) == len(expected) == 7
    assert all(torch.equal(a, e) for a, e in zip(actual, expected, strict=True))


def test_trunk_soft_moe_sanitizes_invalid_tokens_and_empty_batch() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig

    torch.manual_seed(604)
    model = BalatroEntityNet(
        ModelConfig(
            d_model=32,
            n_layers=1,
            n_heads=4,
            d_ff=64,
            d_subset=16,
            num_value_bins=8,
            trunk_soft_moe_dim=8,
        )
    ).eval()
    x = torch.randn(2, 5, 32)
    valid = torch.tensor(
        [[True, True, True, False, False], [True, True, False, False, False]]
    )
    with torch.no_grad():
        zero = model._trunk_soft_moe_delta(x, valid)
    assert torch.equal(zero, torch.zeros_like(zero))

    with torch.no_grad():
        for expert in range(model.trunk_soft_moe_experts):
            model.trunk_soft_moe_up[expert].weight.fill_(0.03)
            model.trunk_soft_moe_up[expert].bias.fill_(0.02)
    poisoned = x.clone()
    poisoned[~valid] = float("nan")
    clean_delta = model._trunk_soft_moe_delta(x, valid)
    poisoned_delta = model._trunk_soft_moe_delta(poisoned, valid)
    assert torch.isfinite(poisoned_delta).all()
    assert torch.equal(clean_delta, poisoned_delta)
    assert torch.count_nonzero(poisoned_delta[~valid]) == 0
    assert torch.count_nonzero(clean_delta[valid]) > 0
    assert not torch.equal(clean_delta[0, :3], clean_delta[1, :2])

    empty = model._trunk_soft_moe_delta(
        poisoned, torch.zeros_like(valid)
    )
    assert torch.isfinite(empty).all()
    assert torch.equal(empty, torch.zeros_like(empty))


def test_trunk_soft_moe_gradients_open_after_zero_output() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig

    torch.manual_seed(605)
    model = BalatroEntityNet(
        ModelConfig(
            d_model=32,
            n_layers=1,
            n_heads=4,
            d_ff=64,
            d_subset=16,
            num_value_bins=8,
            trunk_soft_moe_dim=8,
        )
    )
    x = torch.randn(3, 6, 32)
    valid = torch.tensor(
        [
            [True, True, True, True, False, False],
            [True, True, False, False, False, False],
            [True, True, True, True, True, True],
        ]
    )

    first = model._trunk_soft_moe_delta(x, valid)
    first[valid].sum().backward()
    assert model.trunk_soft_moe_phi.weight.grad is not None
    assert torch.count_nonzero(model.trunk_soft_moe_phi.weight.grad) == 0
    for expert in range(model.trunk_soft_moe_experts):
        assert torch.count_nonzero(
            model.trunk_soft_moe_down[expert].weight.grad
        ) == 0
        assert model.trunk_soft_moe_down[expert].bias.grad is not None
        assert torch.count_nonzero(
            model.trunk_soft_moe_down[expert].bias.grad
        ) == 0
        assert torch.count_nonzero(
            model.trunk_soft_moe_up[expert].weight.grad
        ) > 0
        assert torch.count_nonzero(
            model.trunk_soft_moe_up[expert].bias.grad
        ) > 0

    model.zero_grad(set_to_none=True)
    with torch.no_grad():
        for expert in range(model.trunk_soft_moe_experts):
            model.trunk_soft_moe_up[expert].weight.fill_(0.03)
            model.trunk_soft_moe_up[expert].bias.fill_(0.02)
    second = model._trunk_soft_moe_delta(x, valid)
    assert torch.isfinite(second).all()
    second[valid].sum().backward()
    assert torch.count_nonzero(model.trunk_soft_moe_phi.weight.grad) > 0
    for expert in range(model.trunk_soft_moe_experts):
        for parameter in (
            model.trunk_soft_moe_down[expert].weight,
            model.trunk_soft_moe_down[expert].bias,
            model.trunk_soft_moe_up[expert].weight,
            model.trunk_soft_moe_up[expert].bias,
        ):
            assert parameter.grad is not None
            assert torch.isfinite(parameter.grad).all()
            assert torch.count_nonzero(parameter.grad) > 0

def test_public_risk_dueling_zero_init_params_and_adam_only() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig
    from prnt.ppo import build_muon_adamw_optimizers

    common = dict(
        d_model=32,
        n_layers=2,
        n_heads=4,
        d_ff=64,
        d_subset=16,
        num_value_bins=8,
    )
    base = BalatroEntityNet(ModelConfig(**common))
    adapted = BalatroEntityNet(ModelConfig(**common, public_risk_dueling_dim=32))
    assert not any(
        name.startswith("public_risk_dueling_") for name, _ in base.named_parameters()
    )
    parameters = [
        (name, parameter)
        for name, parameter in adapted.named_parameters()
        if name.startswith("public_risk_dueling_")
    ]
    assert len(parameters) == 10
    assert sum(parameter.numel() for _, parameter in parameters) == 2266
    for name in (
        "public_risk_dueling_state_head.weight",
        "public_risk_dueling_state_head.bias",
        "public_risk_dueling_risk_film.weight",
        "public_risk_dueling_risk_film.bias",
        "public_risk_dueling_advantage_head.weight",
        "public_risk_dueling_advantage_head.bias",
    ):
        assert torch.count_nonzero(dict(parameters)[name]) == 0

    for _, parameter in adapted.named_parameters():
        parameter.requires_grad_(False)
    for _, parameter in parameters:
        parameter.requires_grad_(True)
    muon, adam = build_muon_adamw_optimizers(adapted)
    assert not any(
        parameter.requires_grad
        for group in muon.param_groups
        for parameter in group["params"]
    )
    assert len(adam.param_groups[0]["params"]) == 10


def test_public_risk_dueling_preserves_all_parent_outputs_at_initialization() -> None:
    from prnt.env import ACTION_DIM, D_GLOBAL, D_PREVIEW, D_TOKEN, MAX_TOKENS, NUM_SUBSETS
    from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat

    torch.manual_seed(20261229)
    common = dict(
        d_model=32,
        n_layers=2,
        n_heads=4,
        d_ff=64,
        d_subset=16,
        num_value_bins=8,
    )
    base = BalatroEntityNet(ModelConfig(**common)).eval()
    adapted = BalatroEntityNet(
        ModelConfig(**common, public_risk_dueling_dim=32)
    ).eval()
    patched = load_state_dict_compat(adapted, base.state_dict())
    assert len(patched) == 10
    assert all(name.startswith("public_risk_dueling_") for name in patched)

    g = torch.zeros(2, D_GLOBAL)
    g[:, 1] = 1.0
    g[:, 8] = 0.75
    g[:, 16] = 0.5
    g[:, 17] = 0.4
    g[:, 18] = 0.5
    g[:, 19] = 0.33
    g[:, 28] = 0.6
    valid = torch.zeros(2, MAX_TOKENS, dtype=torch.bool)
    valid[:, :10] = True
    kind = torch.zeros(2, MAX_TOKENS, dtype=torch.long)
    center = torch.zeros(2, MAX_TOKENS, dtype=torch.long)
    slot = torch.zeros(2, MAX_TOKENS, dtype=torch.long)
    feats = torch.randn(2, MAX_TOKENS, D_TOKEN)
    previews = torch.randn(2, NUM_SUBSETS, D_PREVIEW)
    mask = torch.ones(2, ACTION_DIM, dtype=torch.bool)
    with torch.inference_mode():
        expected = base(g, valid, kind, center, slot, feats, previews, mask, None)
        actual = adapted(g, valid, kind, center, slot, feats, previews, mask, None)
    for expected_output, actual_output in zip(expected, actual, strict=True):
        assert torch.equal(actual_output, expected_output)


def test_public_risk_dueling_features_mask_nan_empty_and_privacy() -> None:
    import inspect

    from prnt.env import D_GLOBAL, D_PREVIEW, NUM_SUBSETS
    from prnt.model import BalatroEntityNet, ModelConfig

    model = BalatroEntityNet(
        ModelConfig(
            d_model=32,
            n_layers=2,
            n_heads=4,
            d_ff=64,
            d_subset=16,
            num_value_bins=8,
            public_risk_dueling_dim=32,
        )
    )
    previews = torch.randn(2, NUM_SUBSETS, D_PREVIEW)
    previews[:, 2, 3] = 1.0
    previews[:, 0, 4] = 1.0
    previews[0, 0, 16] = 0.8
    previews[1] = float("nan")
    valid = torch.zeros(2, NUM_SUBSETS, dtype=torch.bool)
    valid[0, 2:8] = True
    g = torch.zeros(2, D_GLOBAL)
    g[0, 18] = 0.5
    g[0, 19] = 0.33
    g[1, 28] = float("nan")

    facts, risk = model._public_risk_dueling_features(previews, valid, g)
    assert facts.shape == (2, NUM_SUBSETS, 12)
    assert risk.shape == (2, 18)
    assert torch.isfinite(facts).all() and torch.isfinite(risk).all()
    assert torch.count_nonzero(facts[~valid]) == 0
    assert float(risk[1, 11]) == 0.0  # no legal candidate -> log-count stat

    import ast
    import textwrap

    def identifiers(function) -> set[str]:
        tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
        names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
        names.update(
            node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)
        )
        names.update(
            node.arg for node in ast.walk(tree) if isinstance(node, ast.arg)
        )
        return names

    private_identifiers = identifiers(BalatroEntityNet._public_risk_dueling_features)
    private_identifiers.update(
        identifiers(BalatroEntityNet._public_risk_dueling_residual)
    )
    forward_source = inspect.getsource(BalatroEntityNet.forward)
    for forbidden in ("priv_feats", "cls_priv", "v_tac", "v_mac", "aux_logit"):
        assert forbidden not in private_identifiers
    assert "_public_risk_dueling_residual(" in forward_source


def test_public_risk_dueling_active_mask_dueling_and_all_gradients() -> None:
    from prnt.env import D_GLOBAL, D_PREVIEW, NUM_SUBSETS
    from prnt.model import BalatroEntityNet, ModelConfig

    torch.manual_seed(20261230)
    model = BalatroEntityNet(
        ModelConfig(
            d_model=32,
            n_layers=2,
            n_heads=4,
            d_ff=64,
            d_subset=16,
            num_value_bins=8,
            public_risk_dueling_dim=32,
        )
    ).train()
    with torch.no_grad():
        model.public_risk_dueling_state_head.weight.fill_(0.02)
        model.public_risk_dueling_state_head.bias.fill_(0.01)
        model.public_risk_dueling_risk_film.weight.fill_(0.01)
        model.public_risk_dueling_advantage_head.weight.fill_(0.02)
        model.public_risk_dueling_advantage_head.bias.fill_(0.01)

    previews = torch.randn(2, NUM_SUBSETS, D_PREVIEW)
    previews[..., 2] = torch.linspace(0.1, 3.0, NUM_SUBSETS)
    valid = torch.zeros(2, NUM_SUBSETS, dtype=torch.bool)
    valid[0, :80] = True
    valid[1, 10:90] = True
    previews[~valid] = float("nan")
    g = torch.zeros(2, D_GLOBAL)
    g[0, 1] = 1.0
    g[1, 1] = 1.0
    g[0, 18:20] = 0.5
    g[1, 28] = 1.0

    parameters = []
    for name, parameter in model.named_parameters():
        enabled = name.startswith("public_risk_dueling_")
        parameter.requires_grad_(enabled)
        if enabled:
            parameters.append((name, parameter))

    residual = model._public_risk_dueling_residual(previews, valid, g)
    assert torch.isfinite(residual).all()
    assert torch.count_nonzero(residual[~valid]) == 0

    # The action advantage is centered over legal play candidates, so the
    # legal residual mean is exactly the public state baseline.
    _, risk_code = model._public_risk_dueling_features(previews, valid, g)
    state_value = model.public_risk_dueling_state_head(
        model.public_risk_dueling_risk_encoder(risk_code)
    ).squeeze(-1)
    for row in range(2):
        torch.testing.assert_close(
            residual[row, valid[row]].mean(), state_value[row], rtol=1e-5, atol=1e-6
        )

    g_alt = g.clone()
    g_alt[:, 18] = 0.0
    residual_alt = model._public_risk_dueling_residual(previews, valid, g_alt)
    assert not torch.allclose(residual, residual_alt)

    residual.square().mean().backward()
    for name, parameter in parameters:
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
        assert torch.count_nonzero(parameter.grad) > 0, name


def test_gated_set_statistics_default_off_zero_initialized_and_adam_only() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig

    common = dict(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        d_subset=16,
        num_value_bins=8,
    )
    base = BalatroEntityNet(ModelConfig(**common))
    assert not any("set_stat_gate" in name for name, _ in base.named_parameters())

    adapted = BalatroEntityNet(
        ModelConfig(**common, gated_set_statistics=True)
    )
    added = {
        name: parameter
        for name, parameter in adapted.named_parameters()
        if name.endswith("set_stat_gate")
    }
    assert set(added) == {"play_set_stat_gate", "disc_set_stat_gate"}
    assert all(parameter.shape == (1,) for parameter in added.values())
    assert all(torch.count_nonzero(parameter) == 0 for parameter in added.values())

    for parameter in adapted.parameters():
        parameter.requires_grad_(False)
    for parameter in added.values():
        parameter.requires_grad_(True)
    muon, adam = build_muon_adamw_optimizers(adapted)
    assert not any(
        parameter.requires_grad
        for group in muon.param_groups
        for parameter in group["params"]
    )
    assert len(adam.param_groups[0]["params"]) == 2


def test_gated_set_statistics_normalizes_true_max_and_strictly_masks() -> None:
    import torch.nn.functional as F

    from prnt.model import BalatroEntityNet, ModelConfig

    model = BalatroEntityNet(
        ModelConfig(
            d_model=32,
            n_layers=1,
            n_heads=4,
            d_ff=64,
            d_subset=16,
            num_value_bins=8,
            gated_set_statistics=True,
        )
    ).eval()

    cards = torch.zeros(1, 4, 3)
    cards[0, 0] = torch.tensor([-3.0, 1.0, 2.0])
    cards[0, 1] = torch.tensor([-1.0, 4.0, 0.0])
    cards[0, 2] = torch.tensor([5.0, -2.0, 1.0])
    cards[0, 3] = float("nan")
    valid = torch.tensor([[True, True, True, False]])
    sub_mem = torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ]
    )
    mean = torch.zeros(1, 4, 3)
    mean[0, 0] = cards[0, 0]
    mean[0, 1] = (cards[0, 0] + cards[0, 1]) / 2
    mean[0, 2] = (cards[0, 0] + cards[0, 1] + cards[0, 2]) / 3

    with torch.inference_mode():
        delta = model._normalized_subset_max_delta(
            cards, mean, sub_mem, valid
        )
    assert torch.isfinite(delta).all()
    assert torch.count_nonzero(delta[0, 0]) == 0
    assert torch.count_nonzero(delta[0, 3]) == 0
    pair_expected = F.layer_norm(
        torch.tensor([[1.0, 1.5, 1.0]]), (3,), eps=1e-5
    )
    triple_expected = F.layer_norm(
        torch.tensor([[14.0 / 3.0, 3.0, 1.0]]), (3,), eps=1e-5
    )
    torch.testing.assert_close(delta[0, 1:2], pair_expected, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(delta[0, 2:3], triple_expected, rtol=1e-6, atol=1e-6)

    valid_without_poison = valid.clone()
    valid_without_poison[0, 2] = False
    poisoned_cards = cards.clone()
    poisoned_cards[0, 2] = float("nan")
    masked_mean = mean.clone()
    masked_mean[0, 2] = mean[0, 1]
    with torch.inference_mode():
        masked = model._normalized_subset_max_delta(
            poisoned_cards, masked_mean, sub_mem, valid_without_poison
        )
    assert torch.isfinite(masked).all()
    torch.testing.assert_close(masked[0, 1:3], pair_expected.expand(2, 3), rtol=1e-6, atol=1e-6)

    with torch.inference_mode():
        empty = model._normalized_subset_max_delta(
            cards, mean, sub_mem, torch.zeros_like(valid)
        )
    assert torch.isfinite(empty).all()
    assert torch.count_nonzero(empty) == 0


def test_gated_set_statistics_parent_identity_gates_and_gradients() -> None:
    from prnt.env import ACTION_DIM, D_GLOBAL, D_PREVIEW, D_TOKEN, MAX_TOKENS, NUM_SUBSETS
    from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat

    torch.manual_seed(20261231)
    common = dict(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        d_subset=16,
        num_value_bins=8,
    )
    base = BalatroEntityNet(ModelConfig(**common)).eval()
    adapted = BalatroEntityNet(
        ModelConfig(**common, gated_set_statistics=True)
    ).eval()
    patched = load_state_dict_compat(adapted, base.state_dict())
    assert set(patched) == {"play_set_stat_gate", "disc_set_stat_gate"}

    global_feats = torch.zeros(1, D_GLOBAL)
    valid = torch.zeros(1, MAX_TOKENS, dtype=torch.bool)
    valid[:, :10] = True
    kind = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    kind[:, :10] = torch.arange(10) % 8
    center = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    slot = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    feats = torch.randn(1, MAX_TOKENS, D_TOKEN)
    previews = torch.randn(1, NUM_SUBSETS, D_PREVIEW)
    mask = torch.ones(1, ACTION_DIM, dtype=torch.bool)
    with torch.inference_mode():
        expected = base(global_feats, valid, kind, center, slot, feats, previews, mask, None)
        actual = adapted(global_feats, valid, kind, center, slot, feats, previews, mask, None)
    for left, right in zip(actual, expected):
        torch.testing.assert_close(left, right, rtol=0, atol=0)

    adapted.train()
    for parameter in adapted.parameters():
        parameter.requires_grad_(False)
    adapted.play_set_stat_gate.requires_grad_(True)
    adapted.disc_set_stat_gate.requires_grad_(True)
    logits = adapted(global_feats, valid, kind, center, slot, feats, previews, mask, None)[0]
    logits[:, :1274].square().mean().backward()
    for gate in (adapted.play_set_stat_gate, adapted.disc_set_stat_gate):
        assert gate.grad is not None
        assert torch.isfinite(gate.grad).all()
        assert torch.count_nonzero(gate.grad) > 0

    with torch.no_grad():
        adapted.eval()
        adapted.play_set_stat_gate.fill_(0.2)
        adapted.disc_set_stat_gate.fill_(0.2)
        changed = adapted(global_feats, valid, kind, center, slot, feats, previews, mask, None)
    assert torch.count_nonzero(changed[0][0, :637] - expected[0][0, :637]) > 0
    assert torch.count_nonzero(changed[0][0, 637:1274] - expected[0][0, 637:1274]) > 0


def test_tt_subset_zero_init_params_adam_and_resume_upgrade() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig
    from prnt.ppo import build_muon_adamw_optimizers
    from prnt.train import _zero_init_resume_upgrades

    common = dict(
        d_model=64,
        n_layers=1,
        n_heads=4,
        d_ff=128,
        d_subset=64,
        num_value_bins=8,
    )
    off_cfg = ModelConfig(**common)
    off = BalatroEntityNet(off_cfg)
    assert not any(name.startswith("play_tt_subset_") for name in off.state_dict())

    on_cfg = ModelConfig(**common, tt_subset_bond=4)
    model = BalatroEntityNet(on_cfg)
    tt_parameters = [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if name.startswith("play_tt_subset_")
    ]
    assert len(tt_parameters) == 43
    assert sum(parameter.numel() for _, parameter in tt_parameters) == 20_809
    assert torch.equal(model.play_tt_subset_left, torch.ones(4))
    assert torch.count_nonzero(model.play_tt_subset_right) == 0
    assert float(model.play_tt_subset_scale.detach()) == 1.0
    assert len(model.play_tt_subset_trans) == 10
    assert all(len(slot) == 2 for slot in model.play_tt_subset_trans)

    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith("play_tt_subset_"))
    muon, adam = build_muon_adamw_optimizers(model)
    assert not any(
        parameter.requires_grad
        for group in muon.param_groups
        for parameter in group["params"]
    )
    assert sum(len(group["params"]) for group in adam.param_groups) == 43

    mismatch = {"tt_subset_bond": (0, 4)}
    upgraded = _zero_init_resume_upgrades(
        {"tt_subset_bond": 0}, on_cfg, mismatch
    )
    assert upgraded == {"tt_subset_bond": (0, 4)}
    assert mismatch == {}


def test_tt_subset_preserves_all_parent_outputs_and_old_checkpoints() -> None:
    from prnt.env import ACTION_DIM, D_GLOBAL, D_PREVIEW, D_TOKEN, MAX_TOKENS, NUM_SUBSETS
    from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat

    torch.manual_seed(20261231)
    common = dict(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        d_subset=16,
        num_value_bins=8,
    )
    base = BalatroEntityNet(ModelConfig(**common)).eval()
    adapted = BalatroEntityNet(ModelConfig(**common, tt_subset_bond=4)).eval()
    patched = load_state_dict_compat(adapted, base.state_dict())
    assert len(patched) == 43
    assert all(key.startswith("play_tt_subset_") for key in patched)
    assert torch.count_nonzero(adapted.play_tt_subset_right) == 0

    g = torch.zeros(2, D_GLOBAL)
    valid = torch.zeros(2, MAX_TOKENS, dtype=torch.bool)
    valid[:, :10] = True
    kind = torch.zeros(2, MAX_TOKENS, dtype=torch.long)
    center = torch.zeros(2, MAX_TOKENS, dtype=torch.long)
    slot = torch.zeros(2, MAX_TOKENS, dtype=torch.long)
    feats = torch.randn(2, MAX_TOKENS, D_TOKEN)
    previews = torch.randn(2, NUM_SUBSETS, D_PREVIEW)
    mask = torch.ones(2, ACTION_DIM, dtype=torch.bool)
    with torch.inference_mode():
        expected = base(g, valid, kind, center, slot, feats, previews, mask, None)
        actual = adapted(g, valid, kind, center, slot, feats, previews, mask, None)
    assert len(actual) == len(expected) == 7
    for got, want in zip(actual, expected):
        assert torch.equal(got, want)


def test_tt_subset_manual_chain_identity_masks_and_nan_are_safe() -> None:
    from prnt.env import ACTION_DIM, D_GLOBAL, D_PREVIEW, D_TOKEN, MAX_TOKENS, NUM_SUBSETS
    from prnt.model import BalatroEntityNet, ModelConfig

    torch.manual_seed(20261232)
    model = BalatroEntityNet(
        ModelConfig(
            d_model=32,
            n_layers=1,
            n_heads=4,
            d_ff=64,
            d_subset=16,
            num_value_bins=8,
            tt_subset_bond=4,
        )
    ).train()
    with torch.no_grad():
        model.play_tt_subset_right.copy_(torch.tensor([0.1, -0.2, 0.3, 0.4]))
        model.play_tt_subset_scale.fill_(1.25)

    # Direct helper test with one partial row, one NaN invalid slot, and one
    # completely invalid hand.  Legal-action flags are deliberately kept true
    # for the empty row so only the explicit has-hand guard can zero it.
    hand = torch.randn(3, 10, 16)
    hand_valid = torch.ones(3, 10, dtype=torch.bool)
    hand_valid[1, 7] = False
    hand[1, 7] = float("nan")
    hand_valid[2] = False
    hand[2] = float("nan")
    action_valid = torch.zeros(3, NUM_SUBSETS, dtype=torch.bool)
    action_valid[:, ::2] = True
    actual = model._play_tt_subset_residual(
        hand, model.subset_mem, hand_valid, action_valid
    )
    assert actual.shape == (3, NUM_SUBSETS)
    assert torch.isfinite(actual).all()
    assert torch.count_nonzero(actual[~action_valid]) == 0
    assert torch.count_nonzero(actual[2]) == 0

    clean = torch.nan_to_num(hand.float(), nan=0.0, posinf=0.0, neginf=0.0)
    clean = torch.where(hand_valid.unsqueeze(-1), clean, torch.zeros_like(clean))
    membership = model.subset_mem.bool().view(1, NUM_SUBSETS, 10) & hand_valid.view(3, 1, 10)
    identity = torch.eye(4).view(1, 4, 4)
    state = model.play_tt_subset_left.float().view(1, 1, 4).expand(3, NUM_SUBSETS, 4)
    for slot in range(10):
        a0 = model.play_tt_subset_trans[slot][0](clean[:, slot, :]).view(3, 4, 4)
        a1 = model.play_tt_subset_trans[slot][1](clean[:, slot, :]).view(3, 4, 4)
        valid_slot = hand_valid[:, slot].view(3, 1, 1)
        a0 = torch.where(valid_slot, a0, identity)
        a1 = torch.where(valid_slot, a1, identity)
        state = torch.where(
            membership[:, :, slot].unsqueeze(-1),
            torch.einsum("bsi,bij->bsj", state, a1),
            torch.einsum("bsi,bij->bsj", state, a0),
        )
    expected = torch.einsum(
        "bsi,i->bs", state, model.play_tt_subset_right.float()
    ) * model.play_tt_subset_scale.float()
    expected = expected * hand_valid.any(dim=1, keepdim=True) * action_valid
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)

    # End-to-end parent identity while the same helper produces a non-zero
    # residual after opening the right boundary.
    g = torch.zeros(1, D_GLOBAL)
    valid = torch.zeros(1, MAX_TOKENS, dtype=torch.bool)
    valid[:, :10] = True
    kind = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    center = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    slot = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    feats = torch.randn(1, MAX_TOKENS, D_TOKEN)
    previews = torch.randn(1, NUM_SUBSETS, D_PREVIEW)
    mask = torch.ones(1, ACTION_DIM, dtype=torch.bool)
    with torch.no_grad():
        model.play_tt_subset_right.zero_()
        zero_out = model(g, valid, kind, center, slot, feats, previews, mask, None)
        model.play_tt_subset_right.fill_(0.1)
        opened_out = model(g, valid, kind, center, slot, feats, previews, mask, None)
    assert torch.count_nonzero(model.play_tt_subset_right) > 0
    assert torch.isfinite(opened_out[0]).all()
    assert zero_out[0].shape == opened_out[0].shape


def test_tt_subset_right_boundary_gets_first_gradient_then_all_tensors_train() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig

    torch.manual_seed(20261233)
    model = BalatroEntityNet(
        ModelConfig(
            d_model=32,
            n_layers=1,
            n_heads=4,
            d_ff=64,
            d_subset=16,
            num_value_bins=8,
            tt_subset_bond=4,
        )
    ).train()
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith("play_tt_subset_"))

    hand = torch.randn(2, 10, 16)
    hand_valid = torch.ones(2, 10, dtype=torch.bool)
    action_valid = torch.ones(2, 637, dtype=torch.bool)
    zero = model._play_tt_subset_residual(
        hand, model.subset_mem, hand_valid, action_valid
    )
    assert torch.count_nonzero(zero) == 0
    zero.sum().backward()
    assert model.play_tt_subset_right.grad is not None
    assert torch.isfinite(model.play_tt_subset_right.grad).all()
    assert torch.count_nonzero(model.play_tt_subset_right.grad) > 0

    model.zero_grad(set_to_none=True)
    with torch.no_grad():
        model.play_tt_subset_right.fill_(0.1)
    residual = model._play_tt_subset_residual(
        hand, model.subset_mem, hand_valid, action_valid
    )
    residual.square().mean().backward()
    tt_parameters = [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if name.startswith("play_tt_subset_")
    ]
    assert len(tt_parameters) == 43
    for name, parameter in tt_parameters:
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
        assert torch.count_nonzero(parameter.grad) > 0, name


def test_hyperbolic_geometry_default_off_bounded_and_adam_only() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig
    from prnt.ppo import build_muon_adamw_optimizers

    common = dict(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        d_subset=16,
        num_value_bins=8,
    )
    torch.manual_seed(20261241)
    base = BalatroEntityNet(ModelConfig(**common))
    assert not any(
        name.startswith("hyperbolic_geometry_")
        for name, _ in base.named_parameters()
    )

    adapted = BalatroEntityNet(
        ModelConfig(**common, hyperbolic_geometry_dim=32)
    )
    added = {
        name: parameter
        for name, parameter in adapted.named_parameters()
        if name.startswith("hyperbolic_geometry_")
    }
    assert set(added) == {
        "hyperbolic_geometry_candidate_proj.weight",
        "hyperbolic_geometry_goal_proj.weight",
        "hyperbolic_geometry_head.0.weight",
        "hyperbolic_geometry_head.0.bias",
        "hyperbolic_geometry_head.2.weight",
        "hyperbolic_geometry_head.2.bias",
    }
    assert sum(parameter.numel() for parameter in added.values()) == 1633
    assert torch.count_nonzero(adapted.hyperbolic_geometry_head[-1].weight) == 0
    assert torch.count_nonzero(adapted.hyperbolic_geometry_head[-1].bias) == 0

    muon, adamw = build_muon_adamw_optimizers(adapted)
    prefix_ids = {id(parameter) for parameter in added.values()}
    muon_ids = {
        id(parameter) for group in muon.param_groups for parameter in group["params"]
    }
    adam_ids = {
        id(parameter) for group in adamw.param_groups for parameter in group["params"]
    }
    assert prefix_ids <= adam_ids
    assert prefix_ids.isdisjoint(muon_ids)

    # Frobenius normalization is a sufficient upper bound on spectral norm.
    layer = torch.nn.Linear(4, 3, bias=False)
    with torch.no_grad():
        layer.weight.fill_(1.0)
    bounded = adapted._hyperbolic_bounded_linear(layer, torch.ones(2, 4))
    bound = torch.linalg.vector_norm(
        layer.weight.float().reshape(-1), ord=2
    ).clamp_min(1.0)
    bounded_weight = layer.weight.float() / bound
    assert torch.linalg.matrix_norm(bounded_weight, ord=2) <= 1.0 + 1e-5
    assert torch.isfinite(bounded).all()

    try:
        BalatroEntityNet(ModelConfig(**common, hyperbolic_geometry_dim=-1))
    except ValueError as exc:
        assert "non-negative" in str(exc)
    else:
        raise AssertionError("negative hyperbolic dimension must fail")


def test_hyperbolic_geometry_poincare_math_identity_and_mask() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig

    common = dict(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        d_subset=16,
        num_value_bins=8,
    )
    torch.manual_seed(20261242)
    base = BalatroEntityNet(ModelConfig(**common)).eval()
    adapted = BalatroEntityNet(
        ModelConfig(**common, hyperbolic_geometry_dim=32)
    ).eval()

    tangent = torch.tensor(
        [[0.0, 0.0], [1.0, 0.0], [5.0, 5.0]], dtype=torch.float32
    )
    ball = adapted._hyperbolic_exp0(tangent)
    radius = torch.linalg.vector_norm(ball, ord=2, dim=-1)
    assert torch.isfinite(ball).all()
    assert torch.count_nonzero(ball[0]) == 0
    assert torch.all(radius <= 0.95 + 1e-6)

    point = torch.tensor([[0.1, 0.2]], dtype=torch.float32)
    goal = torch.tensor([[0.25, -0.1]], dtype=torch.float32)
    actual = adapted._hyperbolic_distance(point, goal)
    p2 = point.square().sum(dim=-1)
    q2 = goal.square().sum(dim=-1)
    d2 = (point - goal).square().sum(dim=-1)
    expected = torch.acosh(1.0 + 2.0 * d2 / ((1.0 - p2) * (1.0 - q2)))
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    same = adapted._hyperbolic_distance(point, point)
    assert torch.isfinite(same).all()

    # Identity of all seven returned tensors at zero output, verified on tiny
    # models after loading exactly the same base state into the adapted model.
    from prnt.env import (
        ACTION_DIM, D_GLOBAL, D_PREVIEW, D_TOKEN, MAX_TOKENS, NUM_SUBSETS,
    )
    from prnt.model import load_state_dict_compat

    load_state_dict_compat(adapted, base.state_dict())
    g = torch.zeros(1, D_GLOBAL)
    g[0, 1] = 1.0
    valid = torch.zeros(1, MAX_TOKENS, dtype=torch.bool)
    valid[:, :10] = True
    kind = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    center = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    slot = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    feats = torch.randn(1, MAX_TOKENS, D_TOKEN) * 0.1
    previews = torch.randn(1, NUM_SUBSETS, D_PREVIEW)
    mask = torch.ones(1, ACTION_DIM, dtype=torch.bool)
    with torch.inference_mode():
        expected_out = base(g, valid, kind, center, slot, feats, previews, mask, None)
        actual_out = adapted(g, valid, kind, center, slot, feats, previews, mask, None)
    assert len(actual_out) == 7
    for expected_tensor, actual_tensor in zip(expected_out, actual_out):
        assert torch.equal(actual_tensor, expected_tensor)

    # The standalone branch isolates invalid NaN candidates and the all-empty
    # row, while remaining finite after its zero output layer is opened.
    play_h = torch.randn(2, 12, 16)
    play_valid = torch.zeros(2, 12, dtype=torch.bool)
    play_valid[0, :5] = True
    play_h[1] = float("nan")
    play_h[0, 5:] = float("nan")
    public_state = torch.randn(2, 16)
    public_state[0, 0] = float("nan")
    with torch.no_grad():
        adapted.hyperbolic_geometry_head[-1].weight.fill_(0.01)
        residual = adapted._hyperbolic_geometry_residual(
            play_h, public_state, play_valid
        )
    assert torch.isfinite(residual).all()
    assert torch.count_nonzero(residual[~play_valid]) == 0
    assert torch.count_nonzero(residual[1]) == 0


def test_hyperbolic_geometry_state_sensitivity_and_all_gradients() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig

    torch.manual_seed(20261243)
    model = BalatroEntityNet(
        ModelConfig(
            d_model=32,
            n_layers=1,
            n_heads=4,
            d_ff=64,
            d_subset=16,
            num_value_bins=8,
            hyperbolic_geometry_dim=32,
        )
    ).train()
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith("hyperbolic_geometry_"))

    play_h = torch.randn(2, 16, 16)
    valid = torch.zeros(2, 16, dtype=torch.bool)
    valid[0, :10] = True
    valid[1, 3:12] = True
    state = torch.randn(2, 16)

    zero = model._hyperbolic_geometry_residual(play_h, state, valid)
    assert torch.count_nonzero(zero) == 0
    zero.sum().backward()
    assert model.hyperbolic_geometry_head[-1].weight.grad is not None
    assert torch.count_nonzero(model.hyperbolic_geometry_head[-1].weight.grad) > 0

    model.zero_grad(set_to_none=True)
    with torch.no_grad():
        model.hyperbolic_geometry_head[-1].weight.fill_(0.01)
        model.hyperbolic_geometry_head[-1].bias.fill_(0.002)
    residual = model._hyperbolic_geometry_residual(play_h, state, valid)
    state_alt = state.clone()
    state_alt[:, 0] += 2.0
    residual_alt = model._hyperbolic_geometry_residual(play_h, state_alt, valid)
    assert not torch.allclose(residual[valid], residual_alt[valid])
    residual.square().mean().backward()
    geometry_parameters = [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if name.startswith("hyperbolic_geometry_")
    ]
    assert len(geometry_parameters) == 6
    for name, parameter in geometry_parameters:
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
        assert torch.count_nonzero(parameter.grad) > 0, name
