from __future__ import annotations

import inspect

import pytest
import torch


COMMON = dict(
    d_model=32,
    n_layers=1,
    n_heads=4,
    d_ff=64,
    d_subset=16,
    num_value_bins=8,
)


def _model_inputs():
    from prnt.env import (
        ACTION_DIM,
        D_GLOBAL,
        D_PREVIEW,
        D_TOKEN,
        MAX_TOKENS,
        NUM_SUBSETS,
    )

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
    return g, valid, kind, center, slot, feats, previews, mask


def test_node_action_disabled_parameter_budget_adam_and_resume() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig
    from prnt.ppo import build_muon_adamw_optimizers
    from prnt.train import _zero_init_resume_upgrades

    torch.manual_seed(1201)
    base_cfg = ModelConfig(**COMMON)
    adapted_cfg = ModelConfig(
        **COMMON, node_action_trees=8, node_action_depth=4
    )
    base = BalatroEntityNet(base_cfg)
    adapted = BalatroEntityNet(adapted_cfg)
    assert not any(
        key.startswith("node_action_") for key in base.state_dict()
    )
    new_keys = {
        key
        for key in adapted.state_dict()
        if key.startswith("node_action_")
    }
    assert new_keys == {
        "node_action_selector",
        "node_action_threshold",
        "node_action_leaf_value",
        "node_action_bias",
    }
    assert sum(
        p.numel()
        for name, p in adapted.named_parameters()
        if name.startswith("node_action_")
    ) == 1249  # 8*4*34 + 8*4 + 8*16 + 1
    assert torch.count_nonzero(adapted.node_action_threshold) == 0
    assert torch.count_nonzero(adapted.node_action_leaf_value) == 0
    assert torch.count_nonzero(adapted.node_action_bias) == 0
    assert torch.count_nonzero(adapted.node_action_selector) > 0

    muon, adamw = build_muon_adamw_optimizers(adapted)
    prefix_ids = {
        id(p)
        for name, p in adapted.named_parameters()
        if name.startswith("node_action_")
    }
    muon_ids = {id(p) for group in muon.param_groups for p in group["params"]}
    adamw_ids = {id(p) for group in adamw.param_groups for p in group["params"]}
    assert prefix_ids <= adamw_ids
    assert prefix_ids.isdisjoint(muon_ids)

    mismatch = {"node_action_trees": (0, 8)}
    upgraded = _zero_init_resume_upgrades(
        {"node_action_trees": 0}, adapted_cfg, mismatch
    )
    assert upgraded == {"node_action_trees": (0, 8)}
    assert mismatch == {}

    with pytest.raises(ValueError, match="fixed 8"):
        BalatroEntityNet(
            ModelConfig(**COMMON, node_action_trees=7, node_action_depth=4)
        )
    with pytest.raises(ValueError, match="fixed 4"):
        BalatroEntityNet(
            ModelConfig(**COMMON, node_action_trees=8, node_action_depth=3)
        )


def test_node_action_features_formula_and_mask() -> None:
    from prnt.env import D_GLOBAL, D_PREVIEW, NUM_SUBSETS
    from prnt.model import (
        _NODE_ACTION_GLOBAL_INDICES,
        BalatroEntityNet,
        ModelConfig,
    )

    torch.manual_seed(1202)
    model = BalatroEntityNet(
        ModelConfig(**COMMON, node_action_trees=8, node_action_depth=4)
    ).eval()
    previews = torch.randn(2, NUM_SUBSETS, D_PREVIEW)
    global_feats = torch.randn(2, D_GLOBAL)
    valid = torch.zeros(2, NUM_SUBSETS, dtype=torch.bool)
    valid[0, :7] = True
    valid[1, 12:20] = True
    features = model._node_action_features(
        previews, global_feats, valid
    )
    assert features.shape == (2, NUM_SUBSETS, 34)
    assert torch.equal(features[0, :7, :18], previews[0, :7])
    expected_membership = model.subset_mem.to(torch.float32).unsqueeze(0)
    assert torch.equal(
        features[0, :7, 18:28], expected_membership[0, :7]
    )
    assert torch.equal(
        features[0, :7, 28:],
        global_feats[0, _NODE_ACTION_GLOBAL_INDICES]
        .view(1, 6)
        .expand(7, 6),
    )
    assert torch.count_nonzero(features[0, 7:]) == 0

    with torch.no_grad():
        model.node_action_selector.copy_(
            torch.randn_like(model.node_action_selector) * 0.2
        )
        model.node_action_threshold.copy_(
            torch.linspace(-0.2, 0.2, model.node_action_threshold.numel())
            .view_as(model.node_action_threshold)
        )
        model.node_action_leaf_value.copy_(
            torch.linspace(
                -0.4,
                0.4,
                model.node_action_leaf_value.numel(),
            ).view_as(model.node_action_leaf_value)
        )
        model.node_action_bias.fill_(0.03)
        clean = model._node_action_features(previews, global_feats, valid)
        selector = torch.softmax(model.node_action_selector.float(), dim=-1)
        logits = torch.einsum("bnf,tdf->bntd", clean, selector)
        branches = torch.sigmoid(
            logits
            - model.node_action_threshold.float().view(1, 1, 8, 4)
        )
        routes = []
        for tree in range(8):
            tree_routes = []
            for leaf in range(16):
                route = torch.ones(2, NUM_SUBSETS, dtype=torch.float32)
                for depth in range(4):
                    bit = (leaf >> (3 - depth)) & 1
                    p = branches[:, :, tree, depth]
                    route = route * (p if bit else 1.0 - p)
                tree_routes.append(route)
            routes.append(torch.stack(tree_routes, dim=-1))
        expected = torch.stack(routes, dim=2)
        expected = torch.einsum(
            "bntl,tl->bn",
            expected,
            model.node_action_leaf_value.float(),
        ) / 8.0
        expected = (expected + 0.03) * valid.to(dtype=torch.float32)
        actual = model._node_action_residual(previews, global_feats, valid)
    assert torch.allclose(actual, expected, atol=1e-6, rtol=1e-5)
    assert torch.count_nonzero(actual[~valid]) == 0

    poisoned = previews.clone()
    poisoned[~valid] = torch.nan
    poisoned_global = global_feats.clone()
    poisoned_global[1] = torch.nan
    poisoned = model._node_action_residual(
        poisoned, poisoned_global, valid
    )
    assert torch.isfinite(poisoned).all()
    assert torch.equal(poisoned[0], actual[0])
    assert torch.count_nonzero(poisoned[~valid]) == 0


def test_node_action_preserves_parent_and_initial_gradient_dynamics() -> None:
    from prnt.env import NUM_SUBSETS
    from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat

    torch.manual_seed(1203)
    base = BalatroEntityNet(ModelConfig(**COMMON)).eval()
    adapted = BalatroEntityNet(
        ModelConfig(**COMMON, node_action_trees=8, node_action_depth=4)
    ).eval()
    load_state_dict_compat(adapted, base.state_dict())
    args = _model_inputs()
    with torch.inference_mode():
        expected = base(*args)
        actual = adapted(*args)
    assert len(actual) == 7
    assert all(torch.equal(a, b) for a, b in zip(actual, expected))

    with torch.no_grad():
        adapted.node_action_leaf_value.fill_(0.01)
        adapted.node_action_bias.fill_(0.002)
    adapted.eval()
    opened = adapted(*args)
    assert torch.count_nonzero(
        opened[0][:, :NUM_SUBSETS] - expected[0][:, :NUM_SUBSETS]
    ) > 0
    assert torch.allclose(
        opened[0][:, NUM_SUBSETS:],
        expected[0][:, NUM_SUBSETS:],
        atol=1e-6,
        rtol=1e-6,
    )
    assert all(
        torch.allclose(left, right, atol=1e-6, rtol=1e-6)
        for left, right in zip(opened[1:], expected[1:])
    )

    adapted.zero_grad(set_to_none=True)
    opened[0].sum().backward()
    for name in (
        "node_action_selector",
        "node_action_threshold",
        "node_action_leaf_value",
        "node_action_bias",
    ):
        grad = getattr(adapted, name).grad
        assert grad is not None
        assert torch.isfinite(grad).all()
        assert torch.count_nonzero(grad) > 0

    zero = BalatroEntityNet(
        ModelConfig(**COMMON, node_action_trees=8, node_action_depth=4)
    ).train()
    zero.zero_grad(set_to_none=True)
    previews = args[6].detach().clone().requires_grad_(True)
    global_feats = args[0].detach().clone().requires_grad_(True)
    valid = args[7][:, :NUM_SUBSETS].detach().clone()
    residual = zero._node_action_residual(
        previews, global_feats, valid
    )
    residual.sum().backward()
    assert torch.count_nonzero(zero.node_action_leaf_value.grad) > 0
    assert torch.count_nonzero(zero.node_action_bias.grad) > 0
    assert torch.isfinite(previews.grad).all()
    assert torch.isfinite(global_feats.grad).all()


def test_node_action_empty_mask_and_public_source_audit() -> None:
    from prnt.env import D_GLOBAL, D_PREVIEW, NUM_SUBSETS
    from prnt.model import BalatroEntityNet, ModelConfig

    model = BalatroEntityNet(
        ModelConfig(**COMMON, node_action_trees=8, node_action_depth=4)
    ).train()
    with torch.no_grad():
        model.node_action_leaf_value.fill_(0.2)
        model.node_action_bias.fill_(0.1)
    previews = torch.full(
        (2, NUM_SUBSETS, D_PREVIEW), float("nan"), requires_grad=True
    )
    global_feats = torch.full(
        (2, D_GLOBAL), float("inf"), requires_grad=True
    )
    valid = torch.zeros(2, NUM_SUBSETS, dtype=torch.bool)
    residual = model._node_action_residual(previews, global_feats, valid)
    assert torch.count_nonzero(residual) == 0
    residual.sum().backward()
    assert torch.isfinite(previews.grad).all()
    assert torch.isfinite(global_feats.grad).all()

    source = inspect.getsource(BalatroEntityNet._node_action_features)
    for forbidden in (
        "priv_feats",
        "cls_priv",
        "v_tac",
        "v_mac",
        "aux_head",
    ):
        assert forbidden not in source


def test_node_action_real_ppo_update_opens_leaf_values() -> None:
    from prnt.env import (
        ACTION_DIM,
        D_GLOBAL,
        D_PREVIEW,
        D_TOKEN,
        MAX_TOKENS,
        NUM_SUBSETS,
    )
    from prnt.model import BalatroEntityNet, ModelConfig
    from prnt.ppo import build_muon_adamw_optimizers
    from prnt.train import ModelEMA, RolloutBuffer, TrainConfig, ppo_update

    torch.manual_seed(1205)
    model = BalatroEntityNet(
        ModelConfig(**COMMON, node_action_trees=8, node_action_depth=4)
    )
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith("node_action_"))
    t_steps, n_envs = 3, 2
    buf = RolloutBuffer(t_steps, n_envs, temporal_memory_dim=0)
    buf.global_feats[:, :, 1] = 1.0
    buf.tok_valid[:, :, :10] = True
    buf.action_mask[:, :, :ACTION_DIM] = True
    buf.actions.zero_()
    model_inputs = (
        buf.global_feats.view(-1, D_GLOBAL),
        buf.tok_valid.view(-1, MAX_TOKENS),
        buf.tok_kind.view(-1, MAX_TOKENS),
        buf.tok_center.view(-1, MAX_TOKENS),
        buf.tok_slot.view(-1, MAX_TOKENS),
        buf.tok_feats.view(-1, MAX_TOKENS, D_TOKEN),
        buf.play_previews.view(-1, NUM_SUBSETS, D_PREVIEW),
        buf.action_mask.view(-1, ACTION_DIM),
        buf.priv_feats.view(-1, buf.priv_feats.shape[-1]),
    )
    with torch.no_grad():
        logits = model(*model_inputs)[0]
        buf.log_probs.copy_(
            torch.log_softmax(logits, dim=-1)[:, 0].view(t_steps, n_envs)
        )
    assert torch.count_nonzero(model.node_action_leaf_value) == 0
    cfg = TrainConfig(
        num_envs=n_envs,
        rollout_steps=t_steps,
        minibatch_size=t_steps * n_envs,
        microbatch_size=t_steps * n_envs,
        ppo_epochs=1,
        node_action_trees=8,
        node_action_depth=4,
        future_coef=0.0,
        aux_coef=0.0,
        money_coef=0.0,
        sil_coef=0.0,
        cf_bc_coef=0.0,
        target_kl=0.0,
    )
    opt_muon, opt_adam = build_muon_adamw_optimizers(model)
    emu = ModelEMA(model)
    stats = ppo_update(
        model,
        opt_muon,
        opt_adam,
        emu,
        buf,
        torch.tensor([[1.0, -1.0], [-1.0, 1.0], [1.0, -1.0]]),
        torch.zeros(t_steps, n_envs),
        cfg,
        torch.device("cpu"),
    )
    assert stats["approx_kl"] >= 0.0
    assert torch.count_nonzero(model.node_action_leaf_value) > 0
    assert torch.isfinite(model.node_action_leaf_value).all()
