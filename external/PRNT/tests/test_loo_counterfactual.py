from __future__ import annotations

import torch
import pytest

from prnt.env import (
    ACTION_DIM,
    D_GLOBAL,
    D_PREVIEW,
    D_PRIV,
    D_TOKEN,
    MAX_TOKENS,
    NUM_SUBSETS,
)
from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat
from prnt.ppo import build_muon_adamw_optimizers


COMMON = dict(
    d_model=32,
    n_layers=1,
    n_heads=4,
    d_ff=64,
    d_subset=16,
    num_value_bins=8,
)


def _inputs() -> tuple[torch.Tensor, ...]:
    g = torch.zeros(1, D_GLOBAL)
    g[0, 1] = 1.0
    valid = torch.zeros(1, MAX_TOKENS, dtype=torch.bool)
    valid[:, :10] = True
    kind = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    center = torch.zeros_like(kind)
    slot = torch.zeros_like(kind)
    feats = torch.randn(1, MAX_TOKENS, D_TOKEN) * 0.05
    previews = torch.randn(1, NUM_SUBSETS, D_PREVIEW) * 0.1
    action_mask = torch.ones(1, ACTION_DIM, dtype=torch.bool)
    priv = torch.zeros(1, D_PRIV)
    return g, valid, kind, center, slot, feats, previews, action_mask, priv


def test_loo_disabled_layout_params_and_adamw_only() -> None:
    torch.manual_seed(810)
    base = BalatroEntityNet(ModelConfig(**COMMON)).eval()
    adapted = BalatroEntityNet(
        ModelConfig(**COMMON, loo_counterfactual_dim=24)
    ).eval()
    assert not any(k.startswith("loo_counterfactual_") for k in base.state_dict())
    new_keys = {
        k for k in adapted.state_dict() if k.startswith("loo_counterfactual_")
    }
    assert new_keys == {
        "loo_counterfactual_mlp.0.weight",
        "loo_counterfactual_mlp.0.bias",
        "loo_counterfactual_mlp.2.weight",
        "loo_counterfactual_mlp.2.bias",
    }
    # No persistent child-index buffers.
    assert not any("child_index" in k for k in adapted.state_dict())
    assert not any("child_valid" in k for k in adapted.state_dict())
    assert torch.count_nonzero(adapted.loo_counterfactual_mlp[-1].weight) == 0
    assert torch.count_nonzero(adapted.loo_counterfactual_mlp[-1].bias) == 0
    assert sum(
        p.numel()
        for name, p in adapted.named_parameters()
        if name.startswith("loo_counterfactual_")
    ) == 49 * 24 + 24 + 25  # 1,225

    load_state_dict_compat(adapted, base.state_dict())
    muon, adamw = build_muon_adamw_optimizers(adapted)
    prefix_ids = {
        id(p)
        for name, p in adapted.named_parameters()
        if name.startswith("loo_counterfactual_")
    }
    muon_ids = {id(p) for group in muon.param_groups for p in group["params"]}
    adam_ids = {id(p) for group in adamw.param_groups for p in group["params"]}
    assert prefix_ids <= adam_ids
    assert prefix_ids.isdisjoint(muon_ids)


def test_loo_static_child_table_and_exact_pooled_deltas() -> None:
    torch.manual_seed(811)
    model = BalatroEntityNet(
        ModelConfig(**COMMON, loo_counterfactual_dim=24)
    ).eval()
    mem = model.subset_mem.detach().to(dtype=torch.bool)
    pair_ids = torch.nonzero(mem.sum(dim=1) == 2, as_tuple=False).flatten()
    parent_id = int(pair_ids[0])
    members = torch.nonzero(mem[parent_id], as_tuple=False).flatten().tolist()
    assert len(members) == 2
    child_ids = [
        int(model.loo_counterfactual_child_index[parent_id, slot])
        for slot in members
    ]
    assert all(
        bool(model.loo_counterfactual_child_valid[parent_id, slot])
        for slot in members
    )

    previews = torch.zeros(1, NUM_SUBSETS, D_PREVIEW)
    dims = [0, 1, 2, 3, 4, 5, 6, 7, 12, 14, 16, 17]
    parent_vec = torch.linspace(2.0, 3.1, 12)
    child_vecs = [torch.linspace(0.1, 1.2, 12), torch.linspace(1.0, 2.1, 12)]
    for col, val in zip(dims, parent_vec):
        previews[0, parent_id, col] = val
    for child_id, vec in zip(child_ids, child_vecs):
        for col, val in zip(dims, vec):
            previews[0, child_id, col] = val
    action_valid = torch.zeros(1, NUM_SUBSETS, dtype=torch.bool)
    action_valid[0, [parent_id, *child_ids]] = True

    features = model._loo_counterfactual_features(previews, action_valid)
    assert features.shape == (1, NUM_SUBSETS, 49)
    row = features[0, parent_id]
    deltas = torch.stack(
        [parent_vec - vec for vec in child_vecs], dim=0
    )  # [2,12]
    torch.testing.assert_close(row[:12], deltas.mean(dim=0))
    torch.testing.assert_close(row[12:24], deltas.abs().mean(dim=0))
    torch.testing.assert_close(row[24:36], deltas.max(dim=0).values)
    torch.testing.assert_close(row[36:48], deltas.min(dim=0).values)
    torch.testing.assert_close(row[48], torch.tensor(2.0 / 5.0))

    # Singleton subsets have no legal child and therefore exact zero features.
    singleton_ids = torch.nonzero(mem.sum(dim=1) == 1, as_tuple=False).flatten()
    singleton_id = int(singleton_ids[0])
    action_valid.zero_()
    action_valid[0, singleton_id] = True
    singleton_features = model._loo_counterfactual_features(
        previews, action_valid
    )
    assert torch.count_nonzero(singleton_features) == 0


def test_loo_parent_identity_and_finite_masks() -> None:
    torch.manual_seed(812)
    base = BalatroEntityNet(ModelConfig(**COMMON)).eval()
    adapted = BalatroEntityNet(
        ModelConfig(**COMMON, loo_counterfactual_dim=24)
    ).eval()
    load_state_dict_compat(adapted, base.state_dict())
    args = list(_inputs())
    previews = args[6]
    # Keep only a finite legal action vocabulary for the exact parent identity.
    action_mask = args[7]
    action_mask[:, 637:] = False
    action_mask[:, 0] = False
    with torch.inference_mode():
        expected = base(*args)
        actual = adapted(*args)
    for left, right in zip(actual, expected):
        assert torch.equal(left, right)

    # All-masked play actions and empty LOO children produce exact finite zero.
    previews_nan = previews.clone()
    previews_nan.fill_(torch.nan)
    empty_valid = torch.zeros(1, NUM_SUBSETS, dtype=torch.bool)
    residual = adapted._loo_counterfactual_residual(previews_nan, empty_valid)
    assert residual.shape == (1, NUM_SUBSETS)
    assert torch.count_nonzero(residual) == 0

    # Face-down candidates have legal actions but incomplete previews.  Even
    # after the final bias opens, they must receive exactly zero LOO residual.
    mem = adapted.subset_mem.detach().to(dtype=torch.bool)
    pair_id = int(torch.nonzero(mem.sum(dim=1) == 2)[0])
    members = torch.nonzero(mem[pair_id], as_tuple=False).flatten().tolist()
    child_ids = [
        int(adapted.loo_counterfactual_child_index[pair_id, slot])
        for slot in members
    ]
    face_previews = torch.zeros(1, NUM_SUBSETS, D_PREVIEW)
    face_previews[0, pair_id, 13] = 1.0
    face_mask = torch.zeros(1, NUM_SUBSETS, dtype=torch.bool)
    face_mask[0, [pair_id, *child_ids]] = True
    with torch.no_grad():
        adapted.loo_counterfactual_mlp[-1].bias.fill_(0.25)
    with torch.no_grad():
        face_residual = adapted._loo_counterfactual_residual(
            face_previews, face_mask
        )
    assert float(face_residual[0, pair_id].detach()) == 0.0


def test_loo_open_output_gradients_reach_both_layers() -> None:
    torch.manual_seed(813)
    model = BalatroEntityNet(
        ModelConfig(**COMMON, loo_counterfactual_dim=24)
    ).train()
    with torch.no_grad():
        model.loo_counterfactual_mlp[-1].weight.fill_(0.01)
        model.loo_counterfactual_mlp[-1].bias.fill_(0.002)
    args = list(_inputs())
    args[7][:, :] = False
    mem = model.subset_mem.detach().to(dtype=torch.bool)
    pair_id = int(torch.nonzero(mem.sum(dim=1) == 2)[0])
    members = torch.nonzero(mem[pair_id], as_tuple=False).flatten().tolist()
    child_ids = [
        int(model.loo_counterfactual_child_index[pair_id, slot])
        for slot in members
    ]
    args[7][0, [pair_id, *child_ids]] = True
    logits = model(*args)[0]
    loss = logits.sum()
    loss.backward()
    grads = [
        p.grad
        for name, p in model.named_parameters()
        if name.startswith("loo_counterfactual_")
    ]
    assert len(grads) == 4
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
    assert all(torch.count_nonzero(g) > 0 for g in grads)
